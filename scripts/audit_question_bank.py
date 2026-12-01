"""Ask workbook questions in physical order. A persisted review releases the next question."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

from filelock import FileLock


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def record(journal: Path, event: dict) -> None:
    event["at"] = datetime.now(timezone.utc).isoformat()
    with journal.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def position(events: list[dict], rows: list[dict], input_sha: str) -> tuple[int, dict | None]:
    index, pending = 0, None
    accepted = []
    for event in events:
        if event["action"] == "reopen":
            if (not accepted or event["attempt"] != accepted[-1] or event["ordinal"] != index
                    or event["sheet_row"] != rows[index - 1]["sheet_row"] or event["input_sha256"] != input_sha
                    or event.get("void_pending_attempt") != (pending["attempt"] if pending else None)):
                raise ValueError("Correction must identify the last accepted answer and any pending next answer.")
            accepted.pop()
            index -= 1
            pending = None
            continue
        if (index >= len(rows) or event["ordinal"] != index + 1 or event["sheet_row"] != rows[index]["sheet_row"]
                or event["input_sha256"] != input_sha):
            raise ValueError("Journal and question bank disagree on the next row.")
        if event["action"] == "ask":
            if pending is not None or event["question"] != rows[index]["question"]:
                raise ValueError("Unreviewed answer or changed question.")
            pending = event
        elif event["action"] == "inspect":
            if not pending or pending["attempt"] != event["attempt"]:
                raise ValueError("Inspection does not match the pending answer.")
        else:
            if not pending or pending["attempt"] != event["attempt"] or event["action"] not in {"accept", "reject"}:
                raise ValueError("Review does not match the pending answer.")
            index += event["action"] == "accept"
            if event["action"] == "accept":
                accepted.append(event["attempt"])
            pending = None
    return index, pending


def create_service():
    from app.chat_service import ChatService
    from rag.chain import VietLaborRAGChain
    from rag.deferred_retriever import DeferredHybridRetriever
    from rag.hybrid_graph_retriever import HybridGraphRetriever

    chain = VietLaborRAGChain(hybrid_retriever=DeferredHybridRetriever(lambda: HybridGraphRetriever(index_version="v3")))
    return ChatService(chain, cache_namespace="ordered-workbook-review")


def print_case(row: dict, e: dict) -> None:
    print(f"#{e['ordinal']} (Excel {row['sheet_row']})  {e['attempt']}\n{row['question']}")
    print("BOT:", e["answer"])
    print("CITED:", [c["chunk_id"] for c in e["citations"]])
    print("REFERENCE:", row["answer"], "\nSOURCE:", row["source"], flush=True)


def answer_signature(event: dict) -> str:
    keys = ("ordinal", "input_sha256", "sheet_row", "question", "answer", "citations", "is_fully_grounded",
            "needs_clarification", "out_of_scope", "phantom_citations", "abstain", "abstain_reason", "cache_hit")
    evidence = {k: event[k] for k in keys}
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def manually_reviewed(log: Path | None) -> dict[str, str]:
    if not log:
        return {}
    asks, approved = {}, {}
    for event in read_rows(log):
        if event["action"] == "ask":
            asks[event["attempt"]] = answer_signature(event)
        elif event["action"] == "accept" and event.get("reviewer", "manual") == "manual" and event.get("reason"):
            approved[asks[event["attempt"]]] = event["reason"]
        elif event["action"] == "reopen":
            approved.pop(asks[event["attempt"]], None)
    return approved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Workbook rows extracted in physical order as UTF-8 JSONL")
    parser.add_argument("journal", type=Path)
    parser.add_argument("--review", choices=("accept", "reject", "reopen"))
    parser.add_argument("--attempt", help="Fingerprint printed for the pending answer")
    parser.add_argument("--reason", help="What was checked, or what must be corrected")
    parser.add_argument("--no-ask", action="store_true", help="Only record the review")
    parser.add_argument("--interactive", action="store_true", help="Wait for a signed review at every new answer and keep the retriever warm.")
    parser.add_argument("--replay-reviewed", type=Path, help="Accept only byte-identical replies and sources from a previous manual review.")
    parser.add_argument("--check-with-ollama", action="store_true",
                        help="Check each answer with the local model against the worksheet and cited law. Stop for review on a mismatch.")
    args = parser.parse_args()
    rows = read_rows(args.input)
    if not rows or any(a["sheet_row"] >= b["sheet_row"] for a, b in pairwise(rows)):
        parser.error("Input must contain every question in strictly increasing worksheet row order.")
    args.journal.parent.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
    with FileLock(str(args.journal) + ".lock", timeout=2):
        events = read_rows(args.journal) if args.journal.exists() else []
        index, pending = position(events, rows, digest)
        if args.review == "reopen":
            if not index or not args.attempt or not (args.reason or "").strip():
                parser.error("Reopening a review requires a previous acceptance, its fingerprint and a reason.")
            correction = dict(ordinal=index, sheet_row=rows[index - 1]["sheet_row"], input_sha256=digest,
                              action="reopen", attempt=args.attempt, reviewer="manual", reason=args.reason,
                              void_pending_attempt=pending["attempt"] if pending else None)
            index, pending = position([*events, correction], rows, digest)
            record(args.journal, correction)
            if args.no_ask:
                print(f"{index}/{len(rows)} accepted")
                return
        elif args.review:
            if not pending or pending["attempt"] != args.attempt or not (args.reason or "").strip():
                parser.error("A review requires the pending answer fingerprint and a reason.")
            record(args.journal, dict(ordinal=index + 1, sheet_row=rows[index]["sheet_row"], input_sha256=digest,
                                      action=args.review, attempt=args.attempt, reviewer="manual", reason=args.reason))
            index += args.review == "accept"
            pending = None
            if args.review == "reject" or args.no_ask:
                print(f"{index}/{len(rows)} accepted")
                return
        service = None
        reviewed = manually_reviewed(args.replay_reviewed)
        checker = None
        if args.check_with_ollama:
            from rag.qa_anchor import DEFAULT_ANCHORS
            from scripts.workbook_answer_check import WorkbookAnswerCheck
            checker = WorkbookAnswerCheck(DEFAULT_ANCHORS)
        while index < len(rows):
            row = rows[index]
            if not pending:
                service = service or create_service()
                service.reset_conversation()
                # The chatbot receives only the question. Grading uses a separate context after inference.
                start = time.monotonic()
                reply = service.ask(row["question"], bypass_cache=True, update_memory=False)
                fields = ("answer", "citations", "is_fully_grounded", "needs_clarification", "out_of_scope",
                          "phantom_citations", "abstain", "abstain_reason", "retrieval_method", "cache_hit")
                pending = {k: reply.get(k) for k in fields}
                pending.update(ordinal=index + 1, sheet_row=row["sheet_row"], sheet_number=row["number"], input_sha256=digest,
                               question=row["question"], seconds=round(time.monotonic() - start, 3), action="ask")
                pending["attempt"] = hashlib.sha256(json.dumps(pending, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
                record(args.journal, pending)
            signature = answer_signature(pending)
            if signature in reviewed:
                record(args.journal, dict(ordinal=index + 1, sheet_row=row["sheet_row"], input_sha256=digest,
                                          action="accept", attempt=pending["attempt"], reviewer="identical-manual-review",
                                          answer_sha256=signature, previous_journal=str(args.replay_reviewed), reason=reviewed[signature]))
            else:
                if checker:
                    passed, reason = checker.review(row, pending)
                    if passed:
                        record(args.journal, dict(ordinal=index + 1, sheet_row=row["sheet_row"], input_sha256=digest,
                                                  action="accept", attempt=pending["attempt"], reviewer="local-model-reference",
                                                  model=checker.model, answer_sha256=signature, reason=reason))
                        index += 1
                        pending = None
                        print(f"Checked {index}/{len(rows)}", flush=True)
                        continue
                    print("Kiểm tra lại:", reason, flush=True)
                print_case(row, pending)
                if not args.interactive:
                    return
                for line in sys.stdin:
                    try:
                        decision = json.loads(line)
                    except ValueError:
                        print("Expected review JSON.", flush=True)
                        continue
                    if (decision.get("attempt") != pending["attempt"] or decision.get("action") not in {"accept", "reject"}
                            or not str(decision.get("reason") or "").strip()):
                        print("Review must identify the current answer and give a reason.", flush=True)
                        continue
                    record(args.journal, dict(ordinal=index + 1, sheet_row=row["sheet_row"], input_sha256=digest,
                                              action=decision["action"], attempt=pending["attempt"], reviewer="manual",
                                              reason=decision["reason"]))
                    if decision["action"] == "reject":
                        return
                    break
                else:
                    return
            print(f"Accepted {index + 1}/{len(rows)} (Excel {row['sheet_row']})", flush=True)
            index += 1
            pending = None
        print(f"{index}/{len(rows)} accepted")


if __name__ == "__main__":
    sys.exit(main())
