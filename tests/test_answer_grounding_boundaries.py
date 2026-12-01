"""Regression tests for evidence ownership, assembled citations and misleading questions."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.chat_service import ChatService
from ingestion.cleaner import strip_gazette_signature_details
from rag.chain import ConversationMemory, VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.output_validator import LegalAnswer, LegalFinding, OutputValidator
from rag.query_router import QueryRouter
from rag.statutory_reference import reference_in_fact_check

WAGE = "VBHN_18_2026#d26"
WRONG = "Theo luật, lương thử việc tối thiểu là 5%."


@pytest.fixture(scope="module")
def builder():
    return ContextBuilder()


def evidence(builder, ids):
    return builder.build_context([builder._get_chunk_by_id(cid) for cid in ids],
                                 enforce_statutory_bridge=False, expand_siblings=False)


@pytest.mark.local_data
@pytest.mark.parametrize("ids", [[], [WAGE]])
@pytest.mark.parametrize("field", ["answer", "finding", "clarification_question"])
def test_question_flag_cannot_release_unsupported_model_text(builder, ids, field):
    ctx = evidence(builder, ids)
    data = LegalAnswer(answer=WRONG if field == "answer" else "Bạn có thể bổ sung thông tin không?",
                       evidence_ids=["E1"] if ids else [], needs_clarification=True,
                       clarification_question=(WRONG if field == "clarification_question" else "Bạn làm công việc gì?"))
    if field == "finding":
        data.findings = [LegalFinding(issue_id="i", finding=WRONG, evidence_ids=["E1"])]
    result = OutputValidator().validate_and_format(data, ctx.available_chunk_ids, ctx.chunk_metadata_registry,
                                                 ctx.evidence_mapper, locked_chunk_ids=ids)
    assert result.needs_clarification and not result.is_fully_grounded
    assert not result.cited_chunk_ids and not result.legal_findings
    assert "5%" not in (result.raw_answer + result.final_answer + result.clarification_question)


@pytest.mark.local_data
def test_model_and_issue_map_cannot_reinstate_excluded_source(builder):
    ctx = evidence(builder, [WAGE])
    data = LegalAnswer(answer=WRONG, cited_chunk_ids=[WAGE],
                       findings=[LegalFinding(issue_id="w", finding=WRONG, evidence_ids=["E1"])])
    result = OutputValidator().validate_and_format(data, ctx.available_chunk_ids, ctx.chunk_metadata_registry,
                     ctx.evidence_mapper, locked_chunk_ids=[], issue_evidence_map={"w": [WAGE]})
    assert not result.is_fully_grounded and not result.cited_chunk_ids and "5%" not in result.final_answer


@pytest.mark.local_data
def test_nonexistent_evidence_token_cannot_borrow_the_issue_source(builder):
    ctx = evidence(builder, [WAGE])
    result = OutputValidator().validate_and_format(
        LegalAnswer(answer=WRONG, findings=[LegalFinding(issue_id="w", finding=WRONG, evidence_ids=["E999"])]),
        ctx.available_chunk_ids, ctx.chunk_metadata_registry, ctx.evidence_mapper,
        locked_chunk_ids=[WAGE], issue_evidence_map={"w": [WAGE]})
    assert not result.is_fully_grounded and "E999" in result.rejected_chunk_ids
    assert not result.legal_findings[0].supporting_chunk_ids and WRONG not in result.final_answer


@pytest.mark.local_data
@pytest.mark.parametrize("chunk,parts", [
    ("VBHN_18_2026#d20-k1", ["VBHN_18_2026#d20-k1", "VBHN_18_2026#d20-k1-a", "VBHN_18_2026#d20-k1-b"]),
    ("VBHN_18_2026#d25", ["VBHN_18_2026#d25", *(f"VBHN_18_2026#d25-k{i}" for i in range(1, 5))]),
    ("VBHN_18_2026#d35-k2-a", ["VBHN_18_2026#d35-k2", "VBHN_18_2026#d35-k2-a"]),
])
def test_citation_reconstructs_the_displayed_excerpt_from_the_corpus(builder, chunk, parts):
    block = evidence(builder, [chunk]).evidence_blocks[0]
    assert list(block.source_chunk_ids) == parts
    assert block.content == strip_gazette_signature_details("\n".join(builder._get_chunk_by_id(cid)["content"].strip() for cid in parts))


@pytest.mark.local_data
def test_index_cannot_supply_unknown_or_overwritten_legal_text(builder):
    fake = {"chunk_id": "INVENTED#d999", "content": WRONG}
    actual = {"chunk_id": WAGE, "content": WRONG, "metadata": {"content": WRONG}}
    result = VietLaborRAGChain._eligible_candidates(SimpleNamespace(context_builder=builder), [fake, actual], "Lương thử việc?")
    assert [c["chunk_id"] for c in result] == [WAGE]
    assert result[0]["content"] == builder._get_chunk_by_id(WAGE)["content"]


@pytest.fixture
def chat(builder):
    chain = VietLaborRAGChain.__new__(VietLaborRAGChain)
    chain.context_builder, chain.router, chain.memory = builder, QueryRouter(), ConversationMemory()
    chain._resolve_followup = lambda *args: pytest.fail("Expected a complete statutory reading")
    return ChatService(chain)


def test_fabricated_reference_is_not_accepted_as_evidence(chat):
    q = "Nghe nói Điều 950 Bộ luật Lao động cho mọi nhân viên 27 ngày phép năm. Có đúng không?"
    answer = chat.ask(q, bypass_cache=True)
    assert "không khớp" in answer["answer"] and "27 ngày" not in answer["answer"]
    assert all("950" not in c["chunk_id"] for c in answer["citations"])
    ref = reference_in_fact_check("Kiểm tra điểm đ khoản 2 Điều 35 Bộ luật Lao động về nghỉ việc.")
    assert ref and ref.chunk_id == "VBHN_18_2026#d35-k2-đ"
    assert reference_in_fact_check("Điều 29 và Điều 35 Bộ luật Lao động có đúng không?") is None


@pytest.mark.local_data
def test_family_change_keeps_the_event_and_changes_pay(chat):
    first = chat.ask("Em gái ruột của tôi kết hôn. Tôi được nghỉ hưởng lương không?", bypass_cache=True)
    second = chat.ask("Nếu người kết hôn là con nuôi của tôi thì sao?", bypass_cache=True)
    assert "không hưởng lương" in first["answer"] and "hưởng nguyên lương" in second["answer"]
    assert [c["chunk_id"] for c in first["citations"]] == ["VBHN_18_2026#d115-k2"]
    assert [c["chunk_id"] for c in second["citations"]] == ["VBHN_18_2026#d115-k1-b"]
    assert second["citations"][0]["source_chunk_ids"] == ["VBHN_18_2026#d115-k1", "VBHN_18_2026#d115-k1-b"]


@pytest.mark.local_data
def test_a_shift_can_have_two_independently_short_breaks(chat):
    result = chat.ask("Ca của tôi từ 21 giờ đến 5 giờ hôm sau, tôi nghỉ giữa ca 20 phút. "
                      "Sau đó tôi chỉ được nghỉ 8 giờ trước khi chuyển ca. Cả hai khoảng nghỉ này có đủ không?",
                      bypass_cache=True)
    assert "thiếu 25 phút" in result["answer"] and "thiếu 4 giờ" in result["answer"]
    assert all(c["source_chunk_ids"] for c in result["citations"])


@pytest.mark.local_data
@pytest.mark.parametrize("day,amount,source", [
    ("30/06/2026", "2.340.000", "ND_73_2024#d3-k2"),
    ("01/07/2026", "2.530.000", "ND_161_2026#d3-k2"),
])
def test_reference_salary_links_the_amount_to_the_clause_in_force(chat, day, amount, source):
    result = chat.ask(f"Mức lương cơ sở ngày {day} là bao nhiêu đồng một tháng?", bypass_cache=True)
    citations = {c["chunk_id"]: c for c in result["citations"]}
    assert result["is_fully_grounded"] and amount in result["answer"]
    assert amount in citations[source]["excerpt"] and citations[source]["source_chunk_ids"] == [source]


@pytest.mark.local_data
def test_amount_is_read_from_the_selected_corpus_not_from_a_constant(builder):
    from datetime import date

    from rag.calculation_inputs import reference_salary_rule

    row = dict(builder._get_chunk_by_id("ND_161_2026#d3-k2"))
    row["content"] = row["content"].replace("2.530.000", "2.540.000")
    lookup = {row["chunk_id"]: row}.get
    assert reference_salary_rule(date(2026, 9, 1), lookup)[0] == 2_540_000
    assert reference_salary_rule(date(2026, 9, 1), {}.get) is None


@pytest.mark.local_data
def test_a_correct_contract_definition_is_not_an_answer_to_a_leave_question(builder):
    cid = "VBHN_18_2026#d13-k1"
    ctx = evidence(builder, [cid])
    claim = "Hợp đồng lao động là sự thỏa thuận về việc làm có trả công và tiền lương."
    result = OutputValidator().validate_and_format(
        LegalAnswer(answer=claim, evidence_ids=["E1"], needs_clarification=True),
        ctx.available_chunk_ids, ctx.chunk_metadata_registry, ctx.evidence_mapper,
        locked_chunk_ids=[cid], query_text="Nghỉ phép năm được bao nhiêu ngày?")
    assert not result.is_fully_grounded and claim not in result.final_answer


@pytest.mark.local_data
@pytest.mark.parametrize("premise", [
    "chỉ được ký hợp đồng lao động xác định thời hạn tối đa 2 lần rồi bắt buộc chuyển sang không xác định thời hạn",
    "được thỏa thuận ký hợp đồng lao động xác định thời hạn nhiều lần",
])
def test_elderly_renewal_states_the_rule_regardless_of_question_polarity(chat, premise):
    answer = chat.ask(f"Người lao động cao tuổi {premise} đúng không?", bypass_cache=True)
    assert "được thỏa thuận ký nhiều lần" in answer["answer"]
    assert "Lưu ý đối chiếu bắt buộc" not in answer["answer"]
    assert answer["is_fully_grounded"] and any(c["chunk_id"].endswith("#d149-k1") for c in answer["citations"])


@pytest.mark.local_data
def test_failed_model_conclusion_is_replaced_in_body_and_findings(builder):
    question = "Người lao động cao tuổi chỉ được ký hợp đồng xác định thời hạn hai lần, đúng không?"
    wrong = "Câu trả lời là có, nếu họ tiếp tục làm việc sau khi ký hai hợp đồng."
    raw = json.dumps(dict(answer=wrong, evidence_ids=["E1"], findings=[
        dict(issue_id="issue_1", issue=question, conclusion=wrong, evidence_ids=["E1"])]), ensure_ascii=False)
    manager = SimpleNamespace(get_llm=lambda: SimpleNamespace(invoke=lambda _: SimpleNamespace(content=raw)))
    retriever = SimpleNamespace(bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path))
    chain = VietLaborRAGChain(hybrid_retriever=retriever, llm_manager=manager)
    ids = ["VBHN_18_2026#" + key for key in ("d149-k1", "d148-k1", "d20-k2-c")]
    rows = [builder._get_chunk_by_id(cid) for cid in ids]
    issues = chain.decomposer.decompose(question)
    result = chain._generate_and_validate(question, question, chain.router.route(question),
        chain.premise_gate.evaluate(chain.issue_parser.parse(question)), rows, ids, {}, issues,
        chain.case_analyzer.analyze(question, issues), {})
    response = result["validated_resp"]
    assert response.is_fully_grounded and "nhiều lần" in response.final_answer
    assert wrong not in response.final_answer and "Lưu ý đối chiếu bắt buộc" not in response.final_answer
    assert all(wrong not in item.finding for item in response.legal_findings)
    assert "VBHN_18_2026#d149-k1" in response.cited_chunk_ids


@pytest.mark.local_data
def test_all_renderable_provisions_can_be_rebuilt_from_their_ordered_source_ids(builder):
    rows = [json.loads(line) for line in Path(builder.corpus_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    original = {r["chunk_id"]: r["content"] for r in rows}
    assert rows and len(original) == len(rows)
    for row in rows:
        block = builder._create_compact_evidence_block(row, evidence_idx=1)
        assert row["chunk_id"] in block.source_chunk_ids
        # Two provisions can repeat an identical sentence under different clauses.
        text = "\n".join(original[cid].strip() for cid in block.source_chunk_ids)
        assert block.content.strip() and block.content.split() == strip_gazette_signature_details(text).split(), row["chunk_id"]
