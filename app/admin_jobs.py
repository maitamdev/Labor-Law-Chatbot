"""Background admin jobs. Versioned indexes; business backups exclude private chats."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from app.accounts import AccountError
from app.admin_service import safe_id, utcnow
from config.settings import (
    BM25_INDEX_DIR,
    CHROMA_INDEX_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    PRODUCTION_CORPUS_PATH,
    STORAGE_DIR,
)

EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vietlabor-admin")
_SUBMITTED = set()
_LOCK = threading.Lock()
_HEARTBEAT_INTERVAL = 60
_STALE_AFTER = timedelta(minutes=10)
BACKUP_DIR = STORAGE_DIR / "admin_backups"
INDEX_DIR = STORAGE_DIR / "admin_indexes"
POINTER = INDEX_DIR / "active.json"


def active_index():
    if not POINTER.is_file():
        return None
    try:
        data = json.loads(POINTER.read_text(encoding="utf-8"))
        version = str(uuid.UUID(data["version"]))
        root = INDEX_DIR / version
        if not (root / "complete.json").is_file():
            return None
        return {"version": version, "root": root}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def launch(accounts, job_id, *, admin_checked=False):
    if not admin_checked:
        accounts.require_admin()
    job_id = safe_id(job_id)
    with _LOCK:
        if job_id in _SUBMITTED:
            return
        _SUBMITTED.add(job_id)
    try:
        EXECUTOR.submit(_run, accounts, job_id)
    except RuntimeError as exc:
        with _LOCK:
            _SUBMITTED.discard(job_id)
        raise AccountError("Worker quản trị đã dừng. Khởi động lại ứng dụng để tiếp tục tác vụ.") from exc


def resume_jobs(accounts, profile, jobs):
    """Requeue unfinished administrator work after a restart; SQL claims it once."""
    accounts.require_admin()
    now = datetime.now(timezone.utc)
    for job in sorted(jobs, key=lambda item: str(item.get("created_at", ""))):
        if job.get("status") == "pending":
            launch(accounts, job["id"], admin_checked=True)
            continue
        if job.get("status") != "running":
            continue
        try:
            started = datetime.fromisoformat(str(job.get("started_at", "")).replace("Z", "+00:00"))
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
        except ValueError:
            started = datetime.min.replace(tzinfo=timezone.utc)
        if now - started > _STALE_AFTER:
            launch(accounts, job["id"], admin_checked=True)


def _keep_job_alive(accounts, job_id, lease_token, stop):
    while not stop.wait(_HEARTBEAT_INTERVAL):
        try:
            accounts.rpc("touch_admin_job", {"job_id": job_id, "requested_lease": lease_token})
        except AccountError:
            continue


def _run(accounts, job_id):
    heartbeat = None
    heartbeat_stop = threading.Event()
    lease_token = None
    try:
        requested_lease = str(uuid.uuid4())
        lease_token = requested_lease
        job = accounts.rpc(
            "claim_admin_job", {"job_id": job_id, "requested_lease": requested_lease}
        )
        lease_token = str(job.get("lease_token") or requested_lease)
        heartbeat = threading.Thread(
            target=_keep_job_alive,
            args=(accounts, job_id, lease_token, heartbeat_stop),
            daemon=True,
            name="vietlabor-job-heartbeat",
        )
        heartbeat.start()
        if job["kind"] == "health":
            result = json.dumps(health(), ensure_ascii=False)
        elif job["kind"] == "backup":
            result = create_backup(accounts)
        elif job["kind"] == "restore":
            result = restore_backup(accounts, job.get("payload", {}).get("backup_id"), job_id, lease_token)
        elif job["kind"] == "index":
            result = publish_index(accounts, job_id, lease_token)
        else:
            raise AccountError("Loại tiến trình không được hỗ trợ.")
        accounts.rpc(
            "finish_admin_job",
            {"job_id": job_id, "requested_lease": lease_token, "succeeded": True, "job_result": str(result)[:4000]},
        )
    except Exception:
        if lease_token:
            try:
                accounts.rpc(
                    "finish_admin_job",
                    {
                        "job_id": job_id,
                        "requested_lease": lease_token,
                        "succeeded": False,
                        "job_result": "Tiến trình chưa hoàn tất. Kiểm tra kết nối, dữ liệu nguồn và cấu hình dịch vụ rồi chạy lại.",
                    },
                )
            except AccountError:
                pass
    finally:
        heartbeat_stop.set()
        if heartbeat:
            heartbeat.join(timeout=2)
        with _LOCK:
            _SUBMITTED.discard(job_id)


def health():
    from models.local_llm import resolve_installed_model
    from scripts.health_check import run_health_checks

    resolved = None
    try:
        response = requests.get(OLLAMA_BASE_URL + "/api/tags", timeout=(2, 4))
        response.raise_for_status()
        names = [str(m["name"]) for m in response.json().get("models", []) if isinstance(m, dict) and m.get("name")]
        resolved = resolve_installed_model(OLLAMA_MODEL, names)
        model = "ready" if resolved else "missing_model"
    except (requests.RequestException, ValueError, AttributeError, TypeError):
        model = "offline"
    generation = active_index()
    indexes = run_health_checks(generation["root"] if generation else None)
    return {
        "ollama": model,
        "model": resolved or OLLAMA_MODEL,
        "active_index": (generation or {}).get("version", "v3"),
        "indexes": {key: value for key, value in indexes.items() if not key.endswith("_error")},
        "checked_at": utcnow(),
    }


def create_backup(accounts):
    accounts.require_admin()
    # Deliberately no profiles, auth.users, conversations or private message text.
    data = {
        "format": "vietlabor-business-v1",
        "created_at": utcnow(),
        "documents": accounts.rows("legal_documents"),
        "settings": accounts.rows("app_settings", order="updated_at.desc"),
    }
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
    envelope = {"sha256": hashlib.sha256(raw).hexdigest(), "data": data}
    backup_id = str(uuid.uuid4())
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    path = BACKUP_DIR / (backup_id + ".json")
    path.write_text(json.dumps(envelope, ensure_ascii=False), encoding="utf-8")
    return (
        "Đã sao lưu cấu hình và metadata văn bản: "
        + backup_id
        + ". Không chứa tài khoản, mật khẩu hoặc lịch sử chat. Tệp PDF gốc nằm trong Supabase Storage."
    )


def list_backups():
    if not BACKUP_DIR.exists():
        return []
    return [
        {"id": p.stem, "created_at": p.stat().st_mtime, "size": p.stat().st_size}
        for p in sorted(BACKUP_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    ]


def restore_backup(accounts, backup_id, job_id, lease_token):
    accounts.require_admin()
    path = BACKUP_DIR / (safe_id(backup_id) + ".json")
    if not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
        raise AccountError("Bản sao lưu không hợp lệ.")
    envelope = json.loads(path.read_text(encoding="utf-8"))
    data = envelope["data"]
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != envelope["sha256"] or data.get("format") != "vietlabor-business-v1":
        raise AccountError("Bản sao lưu không vượt qua kiểm tra toàn vẹn.")
    # One DB transaction, whitelisted metadata only. No role/history restoration.
    accounts.rpc(
        "restore_business_metadata_for_job",
        {"job_id": job_id, "requested_lease": lease_token, "snapshot": data},
    )
    return "Đã khôi phục cấu hình và metadata văn bản. Văn bản chuyển về chờ duyệt; chỉ mục đang phục vụ không bị thay thế."


def _is_uuid_dir_name(name: str) -> bool:
    try:
        return str(uuid.UUID(name)) == name.lower()
    except (ValueError, TypeError, AttributeError):
        return False


def cleanup_staging_dirs(
    *,
    keep_versions: set[str] | None = None,
    min_age_seconds: float = 0.0,
) -> list[Path]:
    """Safely remove unreferenced bm25_admin_* / chroma_admin_* staging dirs and retired generations."""
    protected_paths: set[Path] = set()
    protected_names: set[str] = set(keep_versions or set())

    for std_dir in (BM25_INDEX_DIR, CHROMA_INDEX_DIR):
        try:
            protected_paths.add(Path(std_dir).resolve())
            protected_names.add(Path(std_dir).name)
        except OSError:
            pass

    active = active_index()
    if active:
        protected_names.add(str(active["version"]))
        try:
            protected_paths.add(Path(active["root"]).resolve())
        except OSError:
            pass

    if POINTER.is_file():
        try:
            raw_ptr = json.loads(POINTER.read_text(encoding="utf-8"))
            if isinstance(raw_ptr, dict):
                for key in ("version", "bm25_dir", "chroma_dir", "root"):
                    val = raw_ptr.get(key)
                    if isinstance(val, str) and val.strip():
                        protected_names.add(val.strip())
                        protected_names.add(Path(val.strip()).name)
                        try:
                            protected_paths.add(Path(val.strip()).resolve())
                        except OSError:
                            pass
        except (OSError, ValueError, TypeError):
            pass

    for ver in list(protected_names):
        if ver:
            protected_names.add(f"bm25_admin_{ver}")
            protected_names.add(f"chroma_admin_{ver}")

    now_ts = time.time()
    removed: list[Path] = []

    def _eligible(entry: Path, *, allow_uuid: bool) -> bool:
        if entry.is_symlink() or not entry.is_dir():
            return False
        name = entry.name
        is_staging = name.startswith("bm25_admin_") or name.startswith("chroma_admin_")
        if not is_staging and not (allow_uuid and _is_uuid_dir_name(name)):
            return False
        if name in protected_names:
            return False
        try:
            resolved = entry.resolve()
        except OSError:
            return False
        if resolved in protected_paths:
            return False
        if min_age_seconds > 0:
            try:
                if (now_ts - entry.stat().st_mtime) < min_age_seconds:
                    return False
            except OSError:
                return False
        return True

    if STORAGE_DIR.is_dir():
        try:
            storage_resolved = STORAGE_DIR.resolve()
            for entry in list(STORAGE_DIR.iterdir()):
                if _eligible(entry, allow_uuid=False):
                    try:
                        if entry.resolve().parent == storage_resolved:
                            shutil.rmtree(entry, ignore_errors=True)
                            if not entry.exists():
                                removed.append(entry)
                    except OSError:
                        continue
        except OSError:
            pass

    if INDEX_DIR.is_dir():
        try:
            index_resolved = INDEX_DIR.resolve()
            for entry in list(INDEX_DIR.iterdir()):
                if entry.is_file() and entry.suffix == ".tmp":
                    try:
                        if (now_ts - entry.stat().st_mtime) > max(min_age_seconds, 600.0):
                            entry.unlink(missing_ok=True)
                    except OSError:
                        pass
                    continue
                if _eligible(entry, allow_uuid=True):
                    try:
                        if entry.resolve().parent == index_resolved:
                            shutil.rmtree(entry, ignore_errors=True)
                            if not entry.exists():
                                removed.append(entry)
                    except OSError:
                        continue
        except OSError:
            pass

    return removed


def _resolve_baseline_chroma() -> tuple[Path | None, Path | None]:
    """Return (baseline_chroma_dir, baseline_generation_root) if a valid Chroma DB exists."""
    active = active_index()
    if active is not None:
        active_chroma = Path(active["root"]) / "chroma"
        if (active_chroma / "chroma.sqlite3").is_file():
            return active_chroma, Path(active["root"])
    default_chroma = Path(CHROMA_INDEX_DIR)
    if (default_chroma / "chroma.sqlite3").is_file():
        return default_chroma, None
    return None, None


def _apply_chroma_delta(
    store: Any,
    corpus: Path,
    admin_docs_payload: list[tuple[str, str, list[dict[str, Any]]]],
    baseline_chroma: Path | None,
    baseline_root: Path | None,
    expected_total_chunks: int,
    batch_size: int = 32,
) -> None:
    """Copy baseline Chroma DB and delete/upsert only target admin doc_ids; fallback if unavailable."""
    from rag.embeddings import compute_corpus_fingerprint, format_retrieval_text
    from rag.vectorstore import METADATA_SCHEMA_VERSION, clean_metadata_for_chroma

    if baseline_chroma is None or not (baseline_chroma / "chroma.sqlite3").is_file():
        store.build_index(force=True, batch_size=batch_size)
        return

    shutil.copytree(baseline_chroma, store.persist_dir, dirs_exist_ok=True)
    previous_meta = store.load_index_meta()
    if previous_meta and previous_meta.get("model_name") not in (None, store.embedding_model.model_name):
        store.build_index(force=True, batch_size=batch_size)
        return
    if not previous_meta or previous_meta.get("metadata_schema_version") != METADATA_SCHEMA_VERSION:
        # Reconcile actual validity metadata before declaring the new schema.
        # build_index reuses unchanged embeddings and refreshes stale metadata.
        store.build_index(force=False, batch_size=batch_size)
        return

    collection = store.get_collection()
    target_doc_ids = {doc_id for doc_id, _, _ in admin_docs_payload}

    if baseline_root is not None and (baseline_root / "complete.json").is_file():
        try:
            prev_complete = json.loads((baseline_root / "complete.json").read_text(encoding="utf-8"))
            prev_doc_ids = {
                "ADMIN_" + str(uid).replace("-", "")
                for uid in (prev_complete.get("documents") or [])
                if uid
            }
            for stale_doc_id in prev_doc_ids - target_doc_ids:
                collection.delete(where={"doc_id": stale_doc_id})
        except (OSError, ValueError, TypeError):
            pass

    for doc_id, doc_status, chunk_dicts in admin_docs_payload:
        prepared_ids = [str(c["chunk_id"]) for c in chunk_dicts]
        prepared_texts = [
            str(c.get("retrieval_text") or "").strip() or format_retrieval_text(c, corpus_path=corpus)
            for c in chunk_dicts
        ]
        prepared_metas = [clean_metadata_for_chroma(c) for c in chunk_dicts]

        if doc_status == "indexed":
            try:
                existing = collection.get(where={"doc_id": doc_id}, include=["documents", "metadatas"])
                existing_map = {
                    cid: (doc_text, meta)
                    for cid, doc_text, meta in zip(
                        existing.get("ids") or [],
                        existing.get("documents") or [],
                        existing.get("metadatas") or [],
                        strict=False,
                    )
                }
                if len(existing_map) == len(chunk_dicts) and all(
                    existing_map.get(cid) == (txt, meta)
                    for cid, txt, meta in zip(prepared_ids, prepared_texts, prepared_metas, strict=False)
                ):
                    continue
            except Exception:
                pass

        collection.delete(where={"doc_id": doc_id})
        for start in range(0, len(chunk_dicts), batch_size):
            b_ids = prepared_ids[start : start + batch_size]
            b_texts = prepared_texts[start : start + batch_size]
            b_metas = prepared_metas[start : start + batch_size]
            b_embeddings = store.embedding_model.embed_documents(
                b_texts,
                batch_size=min(batch_size, len(b_texts)),
                show_progress_bar=False,
            )
            collection.upsert(
                ids=b_ids,
                embeddings=b_embeddings,
                documents=b_texts,
                metadatas=b_metas,
            )

    if collection.count() != expected_total_chunks:
        # Base corpus drifted relative to baseline Chroma; reconcile incrementally.
        store.build_index(force=False, batch_size=batch_size)
        return

    current_fp = compute_corpus_fingerprint(
        corpus_path=corpus,
        model_name=store.embedding_model.model_name,
    )
    store.save_index_meta(
        {
            "metadata_schema_version": METADATA_SCHEMA_VERSION,
            "fingerprint": current_fp,
            "corpus_path": str(corpus),
            "collection_name": store.collection_name,
            "model_name": store.embedding_model.model_name,
            "embedding_dim": store.embedding_model.dimension,
            "total_chunks": expected_total_chunks,
            "indexed_at": utcnow(),
        }
    )


def publish_index(accounts, job_id, lease_token):
    accounts.require_admin()
    import fitz

    from ingestion.cleaner import TextCleaner
    from ingestion.parser import LegalParser
    from ingestion.schemas import PageText
    from rag.bm25_retriever import BM25Retriever
    from rag.vectorstore import LegalVectorStore

    documents = accounts.rows("legal_documents", filters={"status": "in.(approved,indexed)"})
    if not documents:
        raise AccountError("Không có văn bản đã được duyệt.")
    baseline_chroma, baseline_root = _resolve_baseline_chroma()
    version = str(uuid.uuid4())
    root = INDEX_DIR / version
    root.mkdir(parents=True, exist_ok=False)
    cleaner = TextCleaner()
    try:
        corpus = root / "corpus.jsonl"
        # Original production corpus is read only. Build a complete new generation.
        base = PRODUCTION_CORPUS_PATH.read_text(encoding="utf-8")
        base_lines = [ln for ln in base.splitlines() if ln.strip()]
        admin_docs_payload: list[tuple[str, str, list[dict[str, Any]]]] = []
        total_chunks = len(base_lines)
        with corpus.open("w", encoding="utf-8") as output:
            if base_lines:
                output.write("\n".join(base_lines) + "\n")
            for doc in documents:
                raw = accounts.download(doc["storage_path"])
                if hashlib.sha256(raw).hexdigest() != doc["sha256"]:
                    raise AccountError("Tệp nguồn đã thay đổi sau kiểm duyệt.")
                doc_id = "ADMIN_" + doc["id"].replace("-", "")
                with fitz.open(stream=raw, filetype="pdf") as pdf:
                    pages = [
                        PageText(
                            doc_id=doc_id,
                            filename=doc["file_name"],
                            page_number=i + 1,
                            text=cleaner.clean_text(page.get_text(), page_number=i + 1),
                        )
                        for i, page in enumerate(pdf.pages())
                    ]
                chunks = LegalParser(
                    {
                        "doc_id": doc_id,
                        "doc_title": doc["title"],
                        "filename": doc["file_name"],
                        "document_no": doc["document_no"],
                        "issuer": doc["issuer"],
                        "official_source": doc["source_url"],
                        "effective_from": doc["effective_from"],
                        "status": doc["validity"],
                    }
                ).parse_pages(pages)
                if not chunks:
                    raise AccountError("Không trích xuất được cấu trúc pháp luật từ văn bản.")
                chunk_dicts = [chunk.model_dump() for chunk in chunks]
                for chunk_dict in chunk_dicts:
                    output.write(json.dumps(chunk_dict, ensure_ascii=False) + "\n")
                admin_docs_payload.append((doc_id, str(doc.get("status") or "approved"), chunk_dicts))
                total_chunks += len(chunk_dicts)
        BM25Retriever(persist_dir=root / "bm25", corpus_path=corpus).build_index(force=True)
        store = LegalVectorStore(
            persist_dir=root / "chroma",
            collection_name="vietlabor_chunks_v3",
            corpus_path=corpus,
        )
        _apply_chroma_delta(
            store=store,
            corpus=corpus,
            admin_docs_payload=admin_docs_payload,
            baseline_chroma=baseline_chroma,
            baseline_root=baseline_root,
            expected_total_chunks=total_chunks,
            batch_size=32,
        )
        if not store.is_index_valid(strict=True):
            raise AccountError("Chỉ mục chưa được đồng bộ đầy đủ.")
        # Recheck metadata/reviews immediately before activating. Failed/stale build
        # leaves the old index and source corpus untouched.
        current = accounts.rows("legal_documents", filters={"status": "in.(approved,indexed)"})

        def signature(docs):
            return sorted((d["id"], d["sha256"], d["updated_at"]) for d in docs)

        if signature(current) != signature(documents):
            raise AccountError("Kho văn bản đã thay đổi trong lúc lập chỉ mục. Hãy chạy lại.")
        (root / "complete.json").write_text(
            json.dumps({"version": version, "documents": [d["id"] for d in documents], "created_at": utcnow()}),
            encoding="utf-8",
        )
        temp = INDEX_DIR / (version + ".tmp")
        temp.write_text(json.dumps({"version": version}), encoding="utf-8")
        accounts.rpc("assert_admin_job_lease", {"job_id": job_id, "requested_lease": lease_token})
        os.replace(temp, POINTER)
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        cleanup_staging_dirs()
        raise
    cleanup_staging_dirs(keep_versions={version})
    for doc in documents:
        accounts.rest(
            "PATCH",
            "legal_documents",
            params={"id": "eq." + doc["id"], "updated_at": "eq." + doc["updated_at"]},
            body={"status": "indexed"},
        )
    return "Đã kích hoạt chỉ mục " + version + ". Phiên chat mới sử dụng phiên bản này."
