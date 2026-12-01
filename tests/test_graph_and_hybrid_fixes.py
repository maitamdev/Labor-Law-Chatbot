# -*- coding: utf-8 -*-
"""
Comprehensive tests for Knowledge Graph (`graph/`) and Hybrid / Graph / Cross-Encoder
Retrieval (`rag/hybrid_retriever.py`, `rag/hybrid_graph_retriever.py`, `rag/reranker.py`) fixes:
1. Canonical `VBHN_58_2025` law alias mapping & full `VERIFIED_METADATA` audit.
2. Citation extraction: 0 false self-referencing edges (BLLĐ Điều 139, Scope Điều 1, external laws),
   Unicode codes (`TT-BLĐTBXH`, `VBHN-BNV`, `NĐ-CP`), point-level `điểm a khoản 1 Điều 35`,
   alphanumeric `Điều 21a` / `khoản 8a Điều 154`, and list references (`các Điều 42, 43, 44`).
3. Canonical `:Article` (`{doc_id}#d{num}`) + `:Chunk`/`:Clause` model avoiding m x n explosion,
   plus `REPLACES` / `AMENDS` / `GUIDES` lineage generation & `GET_ARTICLE_LINEAGE`.
4. Thread-safe TTL caching & error invalidation on `Neo4jConnector.is_available()`.
5. Single-pass reranking (`reranker.rerank.call_count == 1`) in `HybridGraphRetriever` and
   safe `CrossEncoderReranker` candidate-pool capping, alphanumeric metadata, and offline fallback.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from config.metadata_registry import VERIFIED_METADATA
from config.settings import PRODUCTION_CORPUS_PATH
from graph.builder import (
    STATUTORY_DOC_MAPPING,
    KnowledgeGraphBuilder,
    extract_citations_from_text,
    resolve_target_doc_id,
)
from graph.connector import Neo4jConnector
from graph.queries import GET_ARTICLE_LINEAGE, GraphQueries
from graph.retriever import GraphRetriever, LegalGraphRetriever
from graph.schema import LegalNodeLabel, LegalRelationType, make_article_id, normalize_article_number
from rag.hybrid_graph_retriever import HybridGraphRetriever
from rag.hybrid_retriever import HybridRetriever
from rag.reranker import CrossEncoderReranker


# ---------------------------------------------------------------------------
# 1. Law Alias Mapping Audit (`VBHN_58_2025` & `VERIFIED_METADATA`)
# ---------------------------------------------------------------------------
class TestStatutoryDocMappingAudit:
    def test_social_insurance_law_maps_to_vbhn_58_2025_not_population_law(self):
        assert STATUTORY_DOC_MAPPING["luật bảo hiểm xã hội"] == "VBHN_58_2025"
        assert STATUTORY_DOC_MAPPING["luật bhxh"] == "VBHN_58_2025"
        assert STATUTORY_DOC_MAPPING["58/vbhn-vpqh"] == "VBHN_58_2025"
        assert STATUTORY_DOC_MAPPING["19/vbhn-vpqh"] == "VBHN_58_2025"
        assert STATUTORY_DOC_MAPPING["luật dân số"] == "LUAT_113_2025"
        assert STATUTORY_DOC_MAPPING["113/2025/qh15"] == "LUAT_113_2025"

    def test_every_verified_metadata_document_no_maps_to_exact_canonical_doc_id(self):
        for expected_doc_id, meta in VERIFIED_METADATA.items():
            doc_no = str(meta.get("document_no") or "").strip()
            assert doc_no, f"Missing document_no for {expected_doc_id}"
            assert STATUTORY_DOC_MAPPING.get(doc_no.lower()) == expected_doc_id, (
                f"{doc_no} failed to map to {expected_doc_id}"
            )
            resolved = resolve_target_doc_id(doc_no, source_doc_id="VBHN_18_2026")
            assert resolved == expected_doc_id


# ---------------------------------------------------------------------------
# 2. Citation Extraction & Zero False Self-Referencing Edges
# ---------------------------------------------------------------------------
class TestCitationExtractionAndZeroFalseSelfEdges:
    def test_point_clause_alphanumeric_unicode_and_list_citations(self):
        # Point-level + Unicode circular with Vietnamese Đ (`TT-BLĐTBXH`)
        cits_tt = extract_citations_from_text(
            "Thực hiện theo quy định tại điểm a khoản 1 Điều 35 của Bộ luật Lao động và Điều 4 Thông tư số 10/2020/TT-BLĐTBXH.",
            source_doc_id="ND_145_2020",
            source_doc_kind="nghi_dinh",
        )
        assert (cits_tt[0]["target_doc_id"], cits_tt[0]["target_article"], cits_tt[0]["target_clause"], cits_tt[0]["target_point"]) == (
            "VBHN_18_2026",
            35,
            "1",
            "a",
        )
        assert (cits_tt[1]["target_doc_id"], cits_tt[1]["target_article"]) == ("TT_10_2020", 4)

        # Alphanumeric article `Điều 21a` and amended clause `khoản 8a Điều 154`
        cits_alpha = extract_citations_from_text(
            "Áp dụng quy định tại Điều 21a và khoản 8a Điều 154 của Bộ luật này.",
            source_doc_id="VBHN_18_2026",
            source_doc_kind="bo_luat",
        )
        assert (cits_alpha[0]["target_doc_id"], cits_alpha[0]["target_article"]) == ("VBHN_18_2026", "21a")
        assert (cits_alpha[1]["target_doc_id"], cits_alpha[1]["target_article"], cits_alpha[1]["target_clause"]) == (
            "VBHN_18_2026",
            154,
            "8a",
        )

        # List citation `các Điều 42, 43, 44`
        cits_list = extract_citations_from_text(
            "Người sử dụng lao động có nghĩa vụ theo các Điều 42, 43 và 44 của Bộ luật Lao động.",
            source_doc_id="ND_145_2020",
            source_doc_kind="nghi_dinh",
        )
        assert [(c["target_doc_id"], c["target_article"]) for c in cits_list] == [
            ("VBHN_18_2026", 42),
            ("VBHN_18_2026", 43),
            ("VBHN_18_2026", 44),
        ]

        # VBHN-BNV Unicode consolidated document code
        cits_vbhn = extract_citations_from_text(
            "Theo quy định tại khoản 2 Điều 5 Văn bản hợp nhất số 04/VBHN-BNV.",
            source_doc_id="ND_145_2020",
        )
        assert (cits_vbhn[0]["target_doc_id"], cits_vbhn[0]["target_article"]) == ("VBHN_04_BNV_2026", 5)

    def test_unknown_external_laws_never_produce_false_self_edges(self):
        text = (
            "Trường hợp quy định tại khoản 5 Điều 328 của Bộ luật Tố tụng hình sự, "
            "khoản 4 Điều 49 của Luật Công nghiệp công nghệ số số 71/2025/QH15, "
            "Điều 26 của Luật Giáo dục và khoản 1 Điều 6 của Luật Xử lý vi phạm hành chính."
        )
        cits = extract_citations_from_text(
            text,
            source_doc_id="VBHN_18_2026",
            source_doc_kind="bo_luat",
        )
        assert all(c["target_doc_id"] is None for c in cits)

    def test_alphanumeric_articles_extracted_cleanly_from_synthetic_corpus(self, tmp_path: Path):
        corpus_file = tmp_path / "mini_corpus.jsonl"
        rows = [
            {
                "chunk_id": "VBHN_18_2026#d21a-k1",
                "doc_id": "VBHN_18_2026",
                "doc_title": "Bộ luật Lao động",
                "document_type": "Văn bản hợp nhất",
                "article_number": "21a",
                "clause_number": "1",
                "content": "1. Quy định bổ sung về nội dung đặc thù.",
            },
            {
                "chunk_id": "VBHN_18_2026#d154-k8a",
                "doc_id": "VBHN_18_2026",
                "doc_title": "Bộ luật Lao động",
                "document_type": "Văn bản hợp nhất",
                "article_number": 154,
                "clause_number": "8a",
                "content": "8a. Trường hợp thực hiện theo quy định tại Điều 21a của Bộ luật này và Điều 12 của Luật Giáo dục.",
            },
            {
                "chunk_id": "VBHN_18_2026#d12",
                "doc_id": "VBHN_18_2026",
                "doc_title": "Bộ luật Lao động",
                "document_type": "Văn bản hợp nhất",
                "article_number": 12,
                "content": "Điều 12. Trách nhiệm quản lý lao động.",
            },
        ]
        corpus_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

        builder = KnowledgeGraphBuilder(connector=Neo4jConnector(enabled=False), corpus_path=corpus_file)
        refs = builder.extract_references_from_corpus()
        assert len(refs) == 1
        assert refs[0]["source_article"] == 154
        assert refs[0]["target_doc_id"] == "VBHN_18_2026"
        assert refs[0]["target_article"] == "21a"
        assert refs[0]["target_article_id"] == "VBHN_18_2026#d21a"

    def test_amendment_source_extraction_and_bare_self_edge_guard(self, tmp_path: Path):
        corpus_file = tmp_path / "amendment_source_corpus.jsonl"
        rows = [
            {
                "chunk_id": "VBHN_18_2026#d29",
                "doc_id": "VBHN_18_2026",
                "doc_title": "Bộ luật Lao động",
                "document_type": "Văn bản hợp nhất",
                "article_number": 29,
                "content": "Điều 29. Chuyển người lao động làm công việc khác so với hợp đồng lao động.",
            },
            {
                "chunk_id": "VBHN_18_2026#d139-k5",
                "doc_id": "VBHN_18_2026",
                "doc_title": "Bộ luật Lao động",
                "document_type": "Văn bản hợp nhất",
                "article_number": 139,
                "clause_number": "5",
                "content": "5. Thời gian nghỉ thai sản khi sinh con thứ hai được kéo dài.",
                "amendment_source": (
                    "Khoản này được sửa đổi, bổ sung theo quy định tại khoản 1 Điều 29 của Luật Dân số số 113/2025/QH15; "
                    "xem thêm theo quy định tại Điều 29."
                ),
            },
            {
                "chunk_id": "LUAT_113_2025#d29-k1",
                "doc_id": "LUAT_113_2025",
                "doc_title": "Luật Dân số",
                "document_type": "Luật",
                "article_number": 29,
                "clause_number": "1",
                "content": "1. Sửa đổi, bổ sung khoản 5 Điều 139 của Bộ luật Lao động.",
            },
        ]
        corpus_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

        builder = KnowledgeGraphBuilder(connector=Neo4jConnector(enabled=False), corpus_path=corpus_file)
        refs = builder.extract_references_from_corpus()
        amends = builder.extract_amendments_from_corpus()

        d139_refs = [r for r in refs if r["source_doc_id"] == "VBHN_18_2026" and r["source_article"] == 139]
        assert len(d139_refs) == 1
        assert d139_refs[0]["target_doc_id"] == "LUAT_113_2025"
        assert d139_refs[0]["target_article"] == 29
        # Bare `Điều 29` inside amendment_source must NEVER false-self-edge to VBHN_18_2026#d29
        assert not any(r["target_doc_id"] == "VBHN_18_2026" and r["target_article"] == 29 for r in d139_refs)
        assert any(
            e["source_article_id"] == "LUAT_113_2025#d29" and e["target_article_id"] == "VBHN_18_2026#d139"
            for e in amends
        )

    @pytest.mark.local_data
    def test_real_corpus_blld_dieu_139_and_zero_false_self_edges(self):
        builder = KnowledgeGraphBuilder(connector=Neo4jConnector(enabled=False))
        refs = builder.extract_references_from_corpus()

        # BLLĐ Điều 139 cites Luật Dân số 113/2025/QH15 Điều 29 -> MUST map to LUAT_113_2025#d29, NEVER VBHN_18_2026#d29!
        d139_refs = [
            r for r in refs if r["source_doc_id"] == "VBHN_18_2026" and r["source_article"] == 139
        ]
        assert any(r["target_doc_id"] == "LUAT_113_2025" and r["target_article"] == 29 for r in d139_refs)
        assert not any(r["target_doc_id"] == "VBHN_18_2026" and r["target_article"] == 29 for r in d139_refs)

        # BLLĐ Điều 156 citing Luật Công nghiệp công nghệ số Điều 49 must NOT self-edge to BLLĐ Điều 49
        assert not any(
            r["source_doc_id"] == "VBHN_18_2026"
            and r["source_article"] == 156
            and r["target_doc_id"] == "VBHN_18_2026"
            and r["target_article"] == 49
            for r in refs
        )

        # ND_145_2020 Điều 1 (scope lead-in) and Điều 41 must point to VBHN_18_2026, never self-edge ND_145_2020
        nd145_d1_targets = {
            r["target_doc_id"]
            for r in refs
            if r["source_doc_id"] == "ND_145_2020" and r["source_article"] == 1
        }
        assert nd145_d1_targets == {"VBHN_18_2026"}

        # Cross-references to Luật Bảo hiểm xã hội must map to VBHN_58_2025
        bhxh_refs = [r for r in refs if r["target_doc_id"] == "VBHN_58_2025" and r["source_doc_id"] != "VBHN_58_2025"]
        assert len(bhxh_refs) >= 50


# ---------------------------------------------------------------------------
# 3. Canonical Graph Model (No m x n Explosion) & Lineage (`REPLACES`/`AMENDS`)
# ---------------------------------------------------------------------------
class TestCanonicalGraphModelAndLineage:
    @pytest.mark.local_data
    def test_canonical_articles_map_to_valid_corpus_chunk_ids_without_duplication(self):
        corpus_chunk_ids = set()
        distinct_doc_articles = set()
        with open(PRODUCTION_CORPUS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                corpus_chunk_ids.add(row["chunk_id"])
                art = normalize_article_number(row.get("article_number"))
                if row.get("doc_id") and art is not None:
                    distinct_doc_articles.add((row["doc_id"], art))

        builder = KnowledgeGraphBuilder(connector=Neo4jConnector(enabled=False))
        docs_map, chapters, articles, chunks = builder._collect_corpus_graph_entities()

        assert LegalNodeLabel.CHUNK.value == "Chunk"
        assert LegalRelationType.HAS_CHUNK.value == "HAS_CHUNK"
        assert len(articles) == len(distinct_doc_articles)
        article_ids = {a["article_id"] for a in articles}
        assert len(article_ids) == len(articles)
        assert make_article_id("VBHN_18_2026", 35) in article_ids

        # Every canonical Article primary chunk_id and chunk_ids entry must exist in legal_documents_v3.jsonl
        for art in articles:
            assert art["chunk_id"] in corpus_chunk_ids
            assert all(cid in corpus_chunk_ids for cid in art["chunk_ids"])

    @pytest.mark.local_data
    def test_lineage_extraction_and_build_avoids_cartesian_explosion(self, tmp_path: Path):
        builder = KnowledgeGraphBuilder(connector=Neo4jConnector(enabled=False))
        docs_map, _, _, _ = builder._collect_corpus_graph_entities()
        lineage = builder.extract_lineage_from_metadata(known_docs=docs_map)
        art_amends = builder.extract_amendments_from_corpus()

        replaces_pairs = {(e["source_doc_id"], e["target_doc_id"]) for e in lineage["replaces"]}
        amends_pairs = {(e["source_doc_id"], e["target_doc_id"]) for e in lineage["amends"]}
        guides_pairs = {(e["source_doc_id"], e["target_doc_id"]) for e in lineage["guides"]}

        assert ("ND_283_2026", "ND_12_2022") in replaces_pairs
        assert ("ND_35_2022", "ND_145_2020") in amends_pairs
        assert ("ND_10_2024", "ND_145_2020") in amends_pairs
        assert ("ND_158_2025", "ND_135_2020") in amends_pairs
        assert ("ND_145_2020", "VBHN_18_2026") in guides_pairs

        art_amend_pairs = {(e["source_article_id"], e["target_article_id"]) for e in art_amends}
        assert ("LUAT_113_2025#d29", "VBHN_18_2026#d139") in art_amend_pairs
        assert ("LUAT_113_2025#d29", "VBHN_58_2025#d53") in art_amend_pairs

        # Verify build_from_corpus writes canonical 1-to-1 Article edges (not m x n clause cross-products)
        mini_corpus = tmp_path / "cartesian_check.jsonl"
        rows = [
            {"chunk_id": f"ND_145_2020#d7-k{i}", "doc_id": "ND_145_2020", "article_number": 7, "clause_number": str(i),
             "content": f"{i}. Hướng dẫn theo quy định tại khoản 1 Điều 35 của Bộ luật Lao động."}
            for i in (1, 2, 3)
        ] + [
            {"chunk_id": f"VBHN_18_2026#d35-k{j}", "doc_id": "VBHN_18_2026", "article_number": 35, "clause_number": str(j),
             "content": f"{j}. Quyền đơn phương chấm dứt hợp đồng lao động."}
            for j in (1, 2, 3, 4)
        ]
        mini_corpus.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

        recorded_writes: List[tuple[str, List[Dict[str, Any]]]] = []
        mock_conn = MagicMock(spec=Neo4jConnector)
        mock_conn.is_available.return_value = True
        mock_conn.run_query.return_value = []
        mock_conn.run_write_batch.side_effect = lambda cypher, batch: (recorded_writes.append((cypher, list(batch))) or len(batch))

        mini_builder = KnowledgeGraphBuilder(connector=mock_conn, corpus_path=mini_corpus)
        stats = mini_builder.build_from_corpus()

        assert stats["articles"] == 2  # NOT 7!
        assert stats["chunks"] == 7
        assert stats["references"] == 1  # 1 canonical edge, NOT 3 x 4 = 12!

        # Verify GET_ARTICLE_LINEAGE query supports OPTIONAL chapter + REPLACES/AMENDS/GUIDES
        assert "OPTIONAL MATCH (doc)-[:HAS_CHAPTER]->(ch:Chapter)" in GET_ARTICLE_LINEAGE
        assert "REPLACES" in GET_ARTICLE_LINEAGE and "AMENDS" in GET_ARTICLE_LINEAGE
        mock_conn.run_query.return_value = [{"doc_id": "ND_283_2026", "replaces_docs": ["ND_12_2022"]}]
        g_ret = GraphRetriever(connector=mock_conn)
        assert g_ret is not None and isinstance(g_ret, LegalGraphRetriever)
        lin_row = g_ret.get_article_lineage("ND_283_2026", 23)
        assert lin_row is not None and lin_row["replaces_docs"] == ["ND_12_2022"]
        assert GraphQueries.RELATED_ARTICLE_CHUNKS is not None


# ---------------------------------------------------------------------------
# 4. Neo4jConnector Health Check TTL Caching & Invalidation
# ---------------------------------------------------------------------------
class TestNeo4jConnectorHealthCheckTTL:
    def test_is_available_ttl_cache_and_error_invalidation(self):
        fake_now = [100.0]
        conn = Neo4jConnector(enabled=False, ttl_seconds=30.0, time_fn=lambda: fake_now[0])

        mock_driver = MagicMock()
        conn._driver = mock_driver
        conn._connected = True

        # First call verifies connectivity; subsequent concurrent/sequential calls within 30s hit cache
        assert conn.is_available() is True
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: conn.is_available(), range(8)))
        assert all(results)
        assert conn.is_connected() is True
        assert mock_driver.verify_connectivity.call_count == 1

        # Advance clock within TTL -> still cached
        fake_now[0] += 29.5
        assert conn.is_available() is True
        assert mock_driver.verify_connectivity.call_count == 1

        # Advance clock past TTL (30s) -> re-verifies once
        fake_now[0] += 1.0
        assert conn.is_available() is True
        assert mock_driver.verify_connectivity.call_count == 2

        # Simulate connection failure during run_query -> invalidates cache immediately!
        session_cm = MagicMock()
        session_cm.__enter__.side_effect = ConnectionError("Bolt socket dropped")
        mock_driver.session.return_value = session_cm

        assert conn.run_query("MATCH (n) RETURN n") == []
        # Even without advancing clock, next is_available() must re-probe immediately
        mock_driver.verify_connectivity.side_effect = ConnectionError("Server unreachable")
        assert conn.is_available() is False
        assert mock_driver.verify_connectivity.call_count == 3


# ---------------------------------------------------------------------------
# 5. Single-Pass Reranking in HybridGraphRetriever & Safe CrossEncoderReranker
# ---------------------------------------------------------------------------
class _StubBM25:
    def retrieve(self, query: str, top_k: int = 20):
        return [
            {
                "chunk_id": "VBHN_18_2026#d97-k1",
                "score": 10.0,
                "content": "Trả lương đúng hạn cho người lao động.",
                "retrieval_text": "",
                "metadata": {"doc_id": "VBHN_18_2026", "article_number": "97", "status": "CURRENT"},
            },
            {
                "chunk_id": "VBHN_18_2026#d154-k8a",
                "score": 8.0,
                "content": "Trường hợp quy định tại khoản 8a Điều 154.",
                "retrieval_text": "",
                "metadata": {"doc_id": "VBHN_18_2026", "article_number": "154", "clause_number": "8a", "status": "CURRENT"},
            },
        ][:top_k]

    def get_chunk(self, cid: str, score: float = 0.0):
        return {
            "chunk_id": cid,
            "score": score,
            "content": f"Mức phạt tiền quy định tại {cid}.",
            "retrieval_text": "",
            "metadata": {"doc_id": "ND_283_2026", "article_number": "23", "status": "CURRENT"},
        }


class _StubDense:
    def retrieve(self, query: str, top_k: int = 20, where=None):
        return [
            {
                "chunk_id": "VBHN_18_2026#d97-k1",
                "score": 0.92,
                "content": "Trả lương đúng hạn cho người lao động.",
                "retrieval_text": "",
                "metadata": {"doc_id": "VBHN_18_2026", "article_number": "97", "status": "CURRENT"},
            }
        ][:top_k]


class TestSinglePassRerankingAndSafeCrossEncoder:
    def test_hybrid_graph_retriever_reranks_only_once_over_combined_pool(self):
        mock_graph = MagicMock(spec=LegalGraphRetriever)
        mock_graph.is_available.return_value = True
        mock_graph.expand_related_chunks.return_value = [
            {
                "chunk_id": "ND_283_2026#d23-k2",
                "doc_id": "ND_283_2026",
                "article_number": 23,
                "seed_doc_id": "VBHN_18_2026",
                "seed_article": 97,
                "relation": "PENALIZES",
            }
        ]

        mock_reranker = MagicMock(spec=CrossEncoderReranker)
        mock_reranker.max_candidates = 20
        mock_reranker.rerank.side_effect = lambda query, cands, top_k=None: list(reversed(cands))[:top_k]

        retriever = HybridGraphRetriever(
            bm25_retriever=_StubBM25(),  # type: ignore[arg-type]
            dense_retriever=_StubDense(),  # type: ignore[arg-type]
            graph_retriever=mock_graph,
            reranker=mock_reranker,
            use_reranker=True,
        )

        out = retriever.retrieve("Chậm trả lương bị phạt bao nhiêu tiền?", top_k=5)
        assert mock_reranker.rerank.call_count == 1
        passed_pool = mock_reranker.rerank.call_args.args[1]
        passed_ids = {c["chunk_id"] for c in passed_pool}
        assert "VBHN_18_2026#d97-k1" in passed_ids
        assert "ND_283_2026#d23-k2" in passed_ids
        assert len(out) == 3

        # Also verify single rerank call when Neo4j is offline!
        mock_reranker.rerank.reset_mock()
        mock_graph.is_available.return_value = False
        out_offline = retriever.retrieve("Chậm trả lương bị phạt bao nhiêu tiền?", top_k=5)
        assert mock_reranker.rerank.call_count == 1
        assert len(out_offline) == 2

    def test_hybrid_retriever_apply_rerank_false_skips_reranker(self):
        mock_reranker = MagicMock(spec=CrossEncoderReranker)
        mock_reranker.max_candidates = 20
        hybrid = HybridRetriever(
            bm25_retriever=_StubBM25(),  # type: ignore[arg-type]
            dense_retriever=_StubDense(),  # type: ignore[arg-type]
            reranker=mock_reranker,
            use_reranker=True,
        )
        res = hybrid.retrieve("trả lương", top_k=2, apply_rerank=False)
        assert len(res) == 2
        assert mock_reranker.rerank.call_count == 0

    def test_cross_encoder_reranker_caps_candidates_handles_alphanumeric_and_offline_cache(self, monkeypatch):
        reranker = CrossEncoderReranker(model_name="nonexistent/local-only-model-xyz", device="cpu", max_candidates=20)
        # Offline fallback: missing model in local cache must NOT hang or download remotely
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        assert reranker.load_model() is False

        # Empty & metadata=None & alphanumeric metadata safety with active mock predictor
        reranker_active = CrossEncoderReranker(device="cpu", max_candidates=20)
        fake_model = MagicMock()
        fake_model.predict.side_effect = lambda pairs, **kw: [float(i) for i in range(len(pairs))]
        reranker_active._model = fake_model
        reranker_active._initialized = True

        assert reranker_active.rerank("câu hỏi", []) == []
        assert reranker_active.rerank("câu hỏi", [{"chunk_id": "c1"}], top_k=0) == []

        cands_30 = [
            {
                "chunk_id": f"VBHN_18_2026#d21a-k8a-{i}",
                "score": 1.0 / (i + 1),
                "content": f"Nội dung điều khoản {i}",
                "metadata": (
                    None
                    if i == 0
                    else {"doc_title": "BLLĐ", "article_number": "21a", "clause_number": "8a", "point": "đ"}
                ),
            }
            for i in range(30)
        ]
        ranked = reranker_active.rerank("quy định tại Điều 21a khoản 8a", cands_30, top_k=10)
        assert len(ranked) == 10
        assert fake_model.predict.call_count == 1
        predicted_pairs = fake_model.predict.call_args.args[0]
        assert len(predicted_pairs) == 20  # Strictly capped at max_candidates=20!
        assert "Điều 21a" in predicted_pairs[1][1] and "Khoản 8a" in predicted_pairs[1][1]
        # Highest score among 0..19 is index 19
        assert ranked[0]["chunk_id"] == "VBHN_18_2026#d21a-k8a-19"
