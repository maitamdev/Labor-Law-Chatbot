import re
from types import SimpleNamespace

import pytest

from app.chat_service import ChatService, _retrieval_trace
from rag.chain import VietLaborRAGChain, _read_model_answer
from rag.claim_condition_guard import verify_answer_claims
from rag.context_builder import ContextBuilder
from rag.deferred_retriever import DeferredHybridRetriever
from rag.employee_questions import leave_balance
from rag.hybrid_retriever import fuse_issue_rankings
from rag.issue_decomposer import IssueDecomposer
from rag.query_processor import numbered_questions
from rag.statutory_lookup import lookup_topic
from rag.statutory_reference import parse_requested_provision
from scripts.evaluate_independent_benchmark import score_source_stages
from ui.components.approved_layout import render_citations, render_retrieval_trace


@pytest.fixture
def service():
    def unexpected_search():
        pytest.fail("The complete provisions for this request are in the local corpus")
    return ChatService(VietLaborRAGChain(hybrid_retriever=DeferredHybridRetriever(unexpected_search)))


@pytest.mark.local_data
def test_numbered_questions_keep_order_and_cite_only_their_own_provisions(service):
    q = "1. Hợp đồng lao động có những loại nào? 2. Thời gian thử việc tối đa bao lâu? 3. Nghỉ phép năm được bao nhiêu ngày?"
    result = service.ask(q, bypass_cache=True)
    assert len(IssueDecomposer().decompose(q)) == 3
    assert [set(c["article"] for c in f["citations"]) for f in result["findings"]] == [
        {"20"}, {"24", "25"}, {"113", "114", "66"},
    ]
    assert all(f"### {i}. " in result["answer"] and f"Căn cứ cho ý {i}" in render_citations(result)
               for i in (1, 2, 3))
    assert numbered_questions("Khoản 1. Điều 2. có quy định gì?") == []


@pytest.mark.local_data
def test_reassignment_paraphrase_requires_exception_before_notice(service):
    q = ("Chị Hiền ký hợp đồng 36 tháng ở vị trí KCS, nhưng công ty bắt chị cắt chỉ thừa suốt 3 tháng. "
         "Chị đề nghị bố trí đúng công việc. Chị nghỉ không báo trước có trái luật không?")
    p = service.ask(q, bypass_cache=True)
    assert p["answer"].startswith("**Chị Hiền có cơ sở") and "nếu" in p["answer"]
    assert {"29", "35", "39"} == {c["article"] for c in p["citations"]}
    assert "số ngày làm việc thực tế" in p["answer"]


@pytest.mark.local_data
@pytest.mark.parametrize("leave_first,term,worked,leave_days,notice", [
    (True, 24, "tròn một năm", 12, "30 ngày"),
    (False, 8, "được 4 tháng", 4, "3 ngày làm việc"),
])
def test_two_personal_rights_keep_shared_facts_and_separate_evidence(service, leave_first, term, worked, leave_days, notice):
    facts = f"Tôi ký hợp đồng {term} tháng, làm văn phòng trong điều kiện bình thường, đến nay đã làm {worked}."
    leave = "Tôi được nghỉ phép năm mấy ngày?"
    exit_job = "Nếu tôi muốn nghỉ việc để sang công ty khác thì tôi phải báo trước bao lâu?"
    parts = (leave, exit_job) if leave_first else (exit_job, leave)
    query = " ".join((facts, *parts))
    issues = IssueDecomposer().decompose(query)
    assert len(issues) == 2 and issues[1].semantic_query.startswith(parts[1])
    resignation = issues[1] if leave_first else issues[0]
    assert "MULTIPLE_CONTRACTS" not in resignation.legal_events
    result = service.ask(query, bypass_cache=True)
    assert len(result["findings"]) == 2
    vacation, termination = result["findings"] if leave_first else result["findings"][::-1]
    assert f"{leave_days} ngày làm việc" in vacation["text"]
    assert notice in termination["text"]
    assert "113" in {str(c["article"]) for c in vacation["citations"]}
    assert "35" in {str(c["article"]) for c in termination["citations"]}
    assert "35" not in {str(c["article"]) for c in vacation["citations"]}
    assert "113" not in {str(c["article"]) for c in termination["citations"]}


@pytest.mark.local_data
def test_consent_and_pay_do_not_share_evidence(service):
    p = service.ask("Tôi có được từ chối tăng ca không? Nếu đồng ý làm thêm thì công ty phải trả lương làm thêm giờ như thế nào?")
    rights, pay = p["findings"]
    assert "sức khỏe" in rights["text"] and {c["article"] for c in rights["citations"]} == {"107", "108"}
    assert "300%" in pay["text"] and "98" in {c["article"] for c in pay["citations"]}
    assert not ({c["chunk_id"] for c in rights["citations"]} & {c["chunk_id"] for c in pay["citations"]})


@pytest.mark.local_data
def test_balance_asks_only_for_remaining_facts_and_handles_fractional_days(service):
    p = service.ask("Tôi còn mấy ngày phép năm sau khi đã dùng một số ngày?")
    assert p["needs_clarification"] and not p["suggested_followups"]
    p = service.ask("Tổng cộng 12 ngày phép năm.")
    assert p["needs_clarification"] and "đã dùng" in p["answer"] and "tổng số ngày" not in p["answer"]
    p = service.ask("Tôi đã nghỉ 4,5 ngày.")
    assert "**7,5 ngày phép**" in p["answer"] and not p["needs_clarification"]
    assert p["citations"]
    assert leave_balance("Tôi đã nghỉ việc, còn mấy ngày phép năm cần thanh toán?") is None


@pytest.mark.local_data
@pytest.mark.parametrize(("month", "reference", "grant", "decree"), [
    ("6/2026", "2.340.000", "4.680.000", "73/2024"),
    ("7/2026", "2.530.000", "5.060.000", "161/2026"),
])
def test_birth_grant_uses_event_month_and_links_the_actual_rate_source(service, month, reference, grant, decree):
    q = (f"Tháng {month}, người mẹ đủ điều kiện thai sản sinh một con. Ngoài thời gian nghỉ, "
         "trợ cấp một lần khi sinh con bằng bao nhiêu lần mức tham chiếu, mức tham chiếu là bao nhiêu?")
    p = service.ask(q, bypass_cache=True)
    assert all(value in p["answer"] for value in (reference, grant, decree, "2 lần"))
    rate_id = "ND_" + decree.replace("/", "_") + "#d3-k2"
    sources = {c["chunk_id"]: c for c in p["citations"]}
    assert set(sources) == {"VBHN_58_2025#d58-k1", "VBHN_58_2025#d58-k4", "VBHN_58_2025#d141-k13", rate_id}
    assert reference + " đồng/tháng" in sources[rate_id]["excerpt"]


@pytest.mark.local_data
def test_proof_of_fault_must_address_the_employers_burden(service):
    p = service.ask("Nếu người lao động tự ý bỏ việc, bao nhiêu ngày cộng dồn thì bị sa thải và ai phải chứng minh lỗi?")
    assert "Công ty phải chứng minh" in p["answer"]
    assert any(c["chunk_id"].endswith("#d122-k1-a") for c in p["citations"])


@pytest.mark.local_data
def test_alternative_wage_rates_are_not_personal_salary(service):
    q = "Mức lương tối thiểu vùng II là 4.410.000 đồng hay 4.730.000 đồng?"
    p = service.ask(q)
    assert p["needs_clarification"] and "kỳ lương" in p["answer"]
    p = service.ask("Kỳ lương tháng 8/2025.")
    assert "4.410.000" in p["answer"] and not p["needs_clarification"]
    assert any(c["chunk_id"].startswith("ND_74_2024#") for c in p["citations"])


def test_interrupted_model_stream_discards_incomplete_text_and_retries_only_once():
    from httpx import ReadError
    class Interrupted:
        def __init__(self, recover):
            self.calls = 0
            self.recover = recover

        def stream(self, _messages):
            self.calls += 1
            if self.calls == 1 or not self.recover:
                yield "incomplete"
                raise ReadError("connection interrupted")
            yield "complete answer"

    model = Interrupted(True)
    assert _read_model_answer(model, [], stream=True) == "complete answer" and model.calls == 2
    model = Interrupted(False)
    with pytest.raises(ReadError):
        _read_model_answer(model, [], stream=True)
    assert model.calls == 2


def test_fusion_preserves_each_issues_best_hit_and_does_not_mutate_shared_rows():
    a, b, shared = [{"chunk_id": key} for key in ("A", "B", "shared")]
    merged = fuse_issue_rankings({"one": [a, shared, a], "two": [b, shared]})
    assert [r["chunk_id"] for r in merged] == ["A", "B", "shared"]
    assert merged[-1]["issue_ranks"] == {"one": 2, "two": 2} and "issue_ranks" not in shared


@pytest.mark.local_data
def test_context_expansion_cannot_take_another_issues_primary_clause():
    builder = ContextBuilder(max_chunks=12, max_context_chars=16000)
    day, night = [builder._get_chunk_by_id("VBHN_18_2026#d98-" + clause) for clause in ("k1", "k2")]
    ctx = builder.build_context([day, night], multi_issue_candidates={"day": [day], "night": [night]},
                                expand_siblings=True, enforce_statutory_bridge=False)
    owners = {b.chunk_id: b.issue_id for b in ctx.evidence_blocks}
    assert owners[day["chunk_id"]] == "day" and owners[night["chunk_id"]] == "night"


def test_trace_keeps_candidates_separate_from_citations_and_escapes_excerpt():
    rows = [dict(chunk_id=f"D#d{i}", content="<b>đoạn luật</b>", bm25_rank=i,
                 metadata={"article_number": i}) for i in range(1, 14)]
    trace = _retrieval_trace(SimpleNamespace(retrieved_chunks=[rows[0], *rows]), {"D#d2"})
    assert len(trace) == 10 and [r["chunk_id"] for r in trace if r["cited"]] == ["D#d2"]
    html = render_retrieval_trace({"retrieval_trace": trace})
    assert "&lt;b&gt;" in html and "Từ khóa #1" in html and html.count("Đã viện dẫn") == 1
    stages = score_source_stages([["D#d1"], ["D#d2-k3"]], {
        "retrieval_trace": trace, "locked_chunk_ids": ["D#d2-k3"], "citations": [],
    })
    assert [stages[k]["matched"] for k in ("retrieved_at_10", "selected", "cited")] == [1, 1, 0]


@pytest.mark.local_data
def test_lateness_fine_and_request_for_all_disciplinary_measures(service):
    answer = service.ask("Đi trễ 10 phút bị trưởng ca trừ phắt 200 ngàn tiền phạt vào bảng lương cuối tháng có đúng luật không?")
    assert "không được phạt tiền" in answer["answer"] and "khiển trách" not in answer["answer"]
    assert {c["chunk_id"] for c in answer["citations"]} == {"VBHN_18_2026#d127-k2"}
    assert lookup_topic("Công ty có được phạt tiền nhân viên đi muộn không?").key == "fine_for_lateness"
    assert lookup_topic("Tôi đi muộn và làm mất thiết bị, công ty có được trừ lương để phạt không?") is None
    other = service.ask("Có mấy hình thức xử lý kỷ luật lao động?")
    assert {"1", "2", "3", "4"} == {str(c["clause"]) for c in other["citations"]}
    for form in ("Khiển trách", "nâng lương", "Cách chức", "Sa thải"):
        assert form in other["answer"]


def test_validator_rejects_a_partial_list_presented_as_exhaustive():
    partial = "Người sử dụng lao động chỉ được xử lý kỷ luật bằng khiển trách hoặc kéo dài thời hạn nâng lương."
    evidence = ["Điều 124. Hình thức xử lý kỷ luật lao động. 1. Khiển trách. 2. Kéo dài thời hạn nâng lương không quá 06 tháng."]
    assert any(e.category == "incomplete_enumeration" for e in verify_answer_claims(partial, evidence))
    examples = "Một ví dụ về hình thức xử lý kỷ luật là khiển trách."
    assert not verify_answer_claims(examples, evidence)
    complete = partial[:-1] + ", cách chức hoặc sa thải."
    assert not verify_answer_claims(complete, [*evidence, "3. Cách chức. 4. Sa thải."])


@pytest.mark.local_data
def test_general_employer_notice_exception_keeps_each_referenced_condition(service):
    answer = service.ask("Khi nào công ty được đơn phương chấm dứt hợp đồng không cần báo trước?")
    assert {c["chunk_id"] for c in answer["citations"]} == {
        "VBHN_18_2026#d36-k3", "VBHN_18_2026#d36-k1-d", "VBHN_18_2026#d36-k1-e", "VBHN_18_2026#d31",
    }
    assert "có thỏa thuận hoặc pháp luật có quy định khác" in answer["answer"]
    assert "05 ngày làm việc liên tục" in answer["answer"] and "không có lý do chính đáng" in answer["answer"]
    assert lookup_topic("Tôi đang có thai, công ty đơn phương chấm dứt hợp đồng không báo trước có hợp pháp không?") is None


def test_compound_leave_and_insurance_fallback_has_two_independent_subjects():
    from rag.legal_issue_parser import LegalIssueParser

    q = 'Tôi có hợp đồng lao động. Trong một năm tôi được bao nhiêu ngày nghỉ phép, và quyền lợi BHXH là gì?'
    issues = IssueDecomposer().decompose(q)
    assert [i.domain for i in issues] == ['CORE_LABOR', 'SOCIAL_INSURANCE']
    assert 'ngày nghỉ phép' in issues[0].raw_issue_text and 'BHXH' not in issues[0].raw_issue_text
    assert 'BHXH' in issues[1].raw_issue_text and 'hợp đồng' not in issues[1].raw_issue_text
    assert 'contract_definition' not in LegalIssueParser().parse(q).qualifiers
    assert 'contract_definition' in LegalIssueParser().parse('Hợp đồng lao động là gì?').qualifiers


def test_two_workers_do_not_share_insurance_type_or_personal_status():
    q = ("Tôi 16 tuổi nghỉ phép năm thì công ty hay BHXH trả lương? "
         "Chị tôi đóng BHXH tự nguyện có được hưởng chế độ ốm đau không?")
    first, second = IssueDecomposer().decompose(q)
    assert [first.issue_id, second.issue_id] == ["issue_1", "issue_2"]
    assert "tự nguyện" not in first.retrieval_query and "16 tuổi" not in second.retrieval_query
    assert "16 tuổi" not in second.raw_issue_text and "Chị tôi" in second.raw_issue_text
    assert len(IssueDecomposer().decompose("Tôi có thai nhưng công ty lại sa thải tôi. Công ty làm vậy đúng không? Vì sao?")) == 1


@pytest.mark.local_data
def test_leave_pay_and_voluntary_sickness_cite_the_clause_for_each_issue(service):
    q = ("Ngày phép năm của tôi thì công ty trả lương hay quỹ BHXH chi? "
         "Chị tôi chỉ đóng BHXH tự nguyện thì có được hưởng chế độ ốm đau khi phải nghỉ ở nhà không?")
    reply = service.ask(q, bypass_cache=True)
    leave, insurance = reply["findings"]
    assert {c["chunk_id"] for c in leave["citations"]} == {"VBHN_18_2026#d113-k1", "VBHN_18_2026#d94-k1", "ND_145_2020#d67-k2"}
    assert {c["chunk_id"] for c in insurance["citations"]} == {"VBHN_58_2025#d4-k3"}
    assert "công ty trả nguyên lương" in reply["answer"].lower() and "không được hưởng chế độ ốm đau" in reply["answer"]
    from rag.statutory_lookup import _benefit_coverage
    assert _benefit_coverage("Trước đây tôi đóng BHXH bắt buộc sau đó chuyển sang BHXH tự nguyện, có hưởng ốm đau?") is None


def test_provisions_keep_implementing_decrees_and_homonymous_articles():
    from rag.chain import _domestic_worker_provision, _substantive_first

    rows = [{"metadata": {"doc_id": doc, "article_number": art}} for doc, art in (
        ("ND_145_2020", 64), ("ND_283_2026", 20), ("VBHN_58_2025", 162), ("VBHN_18_2026", 162),
    )]
    assert _substantive_first(rows) == [rows[0], rows[2], rows[3], rows[1]]
    assert [_domestic_worker_provision(c) for c in rows] == [False, False, False, True]


@pytest.mark.parametrize(("covered_after", "improved"), [
    (["OVERTIME_CONSENT"], False),
    (["OVERTIME_LIMIT"], False),
    (["OVERTIME_CONSENT", "OVERTIME_LIMIT"], True),
])
def test_search_retry_cannot_trade_away_an_already_supported_requirement(covered_after, improved):
    issue = SimpleNamespace(raw_query="Tăng ca cần đồng ý không và giới hạn bao lâu?",
                            required_evidence_roles=["OVERTIME_CONSENT", "OVERTIME_LIMIT"])
    initial = SimpleNamespace(locked_evidence_blocks=[SimpleNamespace(evidence_roles=["OVERTIME_CONSENT"])])
    retry = SimpleNamespace(locked_evidence_blocks=[SimpleNamespace(evidence_roles=covered_after)])
    initial_hits = [{"chunk_id": "consent"}]
    retry_hits = [{"chunk_id": "limit"}]
    chain = SimpleNamespace(_retrieve_issue=lambda *args, **kwargs: retry_hits,
                            _eligible_candidates=lambda rows, *args, **kwargs: rows,
                            evidence_selector=SimpleNamespace(select_evidence=lambda *args: retry))
    selected, hits = VietLaborRAGChain._repair_role_coverage(chain, issue, initial, initial_hits,
                                                              applicability_query=issue.raw_query, forbidden=[])
    assert selected is (retry if improved else initial)
    assert hits == (retry_hits + initial_hits if improved else initial_hits)


@pytest.mark.local_data
@pytest.mark.parametrize(("question", "clause"), [
    ("Em 14 tuổi, công ty có được xếp ca làm trùng lịch học không?", "d145-k1-b"),
    ("Em 14 tuổi, một tuần được làm việc tối đa bao nhiêu giờ?", "d146-k1"),
])
def test_school_timetable_and_work_hour_ceiling_have_different_evidence(service, question, clause):
    result = service.ask(question, bypass_cache=True)
    assert {item["chunk_id"] for item in result["citations"]} == {"VBHN_18_2026#" + clause}


@pytest.mark.parametrize("use_graph", [False, True])
def test_vector_and_reranker_use_original_issue_and_lexical_search_uses_its_hints(use_graph):
    from unittest.mock import Mock

    from rag.hybrid_graph_retriever import HybridGraphRetriever
    from rag.hybrid_retriever import HybridRetriever

    row = dict(chunk_id="A", score=1, content="nguồn", metadata={})
    lexical, dense, ranker = Mock(), Mock(), Mock(max_candidates=20)
    lexical.retrieve.return_value = dense.retrieve.return_value = [row]
    ranker.rerank.side_effect = lambda q, rows, top_k: rows[:top_k]
    cls = HybridGraphRetriever if use_graph else HybridRetriever
    graph = Mock()
    graph.is_available.return_value = False
    r = cls(bm25_retriever=lexical, dense_retriever=dense, reranker=ranker,
            use_reranker=True, **({"graph_retriever": graph} if use_graph else {}))
    question = "Ai trả lương ngày phép?"
    terms = question + " nghỉ hằng năm Điều 113"
    got = DeferredHybridRetriever(lambda: r).retrieve_issue(question, terms, top_k=1)
    assert [c["chunk_id"] for c in got] == ["A"]
    assert "113" in lexical.retrieve.call_args.args[0]
    assert dense.retrieve.call_count == 1 and dense.retrieve.call_args.args[0] == question
    assert ranker.rerank.call_count == 1 and ranker.rerank.call_args.args[0] == question


@pytest.mark.parametrize("use_graph", [False, True])
def test_source_applicability_is_checked_before_the_final_top_k_cut(use_graph):
    from unittest.mock import Mock

    from rag.hybrid_graph_retriever import HybridGraphRetriever
    from rag.hybrid_retriever import HybridRetriever

    def candidate(cid, title):
        return dict(chunk_id=cid, score=1.0, content=title, metadata={"article_title": title})

    common = candidate("VBHN_58_2025#d4", "Các chế độ bảo hiểm xã hội")
    transition = candidate("ND_158_2025#d34", "Tính thời gian công tác trước ngày 01 tháng 01 năm 1995")
    lexical, dense, reranker = Mock(), Mock(), Mock(max_candidates=8)
    lexical.retrieve.return_value = dense.retrieve.return_value = [common, transition]
    reranker.rerank.side_effect = lambda q, rows, top_k: sorted(
        rows, key=lambda row: row["chunk_id"] != transition["chunk_id"]
    )[:top_k]
    graph = Mock()
    graph.is_available.return_value = False
    cls = HybridGraphRetriever if use_graph else HybridRetriever
    search = cls(bm25_retriever=lexical, dense_retriever=dense, reranker=reranker,
                 use_reranker=True, **({"graph_retriever": graph} if use_graph else {}))
    assert search.retrieve("Giải thích quyền lợi bảo hiểm xã hội", top_k=1)[0]["chunk_id"] == common["chunk_id"]
    assert search.retrieve("Tính thời gian công tác từ năm 1990 để hưởng BHXH", top_k=1)[0]["chunk_id"] == transition["chunk_id"]


@pytest.mark.local_data
@pytest.mark.parametrize(("query", "clauses"), [
    ("Các chế độ bảo hiểm xã hội bắt buộc và tự nguyện gồm những gì?", {"2", "3"}),
    ("BHXH tự nguyện có những chế độ nào?", {"3"}),
    ("Liệt kê các chế độ BHXH bắt buộc", {"2"}),
])
def test_regime_list_retrieves_the_matching_scheme_introductions(query, clauses):
    from rag.benefit_evidence import benefit_request
    from rag.context_builder import ContextBuilder
    request = benefit_request(query)
    cache = ContextBuilder()._corpus_cache
    sources = request.heading_candidates(cache["benefit_headings"][request.benefit], 5)
    assert {r["chunk_id"] for r in sources} == {f"VBHN_58_2025#d4-k{n}" for n in clauses}
    assert benefit_request("Ai phải tham gia BHXH bắt buộc?") is None


@pytest.mark.local_data
@pytest.mark.parametrize(("question", "source", "answer_fragment"), [
    ("Tôi đang thử việc và muốn dừng thử việc. Tôi phải báo trước hay bồi thường vì nghỉ không?",
     "VBHN_18_2026#d27-k2", "không cần báo trước"),
    ("Tôi đang hưởng lương hưu. Nếu ký hợp đồng mới thì tôi được nhận tiền lương cùng lương hưu không?",
     "VBHN_18_2026#d149-k2", "tiền lương"),
    ("Công ty tôi vẫn hoạt động, chỉ thay đổi giám đốc. Hợp đồng của nhân viên có tự chấm dứt không?",
     "VBHN_18_2026#d34-k7", "vẫn có hiệu lực"),
    ("Tôi bị ốm vào tháng đầu tham gia trở lại BHXH bắt buộc. Tiền lương dùng để tính trợ cấp là lương tháng nào?",
     "VBHN_58_2025#d45-k1-b", "chính tháng tham gia trở lại"),
])
def test_concrete_status_and_requested_benefit_keep_their_own_source(service, question, source, answer_fragment):
    reply = service.ask(question, bypass_cache=True)
    assert source in {c["chunk_id"] for c in reply["citations"]}
    assert answer_fragment in reply["answer"] and not reply["needs_clarification"]


@pytest.mark.local_data
def test_loss_and_damage_require_different_clauses_even_if_candidate_text_overlaps(service):
    from rag.statutory_lookup import material_liability_clause
    loss = "Tôi làm mất máy tính công ty giao. Theo luật tôi phải bồi thường thế nào?"
    damage = "Tôi làm hỏng máy tính công ty giao. Mức bồi thường xác định theo quy định nào?"
    combined = "Cả làm mất thiết bị và làm hỏng thiết bị đều phải bồi thường thế nào?"
    assert material_liability_clause(combined) is None
    builder = service.chain.context_builder
    rows = [builder._get_chunk_by_id(f"VBHN_18_2026#d129-k{n}") for n in (1, 2)]
    for query, expected in ((loss, rows[1]), (damage, rows[0])):
        assert service.chain._eligible_candidates(rows, query) == [expected]
    reply = service.ask(loss, bypass_cache=True)
    assert "một phần hoặc toàn bộ" in reply["answer"] and "3 tháng" not in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d129-k2"}


@pytest.mark.local_data
@pytest.mark.parametrize(("months", "expected"), [(35, "nằm trong giới hạn"), (36, "nằm trong giới hạn"), (38, "vượt giới hạn")])
def test_contract_duration_respects_both_sides_of_limit(service, months, expected):
    result = service.ask(f"Cửa hàng muốn ký với tôi hợp đồng có ngày hết hạn sau {months} tháng kể từ ngày có hiệu lực. "
                         "Hợp đồng có thời hạn được ký dài tới mức đó không?", bypass_cache=True)
    assert expected in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d20-k1-b"}


@pytest.mark.local_data
def test_proposed_probation_pay_compares_same_job_and_month(service):
    reply = service.ask("Mức lương của vị trí này là 10 triệu đồng mỗi tháng. Xét sàn lương thử việc, "
                        "có thể thỏa thuận 8,5 triệu một tháng không?", bypass_cache=True)
    assert "Mức đề xuất đạt sàn" in reply["answer"] and "8.500.000" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d26"}


@pytest.mark.local_data
def test_material_liability_time_extension_owns_the_provision_that_sets_the_limit(service):
    reply = service.ask("Thời hiệu xử lý bồi thường thiệt hại tài sản của người lao động tối đa bao lâu?", bypass_cache=True)
    assert "khoản 3 Điều 72" in reply["answer"] and "60 ngày" in reply["answer"]
    assert any(c["chunk_id"] == "ND_145_2020#d72-k3" for c in reply["citations"])


@pytest.mark.local_data
@pytest.mark.parametrize(("question", "ids"), [
    ("Em 16 tuổi, công ty có được thuê em làm việc ở nhà nghỉ không?", {"VBHN_18_2026#d147-k2-d"}),
    ("Em 14 tuổi, công ty có được thuê em làm việc ở nhà nghỉ không?",
     {"VBHN_18_2026#d143-k3", "VBHN_18_2026#d147-k2-d", "TT_09_2020#d3-k5-b"}),
    ("Công ty có được thuê người dưới 18 tuổi làm việc ở công trường xây dựng không?",
     {"VBHN_18_2026#d147-k2-b", "VBHN_18_2026#d143-k3", "TT_09_2020#d3-k5-b", "VBHN_18_2026#d145-k3"}),
])
def test_same_workplace_retains_legal_age_scope(service, question, ids):
    reply = service.ask(question, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == ids
    assert not reply["needs_clarification"]


@pytest.mark.local_data
@pytest.mark.parametrize("question", [
    "Chủ nhà có được tự ý trừ lương người giúp việc gia đình để thu tiền ăn ở không?",
    "Người giúp việc ở cùng chủ thì hai bên thỏa thuận chi phí ăn ở tối đa bao nhiêu?",
])
def test_domestic_worker_board_uses_agreed_costs_not_damage_recovery(service, question):
    reply = service.ask(question, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"ND_145_2020#d89-k2"}
    assert all(term in reply["answer"] for term in ("thỏa thuận", "không được tự đặt", "50%", "tối thiểu vùng"))


@pytest.mark.local_data
def test_householder_role_distinguishes_domestic_hiring_from_rental(service):
    from rag.query_router import is_out_of_scope_query
    query = "Chủ nhà có được quyền giữ giấy tờ tùy thân của người giúp việc gia đình làm tin không?"
    assert is_out_of_scope_query("Chủ nhà có quyền giữ căn cước của người thuê phòng không?")
    assert not is_out_of_scope_query(query)
    assert {c["chunk_id"] for c in service.ask(query, bypass_cache=True)["citations"]} == {"VBHN_18_2026#d165-k3"}


def test_event_mentioned_in_a_permit_request_does_not_imply_a_request_for_leave():
    from rag.query_processor import asks_family_leave
    permit = "Công dân nước ngoài đã kết hôn với người Việt Nam cần xin giấy phép lao động không?"
    wedding = "Tôi kết hôn với người nước ngoài. Tôi được nghỉ hưởng lương mấy ngày?"
    assert not asks_family_leave(permit)
    assert asks_family_leave(wedding)
    assert lookup_topic(permit) is None or lookup_topic(permit).key != "personal_leave"


@pytest.mark.local_data
@pytest.mark.parametrize(("condition", "clause"), [
    ("đã kết hôn với người Việt Nam và sinh sống trên lãnh thổ Việt Nam", 8),
    ("là luật sư nước ngoài đã được cấp Giấy phép hành nghề luật sư tại Việt Nam", 6),
    ("vào Việt Nam với thời hạn dưới 03 tháng để thực hiện chào bán dịch vụ", 4),
])
def test_named_work_permit_exemptions_follow_their_own_clause_and_procedure(service, condition, clause):
    reply = service.ask(f"Người nước ngoài {condition} có phải xin giấy phép lao động không?", bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {f"VBHN_18_2026#d154-k{clause}", "ND_219_2025#d9-k4"}
    assert "3 ngày làm việc" in reply["answer"]


@pytest.mark.local_data
def test_pension_fact_does_not_change_an_insurance_request_to_a_renewal_question(service):
    from rag.retirement_context import pensioner_contribution_question
    query = "Tôi đang nhận lương hưu, ký hợp đồng mới thì có phải đóng BHXH bắt buộc không?"
    assert not pensioner_contribution_question(query.replace("đang nhận", "chưa nhận"))
    assert not pensioner_contribution_question("Tôi đang hưởng lương hưu. Tôi ký nhiều lần hợp đồng được không?")
    reply = service.ask(query, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_58_2025#d2-k7-a", "VBHN_18_2026#d168-k3"}
    assert "không phải đóng" in reply["answer"] and "cả ba loại bảo hiểm" in reply["answer"]


@pytest.mark.local_data
def test_salary_fact_survives_neutral_administrative_preamble(service):
    from rag.query_processor import without_administrative_preamble
    q = ("Hai bên cần xác định quyền, nghĩa vụ của mỗi bên. Mức lương của vị trí chính thức là 12 triệu đồng/tháng; "
         "mức lương thử việc thấp nhất theo luật là bao nhiêu?")
    result = service.ask(q, bypass_cache=True)
    assert "10.200.000" in result["answer"] and {c["article"] for c in result["citations"]} == {"26"}
    dated = "Hai bên đang xử lý hồ sơ lao động của nhân viên từ năm 2023. Mức lương thử việc thế nào?"
    assert without_administrative_preamble(dated) == dated


@pytest.mark.local_data
def test_dossier_author_and_land_title_are_distinct_even_when_their_ascii_form_overlaps(service):
    from rag.query_router import is_out_of_scope_query
    question = "Người lao động có quyền thành lập, gia nhập và hoạt động trong tổ chức đại diện người lao động không?"
    for intro in ("Trong hồ sơ do Hà phụ trách, phát sinh tình huống độc lập: ", "Hồ sơ do nhân sự tiếp nhận. "):
        assert not is_out_of_scope_query(intro + question)
    reply = service.ask("Trong hồ sơ do Hà phụ trách, phát sinh tình huống độc lập: " + question, bypass_cache=True)
    assert not reply["out_of_scope"] and {"170", "175"} == {c["article"] for c in reply["citations"]}
    assert is_out_of_scope_query("Tôi muốn xin cấp sổ đỏ lần đầu ở đâu?")
    assert is_out_of_scope_query("Xin cap so do lan dau can gi?")


@pytest.mark.local_data
@pytest.mark.parametrize(("days", "expected"), [(59, "chưa vượt"), (60, "chưa vượt"), (73, "13 ngày vượt")])
def test_assignment_total_applies_a_working_day_limit_without_inventing_work_stoppage(service, days, expected):
    q = f"Công ty tạm chuyển tôi sang công việc khác tổng cộng {days} ngày làm việc trong năm thì cần đồng ý bằng văn bản không?"
    result = service.ask(q, bypass_cache=True)
    assert expected in result["answer"] and "lương ngừng việc" not in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d29-k1"}


@pytest.mark.local_data
@pytest.mark.parametrize(("term", "point"), [("không xác định thời hạn", "a"), ("xác định thời hạn 18 tháng", "b"),
                                           ("xác định thời hạn 9 tháng", "c")])
def test_ordinary_notice_only_keeps_the_applicable_point(service, term, point):
    query = f"Anh Bình có HĐLĐ {term} muốn nghỉ theo quyền thông thường phải báo trước ít nhất bao lâu?"
    ids = [f"VBHN_18_2026#d35-k1-{p}" for p in "abc"]
    candidates = [service.chain.context_builder._get_chunk_by_id(cid) for cid in ids]
    assert [c["chunk_id"] for c in service.chain._eligible_candidates(candidates, query)] == [ids["abc".index(point)]]
    assert {c["chunk_id"] for c in service.ask(query, bypass_cache=True)["citations"]} == {ids["abc".index(point)]}
def test_elliptical_contribution_issue_keeps_the_insurance_context_in_the_vector_input():
    question = ("Một người ký hợp đồng với hai doanh nghiệp thì tham gia BHXH theo hợp đồng nào? "
                "Nếu hợp đồng đang dùng làm căn cứ đóng bị tạm hoãn thì xử lý ra sao?")
    first, second = IssueDecomposer().decompose(question)
    assert first.reference_context == ""
    assert "BHXH" in second.semantic_query and "hai doanh nghiệp" in second.retrieval_query
    assert "BHXH" not in second.raw_issue_text and second.domain == first.domain == "SOCIAL_INSURANCE"
@pytest.mark.parametrize("query,cid", [
    ("Điều 22, khoản 2 Bộ luật Lao động", "VBHN_18_2026#d22-k2"),
    ("Xem điểm đ khoản 1 Điều 31 Luật BHXH 2024", "VBHN_58_2025#d31-k1-đ"),
    ("Luật BHXH, Điều 31 khoản 1 điểm d", "VBHN_58_2025#d31-k1-d"),
    ("Điều 7 khoản 3 Nghị định 158/2025/NĐ-CP", "ND_158_2025#d7-k3"),
])
def test_explicit_location_survives_legal_and_conversational_word_orders(query, cid):
    reference = parse_requested_provision(query)
    assert reference and reference.chunk_id == cid


@pytest.mark.parametrize("query", [
    "Điều 22 khoản 2", "Điều 2 Luật BHXH 2014", "Điểm a Điều 25 Bộ luật Lao động",
    "Công ty viện dẫn Điều 22 Bộ luật Lao động khi sửa lương, vậy có đúng không?",
])
def test_ambiguous_or_incidental_citation_keeps_semantic_retrieval(query):
    assert parse_requested_provision(query) is None


def test_numerical_breakdown_is_one_case_and_pension_status_preserves_the_users_actual_fact():
    question = ("Tôi làm việc tổng cộng 7 năm, trong đó có 5 năm tham gia bảo hiểm thất nghiệp "
                "và 2 năm không thuộc diện đóng bảo hiểm thất nghiệp. Thời gian tính trợ cấp thế nào?")
    issues = IssueDecomposer().decompose(question)
    assert len(issues) == 1 and all(n in issues[0].semantic_query for n in ("7 năm", "5 năm", "2 năm"))
    facts = IssueDecomposer._extract_persona_facts("Người đang hưởng lương hưu ký hợp đồng mới.")
    assert any("lương hưu" in label for label, _, _ in facts)
    assert all("cao tuổi" not in label for label, _, _ in facts)


@pytest.mark.local_data
def test_named_list_retrieves_the_full_statutory_scope_and_preserves_case_qualifiers():
    from rag.bm25_retriever import BM25Retriever
    from rag.hybrid_retriever import HybridRetriever
    from rag.statutory_lookup import list_from_retrieved_title

    builder = ContextBuilder()
    bm25 = BM25Retriever()
    bm25.retriever = object()
    roots = builder._corpus_cache["by_article"]
    bm25.chunks_data = roots[("VBHN_18_2026", "8")] + roots[("VBHN_18_2026", "124")]
    engine = HybridRetriever(bm25_retriever=bm25, dense_retriever=SimpleNamespace())
    for q, article in [("Các hình thức xử lý kỷ luật lao động gồm những gì?", "124"),
                       ("Liệt kê các hành vi bị nghiêm cấm trong lĩnh vực lao động theo Bộ luật Lao động", "8")]:
        hits = engine.retrieve_issue(q, "nội dung khác", top_k=2)
        assert all(c["metadata"]["article_number"] == article for c in hits)
        answer = list_from_retrieved_title(builder, q, hits)
        assert answer and len(re.findall(r"(?m)^\d+\. ", answer.guide)) == len(roots[("VBHN_18_2026", article)])
        admitted = [dict(hit["metadata"], chunk_id=hit["chunk_id"], retrieval_source=hit["retrieval_source"]) for hit in hits]
        assert list_from_retrieved_title(builder, q, admitted) == answer
    from rag.statutory_reference import requested_list_title
    qualifier = requested_list_title("Liệt kê các hình thức xử lý kỷ luật lao động đối với người đang mang thai")
    assert qualifier and bm25.scope_for_title(*qualifier) is None


@pytest.mark.local_data
def test_exact_article_overview_retains_the_statutory_intro_and_the_question_scope():
    from rag.statutory_lookup import named_article_overview

    builder = ContextBuilder()
    principles = named_article_overview("Nguyên tắc thương lượng tập thể được quy định ra sao?", builder)
    assert principles and principles.guide.startswith("Thương lượng tập thể được tiến hành")
    assert all(term in principles.guide for term in ("tự nguyện", "bình đẳng", "minh bạch"))
    contents = named_article_overview("Nội dung thương lượng tập thể bao gồm những vấn đề chính nào?", builder)
    assert contents and "lựa chọn một hoặc một số" in contents.guide
    assert re.findall(r"(?m)^(\d+)\. ", contents.guide) == list("12345678")
    assert named_article_overview("Nguyên tắc thương lượng tập thể khi công ty sáp nhập được quy định ra sao?", builder) is None
    court = named_article_overview("Cơ quan nào có thẩm quyền tuyên bố thỏa ước lao động tập thể vô hiệu?", builder)
    assert court and court.guide.startswith("Tòa án nhân dân")
    assert named_article_overview("Ai có thẩm quyền tuyên bố thỏa ước lao động tập thể vô hiệu và xử phạt doanh nghiệp?", builder) is None


def test_semantic_query_only_drops_administrative_context_for_a_self_contained_question():
    from rag.query_processor import without_administrative_preamble

    preface = "Cơ quan bảo hiểm tiếp nhận hồ sơ của một người lao động. "
    question = "Hồ sơ hưởng trợ cấp thất nghiệp gồm những giấy tờ nào?"
    assert without_administrative_preamble(preface + question) == question
    dependent = preface + "Hồ sơ đó phải nộp trong mấy ngày?"
    assert without_administrative_preamble(dependent) == dependent
    dated = preface.replace("lao động.", "lao động ngày 10/7/2025.") + question
    assert without_administrative_preamble(dated) == dated


@pytest.mark.local_data
def test_exact_duration_uses_the_deciding_body_and_the_dispute_type():
    from rag.statutory_lookup import stated_statutory_duration

    builder = ContextBuilder()
    for body, dispute, ref, limit in (
            ("hòa giải viên lao động", "cá nhân", "190-k1", "06 tháng"),
            ("Hội đồng trọng tài lao động", "cá nhân", "190-k2", "09 tháng"),
            ("Tòa án", "tập thể về quyền", "194-k3", "01 năm")):
        q = f"Thời hiệu yêu cầu {body} giải quyết tranh chấp lao động {dispute} là bao lâu?"
        topic = stated_statutory_duration(q, builder)
        assert topic and topic.exact_chunk_ids == (f"VBHN_18_2026#d{ref}",)
        assert limit in topic.guide and "kể từ ngày phát hiện" in topic.guide
    q = "Thời hiệu yêu cầu Tòa án giải quyết tranh chấp lao động tập thể về lợi ích là bao lâu?"
    assert stated_statutory_duration(q, builder) is None


def test_lexical_expansion_keeps_the_requested_object_and_does_not_invent_article_numbers():
    from rag.query_expander import QueryExpander

    expand = QueryExpander().expand
    q = "Thỏa ước lao động tập thể vô hiệu toàn bộ trong trường hợp nào?"
    assert "hợp đồng lao động" not in expand(q) and "Điều 65" not in expand(q)
    q = "Người đi làm việc ở nước ngoài muốn hỏi về tiền dịch vụ."
    assert "tại Việt Nam" not in expand(q)
    q = "Trong thời gian đình công, ai được nhận lương?"
    assert "Điều 197" not in expand(q)


@pytest.mark.local_data
def test_classifying_a_dispute_prioritizes_the_definition_over_a_procedural_exception():
    from rag.retrieval_hints import prefer_applicable_scope

    builder = ContextBuilder()
    procedure, definition = [builder._get_chunk_by_id("VBHN_18_2026#" + ref)
                             for ref in ("d188-k1-e", "d179-k1-a")]
    original = [procedure, definition]
    question = "Tranh chấp giữa hai bên thuê lại có được xem là tranh chấp lao động cá nhân không?"
    assert prefer_applicable_scope(question, original) == [definition, procedure]
    assert prefer_applicable_scope("Tranh chấp lao động cá nhân này có bắt buộc hòa giải không?", original) == original


@pytest.mark.local_data
def test_procedural_heading_distinguishes_instrument_and_document_stage():
    from rag.statutory_reference import procedural_heading, unique_title_scope

    index = ContextBuilder()._corpus_cache["article_titles"]
    cases = (
        ("Ai có quyền tuyên thỏa ước lao động tập thể vô hiệu nếu ký sai thẩm quyền?", "VBHN_18_2026#d87"),
        ("Ai có quyền tuyên hợp đồng lao động vô hiệu nếu ký sai thẩm quyền?", "VBHN_18_2026#d50"),
        ("Thời hạn ghi trên giấy phép lao động cấp lại là bao lâu?", "ND_219_2025#d26"),
        ("Thời hạn của giấy xác nhận miễn giấy phép lao động được cấp lại thế nào?", "ND_219_2025#d14"),
        ("Thời hạn giải quyết hồ sơ cấp lại giấy phép lao động?", "ND_219_2025#d25"),
        ("Cần chuẩn bị giấy tờ nào trong hồ sơ gia hạn giấy phép lao động?", "ND_219_2025#d27"),
    )
    for question, scope in cases:
        title = procedural_heading(question)
        assert title and unique_title_scope(index, *title) == scope
    assert procedural_heading("So sánh cấp lại và gia hạn giấy phép lao động") is None


@pytest.mark.local_data
def test_case_lists_match_the_whole_heading_and_include_all_alternatives():
    from rag.statutory_lookup import named_article_overview
    builder = ContextBuilder()
    topic = named_article_overview("Trường hợp nào đình công bị coi là bất hợp pháp?", builder)
    assert topic and topic.provisions == (("VBHN_18_2026", "204", ()),)
    assert all(f"{i}. " in topic.guide for i in range(1, 7))
    assert named_article_overview("Trường hợp nào đình công bị coi là bất hợp pháp khi nhà máy cháy?", builder) is None
    rights = named_article_overview("Quyền của các bên (NLĐ và NSDLĐ) ngay trước và trong quá trình đình công là gì?", builder)
    assert rights and rights.provisions == (("VBHN_18_2026", "203", ()),)
    assert all(x in rights.guide for x in ("Tiếp tục thỏa thuận", "Rút quyết định", "bằng văn bản", "Đóng cửa tạm thời", "là bất hợp pháp"))


@pytest.mark.local_data
def test_short_statutory_definitions_require_the_whole_subject():
    from rag.statutory_lookup import defined_statutory_expression

    builder = ContextBuilder()
    for term, cid in (("đình công", "VBHN_18_2026#d198"), ("tiền lương", "VBHN_18_2026#d90-k1"),
                      ("tai nạn lao động", "L_84_2015#d3-k8")):
        topic = defined_statutory_expression(f"Theo quy định của pháp luật hiện hành, {term} là gì?", builder)
        assert topic and topic.exact_chunk_ids == (cid,)
        assert topic.guide.startswith(term.capitalize() + " là")
    assert defined_statutory_expression("Thời hạn báo trước khi đình công là gì?", builder) is None
    assert defined_statutory_expression("Người lao động là gì?", builder) is None


@pytest.mark.local_data
def test_a_consolidated_pdf_footnote_does_not_hide_the_competent_court():
    from rag.statutory_lookup import named_article_overview
    from rag.statutory_reference import clean_article_title
    topic = named_article_overview("Cơ quan nào có thẩm quyền xét tính hợp pháp của cuộc đình công?", ContextBuilder())
    assert topic and "Tòa án nhân dân khu vực nơi xảy ra đình công" in topic.guide
    assert "cấp tỉnh có thẩm quyền giải quyết kháng cáo" in topic.guide and "công74" not in topic.guide
    assert clean_article_title("Vitamin B12", "VBHN_99_2025") == "Vitamin B12"


def test_notice_gate_needs_the_action_that_ends_employment():
    from rag.legal_issue_parser import LegalIssueParser
    from rag.material_premise_gate import MaterialPremiseGate
    from rag.query_router import QueryRouter

    for subject in ("đình công", "chuyển ca", "điều chuyển sang công việc khác", "họp đối thoại"):
        question = f"Thời hạn báo trước khi {subject} là bao lâu?"
        issue = LegalIssueParser().parse(question)
        assert "TERMINATION" not in issue.legal_events
        assert MaterialPremiseGate().evaluate(issue).category != "RESIGNATION_NOTICE_TERM_MISSING"
        assert not QueryRouter().route(question).needs_clarification


@pytest.mark.local_data
def test_permit_times_keep_validity_filing_and_decision_separate():
    from rag.foreign_worker_multisite import permit_time_limit

    builder = ContextBuilder()
    for q, ref, words in (
            ("Thời hạn ghi trên giấy phép lao động cấp lại thế nào?", "26", ("trừ đi thời gian",)),
            ("Hồ sơ gia hạn giấy phép lao động phải nộp trong khoảng thời gian nào?", "28-k1", ("10 ngày", "45 ngày")),
            ("Thời hạn giải quyết cấp lại giấy phép lao động là bao nhiêu ngày làm việc?", "25-k3", ("03 ngày làm việc", "nhận đủ hồ sơ")),
            ("Thời hạn giải quyết hồ sơ xác nhận miễn giấy phép lao động là bao nhiêu ngày làm việc?", "9-k3", ("05 ngày làm việc",))):
        answer = permit_time_limit(q, builder)
        assert answer and answer.exact_chunk_ids == ("ND_219_2025#d" + ref,)
        assert all(term in answer.guide for term in words)
    assert permit_time_limit("Tôi nộp hồ sơ xin gia hạn giấy phép lao động quá hạn thì có bị xử phạt không?", builder) is None


@pytest.mark.local_data
@pytest.mark.parametrize("reverse", [False, True])
def test_each_issue_keeps_its_actor_and_its_own_citations_in_both_orders(service, reverse):
    first = "Tôi đang nhận lương hưu, có được ký nhiều lần hợp đồng xác định thời hạn không?"
    second = "Doanh nghiệp trả khoản tiền tương đương BHXH vào lương như thế nào?"
    reply = service.ask((second + " " + first) if reverse else (first + " " + second), bypass_cache=True)
    findings = [{c["chunk_id"] for c in f["citations"]} for f in reply["findings"]]
    if reverse:
        findings.reverse()
    assert len(findings) == 2 and "VBHN_18_2026#d149-k1" in findings[0]
    assert "VBHN_18_2026#d168-k3" in findings[1] and "VBHN_18_2026#d168-k3" not in findings[0]


@pytest.mark.local_data
def test_both_ranking_stages_keep_the_question_and_only_see_applicable_versions():
    from unittest.mock import Mock

    from rag.bm25_retriever import BM25Retriever
    from rag.context_builder import ContextBuilder
    from rag.hybrid_retriever import HybridRetriever

    corpus = ContextBuilder()
    old, new = "L_45_2019#d139-k1", "VBHN_18_2026#d139-k1"
    def row(cid):
        record = corpus._get_chunk_by_id(cid)
        return BM25Retriever._format_chunk(record, 0.9) if record else None

    lexical, dense, ranker = Mock(), Mock(), Mock(max_candidates=20)
    lexical.get_chunk.side_effect = row
    lexical.retrieve.return_value = dense.retrieve.return_value = [row(new), row(old)]
    ranker.rerank.side_effect = lambda question, rows, top_k: rows[:top_k]
    search = HybridRetriever(bm25_retriever=lexical, dense_retriever=dense, reranker=ranker, use_reranker=True)
    subject = "Mình sinh em bé, được nghỉ bao lâu?"
    for day, cid in [("30/06/2026", old), ("01/07/2026", new)]:
        hits = search.retrieve_issue(subject, "Điều 139 Bộ luật Lao động", top_k=1,
                                     case_query="Ngày " + day + " tôi sinh con.")
        assert [hit["chunk_id"] for hit in hits] == [cid]
        assert [hit["chunk_id"] for hit in ranker.rerank.call_args.args[1]] == [cid]
        assert hits[0]["content"] == row(cid)["content"]
        assert dense.retrieve.call_args.args[0] == ranker.rerank.call_args.args[0] == subject
    search.retrieve(subject, top_k=1)
    assert dense.retrieve.call_args.args[0] == ranker.rerank.call_args.args[0] == subject


@pytest.mark.local_data
@pytest.mark.parametrize(("question", "winner", "other"), [
    ("Người tham gia BHXH bắt buộc cần bao nhiêu năm đóng để hưởng lương hưu?",
     "VBHN_58_2025#d64-k1-a", "ND_158_2025#d13-k1"),
    ("Điều kiện hưởng lương hưu theo BHXH tự nguyện là gì?",
     "VBHN_58_2025#d98", "VBHN_58_2025#d64-k1-a"),
    ("Mức hưởng lương hưu hằng tháng được tính như thế nào?",
     "VBHN_58_2025#d66-k1", "VBHN_58_2025#d64-k1-a"),
    ("Điều kiện hưởng chế độ thai sản khi tham gia BHXH bắt buộc là gì?",
     "VBHN_58_2025#d50-k2", "VBHN_58_2025#d94-k1"),
    ("Thời gian hưởng chế độ ốm đau của bản thân người lao động là bao lâu?",
     "VBHN_58_2025#d43-k1", "VBHN_58_2025#d44-k1"),
])
def test_same_benefit_requires_matching_purpose_and_scope(question, winner, other):
    from rag.benefit_evidence import benefit_request
    request = benefit_request(question)
    corpus = ContextBuilder()
    right, wrong = [corpus._get_chunk_by_id(cid) for cid in (winner, other)]
    assert request and request.order([wrong, right]) == [right, wrong]
    assert benefit_request("Điều kiện hưởng và mức hưởng lương hưu là gì?") is None


@pytest.mark.local_data
def test_heading_search_recovers_the_primary_source_even_if_both_indexes_missed_it():
    from unittest.mock import Mock

    from rag.bm25_retriever import BM25Retriever
    from rag.hybrid_retriever import HybridRetriever

    builder = ContextBuilder()
    lexical = BM25Retriever()
    lexical.retriever = object()
    ids = ["VBHN_58_2025#d98", "VBHN_58_2025#d64-k1", "VBHN_58_2025#d23-k1", "ND_159_2025#d11-k2"]
    lexical.chunks_data = [builder._get_chunk_by_id(cid) for cid in ids]
    wrong = lexical._format_chunk(lexical.chunks_data[-1], 0.98)
    lexical.retrieve = Mock(return_value=[wrong])
    dense = Mock()
    dense.retrieve.return_value = [wrong]
    engine = HybridRetriever(bm25_retriever=lexical, dense_retriever=dense)
    for scheme, expected in (("bắt buộc", ids[1]), ("tự nguyện", ids[0])):
        question = f"Muốn có lương hưu thì phải có bao nhiêu năm đóng BHXH {scheme}?"
        hits = engine.retrieve_issue(question, "nghị định bảo hiểm xã hội", top_k=2)
        assert hits[0]["chunk_id"] == expected
        assert dense.retrieve.call_args.args == (question,)
        assert hits[1]["chunk_id"] == wrong["chunk_id"]
        earlier = engine.retrieve_issue(question, "nghị định bảo hiểm xã hội", case_query="Ngày 30/06/2025", top_k=2)
        assert not any(hit["chunk_id"] == expected for hit in earlier)


@pytest.mark.local_data
def test_pension_questions_keep_rate_adjustment_and_personal_amount_separate():
    from rag.benefit_evidence import worker_sexes
    from rag.legal_calculator import BenefitCalculator
    from rag.statutory_lookup import rule_from_benefit_heading

    question = "Người lao động tại Việt Nam đang nhận lương hưu thì lương hưu có điều chỉnh theo thời gian không?"
    assert not worker_sexes(question)
    assert worker_sexes("Tôi là lao động nữ ở Việt Nam") == {"nữ"}
    assert BenefitCalculator.extract_and_calculate(question, {"gender": "male"}) is None
    amount = BenefitCalculator.extract_and_calculate("Nam có 20 năm đóng BHXH, lương hưu bao nhiêu tiền mỗi tháng?")
    assert amount and amount.missing_fields == ["avg_salary"]
    builder = ContextBuilder()
    best = builder._get_chunk_by_id("VBHN_58_2025#d67-k1")
    for hit in (dict(best, benefit_heading_rank=1), dict(metadata=best, content=best["content"], benefit_heading_rank=1)):
        topic = rule_from_benefit_heading(builder, question, [hit])
        assert topic and "chỉ số giá tiêu dùng" in topic.guide and "Chính phủ" in topic.guide


@pytest.mark.local_data
def test_retirement_contribution_rules_apply_to_new_values_and_respect_bounds():
    from rag.calculation_inputs import contribution_years
    from rag.retirement_context import earlier_retirement_topic, retirement_lump_sum
    from rag.social_insurance_boundaries import social_insurance_boundaries

    builder = ContextBuilder()
    assert contribution_years("Chị có 32 năm đóng BHXH tự nguyện") == 32
    assert contribution_years("chưa đủ 32 năm đóng BHXH") is None
    for sex, years, expected in [("nữ", 31, "1 năm"), ("nam", 40, "5 năm"), ("nam", 35, "chưa vượt")]:
        q = f"Lao động {sex} có {years} năm đóng BHXH tự nguyện, có trợ cấp một lần ngoài lương hưu không?"
        topic = retirement_lump_sum(q, builder)
        assert topic and expected in topic.guide and topic.provisions[0][1] == 100
    rate = social_insurance_boundaries("Lao động nữ có 19 năm đóng BHXH bắt buộc thì tỷ lệ hưởng lương hưu là bao nhiêu phần trăm?", builder)
    assert rate and rate.topic and "53%" in rate.topic.guide
    for level, expected in [(80, "d65-k1-a"), ("80,81", "d65-k1-a"), ("81.01", "d65-k1-b"), (81, "d65-k1-b")]:
        topic = earlier_retirement_topic(f"Nếu suy giảm khả năng lao động {level}% thì có thể nghỉ hưu sớm tối đa mấy tuổi?", builder)
        assert topic and topic.exact_chunk_ids[0].endswith(expected)
    for level in ("dưới 81%", "tối đa 90%", "60–85%", "60,99%"):
        assert earlier_retirement_topic(f"Tôi suy giảm khả năng lao động {level} thì có thể nghỉ hưu sớm tối đa bao lâu?", builder) is None


def test_expanded_insurance_terms_do_not_attach_unverified_article_numbers_to_a_question():
    from rag.query_expander import QueryExpander

    for q in ("Rút BHXH một lần được bao nhiêu?", "Trợ cấp mai táng tính sao?", "Nghỉ ốm 10 ngày?",
              "Nghỉ việc trái luật bảo hiểm thất nghiệp", "Đóng BHXH 7 tháng rồi nghỉ sinh"):
        expanded = QueryExpander().expand(q)
        assert expanded.startswith(q) and expanded != q
        assert not re.search(r"điều \d+", expanded[len(q):], re.I)
    supplied = "Theo Điều 60 Luật BHXH 2014, rút BHXH một lần được bao nhiêu?"
    assert QueryExpander().expand(supplied).startswith(supplied)


@pytest.mark.local_data
@pytest.mark.parametrize("start, point, period", [(1994, "a", "05 năm cuối"), (2000, "b", "06 năm cuối"),
                                                 (2001, "c", "08 năm cuối"), (2019, "đ", "15 năm cuối"),
                                                 (2020, "e", "20 năm cuối"), (2025, "g", "toàn bộ thời gian")])
def test_contribution_start_selects_the_real_salary_period_without_changing_the_law_date(start, point, period):
    from rag.benefit_evidence import benefit_request, pension_amount_requested
    from rag.legal_time import query_event_time
    from rag.retirement_context import pension_earnings_period
    query = (f"Tôi chỉ hưởng chế độ tiền lương do Nhà nước quy định và bắt đầu đóng BHXH từ năm {start}. "
             "Mức bình quân tiền lương để tính lương hưu lấy bao nhiêu năm cuối?")
    assert not query_event_time(query).explicit and not pension_amount_requested(query, {"gender": "female"})
    assert query_event_time(query + " Tôi nghỉ hưu ngày 20/11/2026.").start.isoformat() == "2026-11-20"
    request = benefit_request(query)
    assert request and request.purpose == "earnings_base"
    topic = pension_earnings_period(query, ContextBuilder(), "72")
    assert topic and topic.exact_chunk_ids == (f"VBHN_58_2025#d72-k1-{point}",) and period in topic.guide
    if start == 2020:
        assert pension_earnings_period(query.replace("2020.", "2020 trở đi."), ContextBuilder(), "72") is None


@pytest.mark.local_data
def test_cashout_conditions_need_the_operative_clause_not_simply_a_list_of_workers():
    from rag.benefit_evidence import benefit_request
    from rag.statutory_lookup import rule_from_benefit_heading
    builder = ContextBuilder()
    query = "Tham gia BHXH bắt buộc rồi nghỉ việc thì trường hợp nào cũng được nhận BHXH một lần phải không?"
    request = benefit_request(query)
    first, wrong = [dict(builder._get_chunk_by_id(cid), benefit_heading_rank=1) for cid in ("VBHN_58_2025#d70-k1", "VBHN_58_2025#d2-k1")]
    assert request and request.compatibility(first) == 1 and request.compatibility(wrong) == 0
    assert rule_from_benefit_heading(builder, query, [wrong]) is None
    answer = rule_from_benefit_heading(builder, query, [wrong, first])
    assert answer and "6." in answer.guide and answer.exact_chunk_ids == (first["chunk_id"],)


@pytest.mark.local_data
@pytest.mark.parametrize("years,fragment", [(11, "thấp hơn"), (15, "không thuộc"), (18, "không thuộc")])
def test_already_reaching_retirement_age_is_a_premise_of_cashout(years, fragment):
    from rag.statutory_lookup import rule_from_benefit_heading
    query = (f"Người lao động đã đủ tuổi nghỉ hưu nhưng mới có {years} năm đóng BHXH bắt buộc "
             "thì có thể đề nghị hưởng BHXH một lần không?")
    issues = IssueDecomposer().decompose(query)
    assert len(issues) == 1 and issues[0].domain == "SOCIAL_INSURANCE"
    assert "đủ tuổi nghỉ hưu" in issues[0].semantic_query and str(years) in issues[0].semantic_query
    builder = ContextBuilder()
    intro = dict(builder._get_chunk_by_id("VBHN_58_2025#d70-k1"), benefit_heading_rank=1)
    result = rule_from_benefit_heading(builder, query, [intro])
    assert result and fragment in result.guide and result.exact_chunk_ids == ("VBHN_58_2025#d70-k1-a",)


@pytest.mark.local_data
def test_a_cited_entitlement_must_keep_the_conditions_omitted_by_the_generator():
    from rag.answer_quality import complete_joint_entitlement
    builder = ContextBuilder()
    block = builder._create_compact_evidence_block(builder._get_chunk_by_id("VBHN_58_2025#d23-k1"), 1)
    query = "Tôi không muốn nhận BHXH một lần, có thể chọn trợ cấp hằng tháng không?"
    draft = "Nếu không nhận một lần thì bạn có thể lựa chọn hưởng trợ cấp hằng tháng."
    result = complete_joint_entitlement(query, draft, block)
    assert result and all(term in result for term in ("công dân Việt Nam", "chưa đủ điều kiện hưởng trợ cấp hưu trí xã hội",
                                                       "không bảo lưu", "có đề nghị", "[E1]"))
    assert complete_joint_entitlement("Mức lương tối thiểu vùng là bao nhiêu?", draft, block) is None


def test_lexical_hints_are_never_user_facts_even_with_compound_questions():
    q = "Tôi bị gãy chân khi làm việc. Tôi được nhận những khoản nào từ công ty và từ BHXH?"
    employer, insurer = IssueDecomposer().decompose(q)
    for issue in (employer, insurer):
        assert "gãy chân" in issue.semantic_query and "Điều " not in issue.semantic_query
        assert all(term not in issue.semantic_query + issue.retrieval_query for term in ("tử vong", "30 tháng tiền lương"))
    assert employer.domain == "OCCUPATIONAL_SAFETY" and insurer.domain == "OCCUPATIONAL_ACCIDENT_DISEASE"
    retirement = IssueDecomposer().decompose("Ngoài điều kiện về tuổi nghỉ hưu còn phải có bao nhiêu năm đóng BHXH bắt buộc để hưởng lương hưu?")
    assert len(retirement) == 1 and "Điều " not in retirement[0].semantic_query


@pytest.mark.local_data
def test_eligibility_period_does_not_swallow_rates_special_cases_and_old_versions(service):
    from rag.statutory_lookup import pension_contribution_period
    q = "Phải có bao nhiêu năm đóng BHXH bắt buộc để được hưởng lương hưu theo tuổi thông thường?"
    result = service.ask(q, bypass_cache=True)
    assert "15 năm" in result["answer"] and {c["chunk_id"] for c in result["citations"]} == {"VBHN_58_2025#d64-k1-a"}
    corpus = ContextBuilder()
    for suffix in ("nếu bị suy giảm khả năng lao động", "và tỷ lệ hưởng là bao nhiêu phần trăm", "vào tháng 5/2024"):
        assert pension_contribution_period(q.rstrip("?") + " " + suffix + "?", corpus) is None


def test_preparing_lexical_hints_twice_does_not_change_the_legal_question():
    from rag.query_expander import QueryExpander
    expand = QueryExpander().expand
    for phrase in ("Sếp giữ bằng đại học của tôi", "Sếp bắt tăng ca", "Nghỉ việc sau đào tạo"):
        prepared = expand(phrase)
        assert expand(prepared) == prepared
        assert expand(prepared, source_query=phrase) == prepared
    resignation = "Tôi tự ý nghỉ việc không báo trước thì có trái luật không?"
    assert "thất nghiệp" not in expand(resignation)


@pytest.mark.local_data
def test_one_conditional_request_keeps_all_its_facts_but_distinct_requests_still_split():
    q = "Tôi đã đóng BHXH và đang làm thủ tục ra nước ngoài để định cư thì có được hưởng BHXH một lần không?"
    issues = IssueDecomposer().decompose(q)
    assert len(issues) == 1 and all(term in issues[0].semantic_query for term in ("đã đóng BHXH", "định cư"))
    different = "Tôi có được nghỉ phép năm và có được nhận trợ cấp thất nghiệp sau khi nghỉ việc không?"
    assert len(IssueDecomposer().decompose(different)) == 2
    from rag.statutory_lookup import rule_from_benefit_heading
    builder = ContextBuilder()
    rows = [dict(builder._get_chunk_by_id(f"VBHN_58_2025#d{art}-k1"), benefit_heading_rank=i)
            for i, art in enumerate((70, 102), 1)]
    answer = rule_from_benefit_heading(builder, q, rows)
    assert answer and "chấm dứt tham gia và có đề nghị" in answer.guide
    assert set(answer.exact_chunk_ids) == {"VBHN_58_2025#d70-k1-b", "VBHN_58_2025#d102-k1-b"}
    assert rule_from_benefit_heading(builder, q.replace("để định cư", "để du lịch"), rows) is None


def test_normative_questions_preserve_the_governing_rule_and_related_sanction():
    from rag.retrieval_hints import asks_for_substantive_rule, prefer_governing_rule
    rule = {"chunk_id": "employer_duty", "metadata": {"source_role": "FRAMEWORK_LAW"}}
    penalty = {"chunk_id": "fine", "metadata": {"source_role": "SANCTION_SOURCE"}}
    assert asks_for_substantive_rule("Công ty có được yêu cầu tôi làm thêm khi tôi không đồng ý không?")
    assert not asks_for_substantive_rule("Công ty ép tăng ca thì bị phạt hành chính bao nhiêu?")
    assert prefer_governing_rule([penalty, rule]) == [rule, penalty]
    assert prefer_governing_rule([rule, penalty]) == [rule, penalty]
    assert prefer_governing_rule([penalty]) == [penalty]
    from rag.statutory_reference import requested_list_title
    assert requested_list_title("Bộ luật Lao động quy định có những hình thức xử lý kỷ luật lao động nào?") == (
        "hinh thuc xu ly ky luat lao dong", "VBHN_18_2026")


@pytest.mark.local_data
def test_compact_point_cannot_lose_one_of_its_cumulative_time_limits():
    from rag.answer_quality import complete_listed_condition
    builder = ContextBuilder()
    point = builder._create_compact_evidence_block(builder._get_chunk_by_id("VBHN_58_2025#d70-k1-đ"), 1)
    q = "Có thể hưởng BHXH một lần theo quy định chuyển tiếp trong trường hợp nào?"
    result = complete_listed_condition(q, "Người lao động dừng đóng đủ 12 tháng thì có thể hưởng.", [point], [point])
    assert result and result[1] == [point]
    assert all(term in result[0] for term in ("đề nghị", "12 tháng", "chưa đủ 20 năm"))
    swapped = complete_listed_condition(q, "Chỉ cần một trong hai điều kiện, dừng đóng 12 tháng hoặc đóng chưa đủ 20 năm.", [point], [point])
    assert swapped and "đáp ứng đủ" in swapped[0] and "một trong hai" not in swapped[0]
    assert complete_listed_condition("Lương thử việc là bao nhiêu?", result[0], [point], [point]) is None


@pytest.mark.local_data
def test_pension_start_uses_previously_stated_birth_year_and_fresh_legal_sources(service):
    question = ("Lao động nam sinh năm 1965, làm việc trong điều kiện bình thường. "
                "Tôi bắt đầu nhận lương hưu từ tháng nào?")
    first = service.ask(question, bypass_cache=True)
    assert first["needs_clarification"] and "tháng sinh" in first["clarification_question"].lower()
    assert "giới tính" not in first["clarification_question"] and "mức lương" not in first["clarification_question"]
    completed = service.ask("Tháng 7.", bypass_cache=True)
    assert not completed["needs_clarification"] and "4/2027" in completed["answer"] and "5/2027" in completed["answer"]
    assert "VBHN_58_2025#d69-k1" in {c["chunk_id"] for c in completed["citations"]}
    from rag.personal_entitlements import personal_entitlement
    recorded = personal_entitlement(question + " Hồ sơ nhân sự chỉ ghi năm sinh.", ContextBuilder())
    assert recorded and "01/01/1965" in recorded.guide and not recorded.clarification


@pytest.mark.local_data
def test_contribution_cutoff_does_not_turn_a_current_claim_into_a_historical_lookup():
    from rag.corpus_effective_status import query_allows_repealed_sources, ranking_event
    from rag.statutory_lookup import rule_from_benefit_heading
    q = ("Tôi đã có thời gian đóng BHXH trước ngày 01/07/2025. Trường hợp nào tôi có thể hưởng BHXH "
         "một lần theo quy định chuyển tiếp?")
    assert not query_allows_repealed_sources(q) and not ranking_event(q).explicit
    assert ranking_event(q + " Tôi nộp hồ sơ ngày 10/11/2026.").start.isoformat() == "2026-11-10"
    assert ranking_event("Ngày 15/05/2024 tôi nộp hồ sơ xin hưởng BHXH một lần.").explicit
    builder = ContextBuilder()
    matches = [dict(builder._get_chunk_by_id(f"VBHN_58_2025#d{art}-k1"), benefit_heading_rank=i)
               for i, art in enumerate((70, 102), 1)]
    answer = rule_from_benefit_heading(builder, q, matches)
    assert answer and all(term in answer.guide for term in ("đồng thời", "12 tháng", "chưa đủ 20 năm", "01/07/2025"))
    assert set(answer.exact_chunk_ids) == {"VBHN_58_2025#d70-k1-đ", "VBHN_58_2025#d102-k1-đ", "VBHN_58_2025#d140-k1"}


@pytest.mark.local_data
@pytest.mark.parametrize("quotes", [True, False])
def test_defined_contribution_interval_preserves_the_time_anchor_and_its_exclusion(service, quotes):
    term = "12 tháng không thuộc đối tượng tham gia BHXH bắt buộc"
    q = f"Thời gian {('“' + term + '”') if quotes else term} để xét hưởng BHXH một lần được tính từ khi nghỉ hay tính đến tháng nộp hồ sơ?"
    reply = service.ask(q, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"ND_158_2025#d14-k1-b"}
    assert all(word in reply["answer"] for word in ("liên tục", "tháng liền kề trước tháng", "không bao gồm", "đang không tham gia"))
    from rag.statutory_lookup import defined_statutory_expression
    assert defined_statutory_expression("Cụm từ “nghỉ việc để đi du lịch” được hiểu là gì?", ContextBuilder()) is None


@pytest.mark.local_data
def test_submitting_an_eligibility_question_cannot_trigger_a_monetary_calculation(service):
    from rag.benefit_evidence import pension_amount_requested
    from rag.legal_calculator import BenefitCalculator
    facts = {"gender": "male", "contribution_years": 20, "avg_salary": 11_000_000}
    q = "Quân nhân chuyên nghiệp khi phục viên, không đủ điều kiện hưởng lương hưu thì có được nhận BHXH một lần không?"
    assert BenefitCalculator.extract_and_calculate(q, facts) is None
    assert not pension_amount_requested("Tôi nghỉ hưu rồi. Nếu qua đời, gia đình có quyền gì?", facts)
    amount = BenefitCalculator.extract_and_calculate("Tính mức lương hưu của tôi.", facts)
    assert amount and not amount.needs_clarification
    result = service.ask(q, bypass_cache=True)
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_58_2025#d70-k1-e"}
    assert "không tham gia bảo hiểm xã hội tự nguyện" in result["answer"] and not result["needs_clarification"]


@pytest.mark.local_data
def test_asking_whether_a_choice_is_mandatory_does_not_select_the_compulsory_scheme(service):
    from rag.benefit_evidence import insurance_schemes
    assert not insurance_schemes("co bat buoc phai nhan hay neu tu nguyen nghi viec thi sao")
    assert insurance_schemes("bao hiem xa hoi tu nguyen va bat buoc") == {"tu nguyen", "bat buoc"}
    q = "Khi vừa đủ điều kiện hưởng lương hưu vừa đủ điều kiện hưởng BHXH một lần thì có bắt buộc phải nhận lương hưu hay được lựa chọn?"
    result = service.ask(q, bypass_cache=True)
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_58_2025#d70-k6", "VBHN_58_2025#d102-k5"}
    assert all(term in result["answer"] for term in ("b, c và d khoản 1", "b, c và đ khoản 2", "BHXH tự nguyện"))


def test_restricted_titles_follow_the_stated_actor_and_service_period():
    from rag.retrieval_hints import prefer_applicable_scope
    special, domestic, historic, general = [
        {"metadata": {"article_title": title}} for title in (
            "Thời hạn báo trước đối với một số ngành, nghề, công việc đặc thù",
            "Hợp đồng lao động đối với lao động là người giúp việc gia đình",
            "Tính thời gian công tác trước ngày 01 tháng 01 năm 1995 để hưởng bảo hiểm xã hội",
            "Quyền đơn phương chấm dứt hợp đồng lao động của người lao động")]
    ranked = [special, domestic, historic, general]
    assert prefer_applicable_scope("Người lao động cần báo trước mấy ngày?", ranked) == [general, special, domestic, historic]
    assert prefer_applicable_scope("Tôi là phi công. Tôi cần báo trước mấy ngày?", ranked)[:2] == [special, general]
    assert prefer_applicable_scope("Tôi giúp việc cho gia đình. Báo trước bao lâu?", ranked)[:2] == [domestic, general]
    assert prefer_applicable_scope("Tôi công tác từ năm 1992, tính BHXH thế nào?", ranked)[:2] == [historic, general]
    for unrelated in ("Mẹ tôi sinh ngày 1/4/1992.", "Năm sinh của tôi là 1992.", "Theo Nghị định 12/1993/NĐ-CP,"):
        assert prefer_applicable_scope(unrelated + " BHXH có những chế độ gì?", [historic, general]) == [general, historic]
    assert prefer_applicable_scope("Tôi sinh năm 1973, đi làm từ năm 1992.", [historic, general]) == [historic, general]


@pytest.mark.local_data
@pytest.mark.parametrize("scheme,months,expected,minimum", [
    ("bắt buộc", 7, 85, 12), ("bắt buộc", 12, 85, 12), ("tự nguyện", 45, 109, 60)])
def test_contribution_threshold_and_occupational_cause_stay_with_their_scheme(service, scheme, months, expected, minimum):
    question = (f"Người tham gia BHXH {scheme} mới đóng được {months} tháng thì qua đời. "
                "Người lo mai táng có được nhận trợ cấp mai táng không? Nếu chết do tai nạn lao động thì điều kiện có thay đổi không?")
    reply = service.ask(question, bypass_cache=True)
    assert {c["article"] for c in reply["citations"]} == {str(expected)}
    assert f"{minimum} tháng" in reply["answer"] and f"{months} tháng" in reply["answer"]
    assert ("ngay cả khi" in reply["answer"]) == (scheme == "bắt buộc")
    assert ("chưa đủ **" in reply["answer"]) == (months < minimum)


@pytest.mark.local_data
def test_distinct_rights_keep_their_own_subject_but_a_changed_condition_keeps_the_original_object(service):
    from rag.benefit_evidence import benefit_request
    from rag.statutory_lookup import _has_separate_requests
    earlier = "Người tham gia BHXH bắt buộc qua đời sau 17 năm đóng BHXH và chưa nghỉ hưu."
    asked = earlier + " Thân nhân có được hưởng tiền tuất hằng tháng không?"
    assert benefit_request(asked).benefit == "monthly_survivor"
    reply = service.ask(asked, bypass_cache=True)
    assert {c["article"] for c in reply["citations"]} == {"86"}
    assert all(t in reply["answer"] for t in ("17 năm", "15 năm", "thân nhân"))
    extra = " Người sử dụng lao động phải bồi thường bao nhiêu tiền?"
    assert _has_separate_requests(asked + extra)
    assert benefit_request("Tôi có được hưởng lương hưu và trợ cấp mai táng không?") is None


@pytest.mark.local_data
def test_retrieved_headings_use_canonical_ids_outside_metadata():
    from rag.benefit_evidence import benefit_request
    from rag.statutory_lookup import rule_from_benefit_heading
    builder = ContextBuilder()
    question = "Người tham gia BHXH tự nguyện đóng được 59 tháng rồi mất. Người lo mai táng có được nhận trợ cấp mai táng không?"
    request = benefit_request(question)
    rows = request.heading_candidates(builder._corpus_cache["benefit_headings"][request.benefit], 5)
    hits = [{"chunk_id": row["chunk_id"], "content": row["content"], "benefit_heading_rank": index,
             "metadata": {k: v for k, v in row.items() if k not in {"content", "chunk_id"}}}
            for index, row in enumerate(rows, 1)]
    topic = rule_from_benefit_heading(builder, question, hits)
    assert topic and "59 tháng" in topic.guide and "60 tháng" in topic.guide
    assert {cid.split("-")[0] for cid in topic.exact_chunk_ids} == {"VBHN_58_2025#d109"}


@pytest.mark.local_data
def test_recipient_list_includes_all_groups_and_only_its_own_exclusions(service):
    q = "Thân nhân nào được hưởng trợ cấp tuất hằng tháng khi người tham gia BHXH bắt buộc qua đời?"
    reply = service.ask(q, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_58_2025#d86-k2", "VBHN_58_2025#d86-k3"}
    for detail in ("18 tuổi", "81%", "Vợ, chồng", "Cha đẻ", "nghĩa vụ nuôi dưỡng"):
        assert detail in reply["answer"]


@pytest.mark.local_data
def test_exclusion_checks_whose_pension_and_when_status_changed(service):
    from rag.answer_quality import scoped_exclusion
    rule = ContextBuilder()._get_chunk_by_id("VBHN_58_2025#d86-k3")["content"]
    assert scoped_exclusion("Người mất đang hưởng lương hưu. Thân nhân có được nhận trợ cấp tuất hằng tháng không?",
                            rule, "86", "3") is None
    question = "Thân nhân đang hưởng lương hưu có tiếp tục được nhận trợ cấp tuất hằng tháng không?"
    reply = service.ask(question, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_58_2025#d86-k3", "TT_12_2025#d18-k2-c"}
    assert all(x in reply["answer"] for x in ("các điểm b, c, d và đ", "tại tháng người lao động chết",
                                              "không xét lại", "bằng hoặc cao hơn mức tham chiếu"))


@pytest.mark.local_data
def test_general_pension_adjustment_serves_the_complete_rule_without_model_inference(service):
    result = service.ask("Lương hưu đang hưởng có được điều chỉnh theo thời gian không?", bypass_cache=True)
    assert {c["article"] for c in result["citations"]} == {"67"}
    assert "chỉ số giá tiêu dùng" in result["answer"] and "Chính phủ" in result["answer"]


@pytest.mark.local_data
def test_start_month_of_eligible_benefit_uses_its_own_clause_and_exception(service):
    q = ("Thân nhân đã đủ điều kiện nhận trợ cấp tuất hằng tháng. Họ được hưởng từ tháng người lao động chết "
         "hay từ tháng sau đó?")
    reply = service.ask(q, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_58_2025#d87-k3"}
    assert "liền kề" in reply["answer"] and "sinh" in reply["answer"]


@pytest.mark.local_data
def test_unavailable_alternative_is_not_a_second_request_and_each_ground_keeps_its_subject(service):
    q = ("Người đang tham gia BHXH bắt buộc qua đời nhưng gia đình không đủ điều kiện hưởng tuất hằng tháng. "
         "Thân nhân có được xem xét trợ cấp tuất một lần không?")
    extension = " Những trường hợp nào còn được hưởng tuất một lần?"
    issues = IssueDecomposer().decompose(q + extension)
    assert len(issues) == 1
    assert issues[0].semantic_query == q + extension
    assert "đối tượng điều kiện hưởng mức trợ cấp tuất hằng tháng" not in issues[0].retrieval_query
    assert "EMPLOYER_INSURANCE_OBLIGATION" not in issues[0].required_evidence_roles
    assert len(IssueDecomposer().decompose(q + " Những trường hợp nào được hưởng trợ cấp mai táng?")) > 1
    reply = service.ask(q + extension, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_58_2025#d88-k1", "VBHN_58_2025#d88-k2", "VBHN_58_2025#d86-k1-a"}
    assert all(detail in reply["answer"] for detail in
               ("15 năm", "Người đã mất thuộc", "Thân nhân thuộc diện", "4.", "thừa kế"))


@pytest.mark.local_data
@pytest.mark.parametrize("facts,expected,details,other", [
    ("đang đóng BHXH bắt buộc hoặc đang bảo lưu thời gian đóng",
     "VBHN_58_2025#d89-k1", ("1,5 tháng", "2 tháng", "3 tháng", "tháng lẻ"), "48 tháng"),
    ("đang hưởng lương hưu", "VBHN_58_2025#d89-k2", ("48 tháng", "0,5 tháng", "03 tháng"), "năm 2014"),
    ("đang tham gia BHXH tự nguyện", "VBHN_58_2025#d110-k2",
     ("1,5 lần", "60 tháng", "03 lần", "thu nhập"), "3 tháng mức bình quân tiền lương"),
])
def test_survivor_payment_matches_the_deceased_and_keeps_the_correct_floor(service, facts, expected, details, other):
    q = f"Người {facts} qua đời. Mức trợ cấp tuất một lần cho thân nhân được tính thế nào? Có mức tối thiểu không?"
    reply = service.ask(q, bypass_cache=True)
    assert expected in {c["chunk_id"] for c in reply["citations"]}
    assert all(value in reply["answer"] for value in details) and other not in reply["answer"]


@pytest.mark.local_data
def test_pensioner_comparison_and_example_share_one_entitlement(service):
    q = ("Người đang hưởng lương hưu mất thì trợ cấp tuất một lần cho thân nhân có được tính giống "
         "trường hợp người đang đóng BHXH không? Nếu người đó mất trong hai tháng đầu thì mức trợ cấp được tính thế nào?")
    assert len(IssueDecomposer().decompose(q)) == 1
    reply = service.ask(q, bypass_cache=True)
    assert not reply["needs_clarification"]
    assert {"VBHN_58_2025#d89-k1", "VBHN_58_2025#d89-k2"} <= {c["chunk_id"] for c in reply["citations"]}
    assert all(s in reply["answer"] for s in ("số năm đóng", "48 tháng", "0,5 tháng", "03 tháng"))


@pytest.mark.local_data
@pytest.mark.parametrize("question,point,details", [
    ("Người làm tự do đủ 15 tuổi có thể tham gia BHXH tự nguyện không?", "a", ("15 tuổi", "bắt buộc", "lương hưu", "trợ cấp hằng tháng")),
    ("Công dân Việt Nam 14 tuổi có thể đăng ký BHXH tự nguyện không?", "a", ("chưa đáp ứng", "15 tuổi")),
    ("Người đang tạm hoãn hợp đồng có được tham gia BHXH tự nguyện không?", "b", ("tạm hoãn", "hai bên có thỏa thuận")),
])
def test_membership_keeps_exclusions_and_subject_of_each_point(service, question, point, details):
    reply = service.ask(question, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_58_2025#d2-k4-" + point}
    assert all(value in reply["answer"] for value in details)


@pytest.mark.local_data
def test_voluntary_periods_include_the_two_linked_regulatory_limits(service):
    q = "Khi tham gia BHXH tự nguyện, ngoài đóng hằng tháng tôi có thể chọn những phương thức đóng nào?"
    reply = service.ask(q, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {
        "VBHN_58_2025#d36-k2", "ND_159_2025#d6-k1", "ND_159_2025#d7-k1"}
    for detail in ("3, 6 hoặc 12 tháng", "5 năm (60 tháng)", "đủ tuổi nghỉ hưu", "đủ 15 năm"):
        assert detail in reply["answer"]


@pytest.mark.local_data
def test_change_cannot_apply_mid_period_when_the_cited_rule_requires_prior_completion(service):
    q = "Tôi đóng BHXH tự nguyện 6 tháng một lần. Có thể điều chỉnh ngay giữa kỳ mức thu nhập và phương thức đóng không?"
    reply = service.ask(q, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"ND_159_2025#d4"}
    assert "sau khi hoàn thành kỳ đó" in reply["answer"] and "nộp tờ khai" in reply["answer"]
    assert "có thể điều chỉnh ngay" not in reply["answer"].lower()


@pytest.mark.local_data
@pytest.mark.parametrize("question", [
    "Tôi muốn đóng BHXH tự nguyện trước cho nhiều năm thay vì hằng tháng. Mỗi lần tôi được đóng trước tối đa bao lâu?",
    "Phương thức đóng một lần cho nhiều năm về sau của bảo hiểm xã hội tự nguyện cho phép đóng tối đa bao nhiêu tháng?",
])
def test_advance_limit_uses_only_its_own_rule_once(service, question):
    reply = service.ask(question, bypass_cache=True)
    assert {c["chunk_id"] for c in reply["citations"]} == {"ND_159_2025#d6-k1"}
    assert reply["answer"].count("5 năm") == 1 and "60 tháng" in reply["answer"]
    assert "15 năm" not in reply["answer"] and not reply["needs_clarification"]


@pytest.mark.local_data
def test_cross_referenced_payment_scope_survives_hybrid_fusion_and_reverses_with_the_subject(service):
    from unittest.mock import Mock

    from rag.hybrid_retriever import HybridRetriever

    corpus = service.chain.context_builder
    lexical, dense = Mock(), Mock()
    def candidate(cid):
        row = corpus._get_chunk_by_id(cid)
        return {"chunk_id": cid, "content": row["content"], "score": 1.0,
                "metadata": {k: v for k, v in row.items() if k not in {"content", "chunk_id"}}}
    ids = ["VBHN_58_2025#d89-k" + suffix for suffix in ("1", "1-b", "2", "2-a")]
    source = [candidate(cid) for cid in ids]
    lexical.get_chunk.side_effect = candidate
    lexical.retrieve.return_value = [source[0], source[2]]
    dense.retrieve.return_value = [
        dict(hit, metadata={k: v for k, v in hit["metadata"].items() if k != "source_role"})
        for hit in reversed(source)]
    lexical.benefit_candidates.side_effect = lambda req: [source[0 if "dang dong" in req.question else 2]]
    search = HybridRetriever(bm25_retriever=lexical, dense_retriever=dense)
    for subject, status, clause in (("đang đóng BHXH bắt buộc", "contributor", "1"),
                                   ("đang hưởng lương hưu", "pensioner", "2")):
        q = f"Người {subject} qua đời thì mức trợ cấp tuất một lần cho gia đình được tính như thế nào?"
        hits = search.retrieve(q, top_k=4)
        assert all(h["chunk_id"].split("-k")[1].split("-")[0] == clause for h in hits[:2])
        assert all(h["metadata"].get("benefit_payment_status") == status for h in hits[:2])
    assert all("benefit_payment_status" not in hit["metadata"] for hit in source)


@pytest.mark.local_data
@pytest.mark.parametrize("facts, expected", [
    ("đã đủ tuổi nghỉ hưu nhưng còn thiếu 4 năm", "được đóng một lần cho 4 năm"),
    ("đã đủ tuổi nghỉ hưu và còn thiếu 60 tháng", "được đóng một lần cho 60 tháng"),
    ("đã đủ tuổi nghỉ hưu nhưng còn thiếu 5 năm 1 tháng", "chưa thể đóng một lần cho toàn bộ 5 năm 1 tháng"),
    ("chưa đủ tuổi nghỉ hưu và còn thiếu 4 năm", "chưa thể đóng bù"),
])
def test_catchup_keeps_retirement_age_as_a_fact_and_binds_the_gap(service, facts, expected):
    question = f"Người tham gia BHXH tự nguyện {facts} đóng để đủ 15 năm thì có được đóng một lần cho toàn bộ thời gian còn thiếu không?"
    issues = IssueDecomposer().decompose(question)
    assert len(issues) == 1 and issues[0].semantic_query == question
    assert "EMPLOYER_INSURANCE_OBLIGATION" not in issues[0].required_evidence_roles
    reply = service.ask(question, bypass_cache=True)
    assert expected in reply["answer"].lower() and "15 năm" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"ND_159_2025#d7-k1"}


@pytest.mark.local_data
def test_incidental_contract_hit_cannot_replace_insurance_evidence_for_a_different_issue(service):
    builder = service.chain.context_builder
    unrelated = builder._get_chunk_by_id("VBHN_18_2026#d13-k2")
    governing = builder._get_chunk_by_id("ND_159_2025#d7-k1")
    first = "Hợp đồng lao động là gì?"
    second = "Tôi đã đủ tuổi nghỉ hưu và còn thiếu 3 năm BHXH tự nguyện. Tôi đóng bù được không?"
    assert service.chain._eligible_candidates([unrelated, governing], first + " " + second, issue_text=second) == [governing]
    ctx = builder.build_context([], {"insurance": [unrelated, governing]}, query=first + " " + second,
                                issue_queries={"insurance": second})
    assert governing["chunk_id"] in ctx.available_chunk_ids
    assert "VBHN_18_2026#d14-k2" not in ctx.available_chunk_ids


@pytest.mark.local_data
@pytest.mark.parametrize("question, relevant", [
    ("Tôi đang thực hiện hợp đồng lao động. Quyền lợi thai sản là gì?", False),
    ("Tôi đã ký hợp đồng lao động. Công ty trả chậm lương hai tháng thì xử lý như thế nào?", False),
    ("Hợp đồng lao động được hiểu như thế nào?", True),
    ("Tôi làm theo hợp đồng dịch vụ. Thỏa thuận này có phải là hợp đồng lao động không?", True),
])
def test_search_hit_for_definition_follows_the_issue_not_the_word_contract(service, question, relevant):
    row = service.chain.context_builder._get_chunk_by_id("VBHN_18_2026#d13-k1")
    assert bool(service.chain._eligible_candidates([row], question)) is relevant


@pytest.mark.local_data
def test_source_for_support_duration_is_independent_from_rates(service):
    from rag.voluntary_insurance_support import asks_support_rates
    q = "Nhà nước hỗ trợ tiền đóng BHXH tự nguyện tối đa mấy năm hay được hỗ trợ suốt đời?"
    assert not asks_support_rates(q)
    answer = service.ask(q, bypass_cache=True)
    assert "10 năm (120 tháng)" in answer["answer"] and "thời gian bạn tham gia" in answer["answer"]
    assert {c["chunk_id"] for c in answer["citations"]} == {"ND_159_2025#d5-k2"}
    assert not asks_support_rates("Ngân sách nào cấp kinh phí hỗ trợ đóng BHXH tự nguyện?")


@pytest.mark.local_data
def test_continued_work_keeps_actual_termination_separate_from_month_end(service):
    q = ("Người lao động đủ tuổi nghỉ hưu theo quy định nhưng vẫn tiếp tục làm việc theo thỏa thuận với doanh nghiệp "
         "thì thời điểm nghỉ hưu được xác định vào ngày nào?")
    reply = service.ask(q, bypass_cache=True)
    assert "vào thời điểm chấm dứt hợp đồng lao động" in reply["answer"]
    assert "cuối cùng của tháng" not in reply["answer"] and "nhiều lần" not in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"ND_135_2020#d3-k1"}


@pytest.mark.local_data
@pytest.mark.parametrize("question, expected, ids", [
    ("Sau thời điểm nghỉ hưu, người lao động bắt đầu hưởng chế độ hưu trí từ ngày nào?",
     "tháng liền kề sau tháng chấm dứt hợp đồng", {"VBHN_58_2025#d69-k1", "TT_12_2025#d15-k1",
                                                 "VBHN_58_2025#d101-k1", "VBHN_58_2025#d101-k2"}),
    ("Người đang đóng BHXH bắt buộc bắt đầu hưởng chế độ hưu trí ngay trong tháng đủ tuổi hay từ tháng sau?",
     "từ tháng liền kề sau tháng đủ tuổi", {"VBHN_58_2025#d69-k1", "TT_12_2025#d15-k1"}),
    ("Người lao động cần xác định quyền lợi bảo hiểm của mình. Sau khi đã xác định thời điểm nghỉ hưu, "
     "người lao động bắt đầu hưởng chế độ hưu trí trong tháng đủ tuổi hay từ tháng tiếp theo?",
     "tháng liền kề sau tháng chấm dứt hợp đồng", {"VBHN_58_2025#d69-k1", "TT_12_2025#d15-k1",
                                                  "VBHN_58_2025#d101-k1", "VBHN_58_2025#d101-k2"}),
    ("Tôi đang đóng BHXH bắt buộc và đã biết thời điểm nghỉ hưu. Tôi bắt đầu nhận lương hưu "
     "ngay trong tháng đủ tuổi hay từ tháng kế tiếp?", "từ tháng liền kề sau tháng đủ tuổi",
     {"VBHN_58_2025#d69-k1", "TT_12_2025#d15-k1"}),
    ("Năm 2024, sau thời điểm nghỉ hưu, người lao động bắt đầu hưởng chế độ hưu trí từ ngày nào?",
     "ngày đầu tiên của tháng liền kề sau thời điểm nghỉ hưu", {"ND_135_2020#d3-k2"}),
    ("Hồ sơ chỉ ghi năm sinh, không có ngày và tháng sinh. Khi xác định thời điểm nghỉ hưu thì dùng mốc nào?",
     "ngày 01 tháng 01 của năm sinh", {"ND_135_2020#d3-k3"}),
])
def test_retirement_dates_are_answered_from_the_applicable_clause(service, question, expected, ids):
    reply = service.ask(question, bypass_cache=True, update_memory=False)
    assert expected in reply["answer"] and not reply["needs_clarification"]
    assert {c["chunk_id"] for c in reply["citations"]} == ids


@pytest.mark.local_data
@pytest.mark.parametrize(("sex", "year", "age", "other_age"), [
    ("nam", 2026, "56 tuổi 6 tháng", "51 tuổi 6 tháng"),
    ("nữ", 2029, "53 tuổi", "48 tuổi"),
])
def test_early_age_uses_early_table_even_when_compared_with_ordinary_age(service, sex, year, age, other_age):
    q = f"Lao động {sex} nghỉ ở tuổi thấp hơn tuổi nghỉ hưu bình thường trong năm {year} thì tuổi thấp nhất là bao nhiêu?"
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    assert age in reply["answer"] and other_age in reply["answer"]
    assert {"ND_135_2020#d5-k2", "VBHN_58_2025#d64-k1-c", "VBHN_58_2025#d65-k1-b"} <= {c["chunk_id"] for c in reply["citations"]}
    assert not reply["needs_clarification"]


@pytest.mark.local_data
@pytest.mark.parametrize(("q", "expected", "suffix"), [
    ("Tôi ký hợp đồng lao động 4 tháng. Tôi phải tham gia BHTN hay phải từ đủ 6 tháng mới phải đóng?",
     "hợp đồng lao động 4 tháng", "-k1-a"),
    ("Công ty ký với tôi hợp đồng lao động 2 tháng. Tôi có thuộc diện tham gia BHTN không?",
     "lương tháng bằng hoặc cao hơn", "-k1-b"),
    ("Hợp đồng lao động 3 tuần thì có phải đóng BHTN không?", "chưa đạt ngưỡng 1 tháng", "-k1-a"),
    ("Tôi đang hưởng lương hưu, ký hợp đồng lao động 4 tháng thì có phải đóng BHTN không?",
     "không thuộc diện tham gia", "-k2"),
    ("Tôi làm việc bán thời gian theo hợp đồng 4 tháng thì có phải tham gia BHTN không?",
     "lương tháng bằng hoặc cao hơn", "-k1-b"),
])
def test_unemployment_coverage_binds_facts_and_alternatives_to_the_statute(service, q, expected, suffix):
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    assert expected in reply["answer"] and not reply["needs_clarification"]
    assert "LVL_74_2025#d31" + suffix in {c["chunk_id"] for c in reply["citations"]}


def test_threshold_in_question_is_not_evidence_for_a_statutory_minimum():
    from rag.output_validator import check_entailment_and_numbers
    source = "Hợp đồng lao động xác định thời hạn từ đủ 01 tháng trở lên."
    proposed = "Phải từ đủ 3 tháng trở lên mới phải tham gia."
    assert check_entailment_and_numbers(proposed, [source], [proposed])[0]
    assert not check_entailment_and_numbers("Không phải từ đủ 3 tháng trở lên mới phải tham gia.", [source], [proposed])[0]


@pytest.mark.local_data
def test_benefit_file_search_finds_implementing_list_and_all_required_items(service):
    from rag.benefit_evidence import benefit_request
    q = "Tôi muốn xin trợ cấp thất nghiệp thì cần chuẩn bị những giấy tờ nào để xác nhận nghỉ việc và quá trình đóng BHTN?"
    request = benefit_request(q)
    pool = service.chain.context_builder._corpus_cache["benefit_headings"][request.benefit]
    assert request.heading_candidates(pool, 1)[0]["chunk_id"] == "ND_374_2025#d14-k1"
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    assert all(t in reply["answer"] for t in ("Mẫu số 10", "quyết định thôi việc", "Sổ BHXH"))
    assert not reply["needs_clarification"]
    assert {c["article"] for c in reply["citations"]} == {"14"}


@pytest.mark.local_data
@pytest.mark.parametrize(("months", "paid"), [(12, 3), (36, 3), (47, 3), (48, 4), (149, 12), (180, 12)])
def test_unemployment_benefit_duration_changes_at_completed_intervals(service, months, paid):
    question = f"Tôi đã đóng bảo hiểm thất nghiệp được {months} tháng. Tôi được hưởng trợ cấp thất nghiệp trong bao nhiêu tháng?"
    reply = service.ask(question, bypass_cache=True, update_memory=False)
    assert f"**{paid} tháng trợ cấp thất nghiệp**" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"LVL_74_2025#d39-k2"}


@pytest.mark.local_data
def test_months_in_wage_average_are_not_an_eligibility_period(service):
    q = "Mức trợ cấp thất nghiệp mỗi tháng tính theo lương trong mấy tháng đóng gần nhất?"
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    assert "60%" in reply["answer"] and "gián đoạn" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"LVL_74_2025#d39-k1", "ND_374_2025#d15-k1"}


def test_implicit_nonperformance_keeps_the_duty_in_its_own_vector():
    previous = "Đang hưởng trợ cấp thất nghiệp tôi có phải thông báo tìm việc mỗi tháng không?"
    omitted = "Nếu không thực hiện thì quyền lợi của tôi ra sao?"
    issues = IssueDecomposer().decompose(previous + " " + omitted)
    assert len(issues) == 2 and "thông báo tìm việc" in issues[1].reference_context
    independent = IssueDecomposer().decompose("Tôi có phải báo trước khi nghỉ việc không? Nếu không trả lương đúng hạn thì công ty chịu trách nhiệm gì?")
    assert len(independent) == 2 and "báo trước" not in independent[1].reference_context


@pytest.mark.local_data
@pytest.mark.parametrize(("status", "start", "procedure"), [
    ("thuộc diện", "01/07/2026", "ND_318_2025#d5-k2-b"),
    ("không thuộc diện", "01/01/2027", "ND_318_2025#d6-k3-a"),
])
def test_procedure_and_start_date_follow_the_same_worker(service, status, start, procedure):
    q = f"Tôi đang làm việc và {status} BHXH bắt buộc. Tôi có phải đăng ký lao động riêng không?"
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    assert start in reply["answer"] and procedure in {c["chunk_id"] for c in reply["citations"]}


def test_polarity_of_insurance_scope_used_in_neural_ranking():
    from rag.retrieval_hints import compulsory_coverage, prefer_applicable_scope
    inside = {"chunk_id": "yes", "article_title": "Đối tượng đăng ký lao động",
              "content": "Người lao động thuộc đối tượng tham gia bảo hiểm xã hội bắt buộc."}
    outside = dict(inside, chunk_id="no", content="Người đang đi làm không thuộc đối tượng tham gia bảo hiểm xã hội bắt buộc.")
    assert prefer_applicable_scope("Tôi không thuộc diện BHXH bắt buộc.", [inside, outside])[0] == outside
    assert prefer_applicable_scope("Tôi thuộc diện BHXH bắt buộc.", [outside, inside])[0] == inside
    case = "Lan không thuộc diện BHXH bắt buộc, còn Minh thuộc diện BHXH bắt buộc."
    assert prefer_applicable_scope("Lan không thuộc diện BHXH bắt buộc.", [inside, outside], case)[0] == outside
    assert prefer_applicable_scope("Minh thuộc diện BHXH bắt buộc.", [outside, inside], case)[0] == inside
    assert not compulsory_coverage("Tôi có thuộc diện BHXH bắt buộc không?")


@pytest.mark.local_data
def test_applicability_window_is_distinct_from_separate_events(service):
    from rag.legal_time import query_event_time
    window = "Trong giai đoạn 12/08/2026–25/12/2026"
    assert not query_event_time(window).error
    assert query_event_time("Tôi nghỉ việc ngày 12/08/2026, công ty xử lý kỷ luật ngày 25/12/2026").error
    q = window + ", công ty còn phải xin cấp giấy phép hoạt động dịch vụ việc làm không?"
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    assert "không phải thực hiện thủ tục" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"NQ_66_18_2026#pl-i4-vieclam"}


@pytest.mark.local_data
@pytest.mark.parametrize("prefix", ["Đề nghị cho biết", "Doanh nghiệp hỏi", "Theo nghị quyết của công ty,",
                                    "Xin giải thích", "De nghi cho biet"])
def test_request_wording_does_not_turn_working_hours_into_time_off(service, prefix):
    q = prefix + " thời giờ làm việc bình thường tối đa là bao nhiêu giờ trong một ngày và trong một tuần?"
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    assert all(s in reply["answer"] for s in ("8 giờ", "48 giờ", "10 giờ"))
    assert {c["article"] for c in reply["citations"]} == {"105"}


@pytest.mark.local_data
def test_request_for_rest_can_follow_a_polite_request_in_the_same_sentence(service):
    q = "Đề nghị cho biết mỗi tuần người lao động được nghỉ ít nhất bao nhiêu giờ liên tục?"
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    assert "24 giờ" in reply["answer"] and {c["article"] for c in reply["citations"]} == {"111"}
def test_benefit_amounts_and_fact_free_introductions_do_not_request_a_fine():
    from rag.retrieval_hints import asks_for_substantive_rule

    assert asks_for_substantive_rule("Phát sinh tình huống này, làm ca đêm có được nghỉ giữa giờ không?")
    assert asks_for_substantive_rule("Mức tiền trợ cấp thất nghiệp được bao nhiêu theo Nghị định 374/2025/NĐ-CP?")
    assert not asks_for_substantive_rule("Doanh nghiệp bị phạt bao nhiêu nếu không cho nghỉ giữa ca?")
    assert not asks_for_substantive_rule("Mức tiền phạt tối đa trong Nghị định 283/2026/NĐ-CP?")
@pytest.mark.local_data
def test_prevention_and_compensation_use_different_accident_evidence():
    from rag.retrieval_hints import prefer_applicable_scope

    builder = ContextBuilder()
    compensation = builder._get_chunk_by_id("L_84_2015#d38-k5")
    prevention = builder._get_chunk_by_id("L_84_2015#d7-k2-c")
    risk = "Quản đốc ép tôi tiếp tục làm việc khi có nguy cơ tai nạn đe dọa tính mạng, có đúng luật?"
    injury = "Tôi bị tai nạn do lỗi của tôi, công ty có phải trợ cấp không?"
    assert prefer_applicable_scope(risk, [compensation, prevention])[0] == prevention
    assert prefer_applicable_scope(injury, [compensation, prevention])[0] == compensation


@pytest.mark.local_data
def test_shared_fund_name_does_not_select_the_injury_instead_of_the_disease():
    from rag.retrieval_hints import prefer_applicable_scope

    corpus = ContextBuilder()
    disease = corpus._get_chunk_by_id("L_84_2015#d46-k1-b")
    accident = corpus._get_chunk_by_id("L_84_2015#d45-k2")
    fund = "Tôi yêu cầu Quỹ bảo hiểm tai nạn lao động, bệnh nghề nghiệp giải quyết chế độ."
    assert prefer_applicable_scope("Tôi bị bệnh nghề nghiệp. " + fund, [accident, disease])[0] == disease
    assert prefer_applicable_scope("Tôi bị tai nạn tại xưởng. " + fund, [disease, accident])[0] == accident


@pytest.mark.local_data
def test_training_group_uses_the_text_in_effect_on_the_accident_date():
    from rag.legal_time import assess_source, query_event_time

    corpus = ContextBuilder()
    original = corpus._get_chunk_by_id("ND_44_2016#d17-k4")
    amended = corpus._get_chunk_by_id("VBHN_2279_2023#d17-k4")
    old_date, new_date = (query_event_time(f"Ngày {d}") for d in ("07/10/2018", "08/10/2018"))
    assert "1, 3, 5, 6" in amended["content"] and "1, 2, 3 và 5" in original["content"]
    assert not assess_source(original, new_date)[0] and not assess_source(amended, old_date)[0]
    assert assess_source(amended, new_date)[0]


@pytest.mark.local_data
def test_gazetted_accident_articles_match_their_identity_and_requested_action():
    from rag.retrieval_hints import prefer_applicable_scope
    from rag.statutory_reference import procedural_heading

    corpus = ContextBuilder()
    for identity, title in (("ND_39_2016#d2-k1", "Đối tượng áp dụng"),
                            ("ND_39_2016#d9-k1-a", "Phân loại tai nạn lao động"),
                            ("ND_39_2016#d16-k2", "Hồ sơ vụ tai nạn lao động")):
        assert corpus._get_chunk_by_id(identity)["article_title"] == title
    assert "lĩnh vực nghệ thuật" in corpus._get_chunk_by_id("ND_39_2016#d34-k1")["article_title"]
    query = "Công ty có thể trả bằng tiền khoản bồi dưỡng bằng hiện vật cho người lao động không?"
    candidates = [corpus._get_chunk_by_id(cid) for cid in ("TT_24_2022#d3-k1", "TT_24_2022#d5-k1", "TT_24_2022#d5-k2")]
    assert prefer_applicable_scope(query, candidates)[0]["chunk_id"] == "TT_24_2022#d5-k2"
    assert procedural_heading("Ai được bồi dưỡng bằng hiện vật?")[0].startswith("dieu kien")


@pytest.mark.local_data
@pytest.mark.parametrize("ratio,article", [("22%", "48"), ("30%", "48"), ("31%", "49"), ("47%", "49")])
def test_disease_fund_payment_uses_the_assessed_percentage(service, ratio, article):
    reply = service.ask(f"Tôi mắc bệnh nghề nghiệp, năm 2025 được giám định suy giảm {ratio}. Tôi hưởng trợ cấp theo hình thức nào?",
                        bypass_cache=True, update_memory=False)
    assert {c["article"] for c in reply["citations"]} == {"46", article}
    assert ("một lần" if article == "48" else "hằng tháng") in reply["answer"]
    assert "Lưu ý đối chiếu bắt buộc" not in reply["answer"]


@pytest.mark.local_data
def test_permit_attachment_validity_is_separate_from_the_application_deadline(service):
    from rag.context_builder import ContextBuilder
    from rag.conversational import fold_vietnamese
    from rag.retrieval_hints import prefer_applicable_scope
    from rag.statutory_reference import work_permit_attachment

    question = "Để xin giấy phép lao động, phiếu lý lịch tư pháp được cấp cách ngày nộp hồ sơ tối đa bao lâu?"
    corpus = ContextBuilder()
    candidates = [corpus._get_chunk_by_id(f"ND_219_2025#{part}") for part in ("d22-k1", "d18-k1", "d18-k4")]
    assert prefer_applicable_scope(question, candidates)[0]["chunk_id"] == "ND_219_2025#d18-k4"
    reply = service.ask(question, bypass_cache=True, update_memory=False)
    assert {c["chunk_id"] for c in reply["citations"]} == {"ND_219_2025#d18-k4", "ND_219_2025#d6-k3-a"}
    assert "6 tháng" in reply["answer"] and "liên thông" in reply["answer"]
    filing = "Tôi đã có phiếu lý lịch tư pháp. Thời hạn nộp hồ sơ xin giấy phép lao động trước ngày bắt đầu làm việc là bao lâu?"
    assert work_permit_attachment(fold_vietnamese(filing)) is None


@pytest.mark.local_data
@pytest.mark.parametrize("subject", ["Người lao động Việt Nam", "Bà Hạnh", "Tôi"])
def test_overseas_employment_rights_survive_a_change_of_subject(service, subject):
    q = f"{subject} đang ở nước ngoài có quyền đơn phương chấm dứt hợp đồng khi bị cưỡng bức lao động không?"
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    assert not reply["needs_clarification"]
    assert "theo hợp đồng" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"LUAT_69_2020#d6-k1-đ"}


@pytest.mark.local_data
def test_asking_which_insurance_capacity_applies_does_not_return_a_definition(service):
    q = ("Tôi là chủ hộ kinh doanh đồng thời có hợp đồng lao động với công ty. Việc tham gia BHXH bắt buộc "
         "được xác định theo cả hai tư cách hay theo một đối tượng ưu tiên?")
    reply = service.ask(q, bypass_cache=True, update_memory=False)
    ids = {c["chunk_id"] for c in reply["citations"]}
    assert "ND_158_2025#d3-k3-a" in ids
    assert "VBHN_58_2025#d3-k3" not in ids
    assert "theo diện người lao động theo hợp đồng" in reply["answer"]
