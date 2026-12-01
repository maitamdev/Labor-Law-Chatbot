"""Exact provisions and statutory rates must survive misleading input and model output."""
import json
from types import SimpleNamespace

import pytest

from app.chat_service import ChatService
from rag.chain import ConversationMemory, VietLaborRAGChain
from rag.citation_integrity import unsupported_document_number
from rag.context_builder import ContextBuilder
from rag.legal_issue_parser import LegalIssueParser
from rag.output_validator import LegalAnswer, LegalFinding, OutputValidator, check_entailment_and_numbers
from rag.query_router import QueryRouter
from rag.statutory_constraints import StatutoryConstraintEngine
from rag.statutory_lookup import lookup_topic, probation_wage_floor


@pytest.fixture
def service():
    chain = VietLaborRAGChain.__new__(VietLaborRAGChain)
    chain.context_builder = ContextBuilder()
    chain.router = QueryRouter()
    chain.memory = ConversationMemory()
    chain._resolve_followup = lambda *args: pytest.fail("Unexpected model or retrieval path")
    return ChatService(chain)


@pytest.mark.local_data
@pytest.mark.parametrize("measure,expected", [("khiển trách", "3 tháng"), ("cách chức", "3 năm"),
                                              ("kéo dài thời hạn nâng lương", "6 tháng")])
def test_expungement_uses_the_period_for_the_actual_measure(service, measure, expected):
    result = service.ask(f"Nhân viên bị kỷ luật {measure} được xóa kỷ luật sau bao lâu nếu không tái phạm?")
    assert f"{expected} kể từ ngày bị xử lý" in result["answer"]
    assert "không tiếp tục vi phạm" in result["answer"]
    assert [c["chunk_id"] for c in result["citations"]] == ["VBHN_18_2026#d126-k1"]


@pytest.mark.local_data
@pytest.mark.parametrize("activity", ["tổ chức cuộc họp ngoài giờ làm việc", "tiếp cận người lao động tại nơi làm việc"])
def test_representatives_access_does_not_become_an_overtime_order(service, activity):
    result = service.ask(f"Tổ chức đại diện người lao động có quyền {activity} không?")
    assert {c["article"] for c in result["citations"]} == {"176", "178"}
    assert "không ảnh hưởng" in result["answer"]
    assert "đồng ý làm thêm" not in result["answer"]


@pytest.mark.local_data
@pytest.mark.parametrize("question", [
    "Công ty phải thanh toán trong thời hạn 15 ngày làm việc sau khi chấm dứt hợp đồng lao động, đúng không?",
    "Thời hạn thanh toán sau khi chấm dứt hợp đồng lao động là bao lâu?",
    "Trong trường hợp nào công ty được kéo dài thời hạn thanh toán khi chấm dứt hợp đồng lao động?",
])
def test_termination_settlement_answers_with_ordinary_deadline_and_exception(service, question):
    result = service.ask(question)
    assert result["answer"].startswith("Hai bên phải thanh toán")
    assert "14 ngày làm việc" in result["answer"] and "tối đa **30 ngày**" in result["answer"]
    assert "15 ngày" not in result["answer"] and question not in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d48-k1"}
    if "trường hợp nào" in question:
        assert all(f"{i}." in result["answer"] for i in range(1, 5))
        assert "không phải là cá nhân" in result["answer"] and "dịch bệnh nguy hiểm" in result["answer"]


@pytest.mark.local_data
@pytest.mark.parametrize("query,chunk,word", [
    ("Trích điểm d khoản 2 Điều 35 Bộ luật Lao động", "VBHN_18_2026#d35-k2-d", "quấy rối"),
    ("Trích điểm đ khoản 2 Điều 35 Bộ luật Lao động", "VBHN_18_2026#d35-k2-đ", "mang thai"),
    ("Khoản 1 Điều 55 Nghị định 145/2020/NĐ-CP quy định gì?", "ND_145_2020#d55-k1", "200%"),
    ("Điểm b khoản 1 Điều 55 Nghị định số 145/2020/NĐ-CP", "ND_145_2020#d55-k1-b", "150%"),
])
def test_exact_source_in_visible_answer(service, query, chunk, word):
    result = service.ask(query)
    assert result["is_fully_grounded"]
    assert [c["chunk_id"] for c in result["citations"]] == [chunk]
    assert word in result["answer"]


@pytest.mark.parametrize("query", [
    "Điều 55 Nghị định 999/2099/NĐ-CP",
    "Điểm z khoản 1 Điều 55 Nghị định 145/2020/NĐ-CP",
    "Khoản 99 Điều 55 Nghị định 145/2020/NĐ-CP",
])
def test_missing_reference_never_switches_to_a_different_provision(service, query):
    result = service.ask(query)
    assert result["needs_clarification"] and not result["citations"]
    assert "55" in result["answer"]


def test_case_mentioning_a_decree_is_not_a_request_for_a_quote():
    assert lookup_topic("Theo khoản 1 Điều 55 Nghị định 145/2020/NĐ-CP, tôi được bao nhiêu tiền?") is None


@pytest.mark.local_data
@pytest.mark.parametrize("request_wording", ["đề nghị được làm đúng công việc đã ký", "xin được trở lại vị trí theo hợp đồng"])
def test_restore_job_request_requires_examining_the_no_notice_exception(service, request_wording):
    question = ("Chị Hiền ký hợp đồng lao động 36 tháng làm kiểm tra chất lượng sản phẩm, nhưng từ ngày vào công ty "
                f"đã phải cắt chỉ thừa suốt ba tháng. Chị nhiều lần {request_wording}, công ty không giải thích lý do. "
                "Chị nghỉ việc không báo trước có trái pháp luật không?")
    result = service.ask(question)
    required = {"VBHN_18_2026#d35-k2-a", "VBHN_18_2026#d29-k1", "VBHN_18_2026#d29-k2"}
    assert result["is_fully_grounded"] and required <= {c["chunk_id"] for c in result["citations"]}
    assert "nếu công ty" in result["answer"] and "số ngày làm việc thực tế" in result["answer"]
    assert "MISASSIGNED_WORK_TERMINATION" in LegalIssueParser().parse(question).legal_events
    assert "MISASSIGNED_WORK_TERMINATION" in {c.check.check_id for c in StatutoryConstraintEngine().plan(question).fired}


WAGE_SOURCE = "Tiền lương thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó."


@pytest.mark.parametrize("bad_rate", ["95%", "**95 %**", "95 phần trăm", "8,5%"])
def test_user_cannot_establish_a_statutory_rate(bad_rate):
    answer = f"Theo luật, lương thử việc tối thiểu là {bad_rate}."
    error, _ = check_entailment_and_numbers(answer, [WAGE_SOURCE, "Điều 95. Kỳ hạn trả lương"], [answer])
    assert error


@pytest.mark.parametrize("answer,source", [
    ("Công ty đã trả bạn 70%. Mức tối thiểu là 85%.", WAGE_SOURCE),
    ("Theo quy định, mức tối đa là 8,5 phần trăm.", "Mức đóng tối đa là 8.50%."),
    ("Hợp đồng của bạn cam kết trả ít nhất 95%, còn mức sàn theo luật là 85%.", WAGE_SOURCE),
])
def test_reported_facts_and_equivalent_percentages_remain_usable(answer, source):
    assert check_entailment_and_numbers(answer, [source], [answer]) == (None, [])


@pytest.mark.local_data
@pytest.mark.parametrize("question,opening", [
    ("Lương thử việc tối thiểu là 95% đúng không?", "Không."),
    ("Lương thử việc tối thiểu là 85% đúng không?", "Đúng."),
    ("Lương thử việc tối thiểu là bao nhiêu phần trăm?", "Hai bên"),
])
def test_probation_floor_answer_uses_its_own_source(service, question, opening):
    result = service.ask(question)
    assert result["answer"].startswith(opening) and "85%" in result["answer"]
    assert [c["chunk_id"] for c in result["citations"]] == ["VBHN_18_2026#d26"]


@pytest.mark.local_data
def test_floor_is_read_from_the_active_corpus(tmp_path):
    row = dict(ContextBuilder()._get_chunk_by_id("VBHN_18_2026#d26"))
    row["content"] = row["content"].replace("85%", "88%")
    corpus = tmp_path / "fixture.jsonl"
    corpus.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    topic = probation_wage_floor("Lương thử việc tối thiểu là 85% đúng không?", ContextBuilder(corpus_path=str(corpus)))
    assert topic and topic.guide.startswith("Không.") and "88%" in topic.guide


@pytest.mark.local_data
def test_finding_cannot_borrow_another_findings_percentage():
    builder = ContextBuilder()
    ids = ["VBHN_18_2026#d26", "VBHN_18_2026#d98-k1-a"]
    context = builder.build_context([builder._get_chunk_by_id(cid) for cid in ids],
                                    enforce_statutory_bridge=False)
    evidence = {block.chunk_id: block.evidence_id for block in context.evidence_blocks}
    findings = [LegalFinding(issue_id="a", issue="Lương thử việc", finding="Lương thử việc tối thiểu là 150%.",
                             evidence_ids=[evidence[ids[0]]]),
                LegalFinding(issue_id="b", issue="Lương làm thêm", finding="Làm thêm ngày thường được trả ít nhất 150%.",
                             evidence_ids=[evidence[ids[1]]])]
    result = OutputValidator().validate_and_format(
        LegalAnswer(answer=" ".join(f.finding for f in findings), findings=findings),
        context.available_chunk_ids, context.chunk_metadata_registry, evidence_mapper=context.evidence_mapper,
        issue_evidence_map={"a": [ids[0]], "b": [ids[1]]},
    )
    assert not result.is_fully_grounded and result.abstain_reason
    assert result.unresolved_issue_ids == ["a"]


def test_a_floor_cannot_be_used_as_a_cap():
    reason, _ = check_entailment_and_numbers("Mức tối đa là 85%.", [WAGE_SOURCE], [])
    assert reason and "85%" in reason


def test_abstaining_model_cannot_display_a_conclusion_without_evidence():
    claim = "Luật cho phép trả lương thử việc tối thiểu là 5%."
    result = OutputValidator().validate_and_format(
        LegalAnswer(answer=claim, abstain=True, findings=[LegalFinding(issue="Lương", finding=claim)]),
        set(), {},
    )
    assert result.abstain and not result.is_fully_grounded
    assert claim not in result.raw_answer + result.final_answer and not result.legal_findings


def test_decree_number_is_checked_even_without_an_article():
    known = ["145/2020/NĐ-CP"]
    assert unsupported_document_number("Theo Nghị định 145/2020/NĐ-CP, …", [], known) is None
    assert unsupported_document_number("Theo Nghị định 145/2020/NĐ-CP, …", ["Theo 145/2020/NĐ-CP"], []) is None
    assert unsupported_document_number("Tôi chưa xác minh được Nghị định 999/2099/NĐ-CP.", [], known) is None
    assert unsupported_document_number("Theo Nghị định 145/2099/NĐ-CP, …", [], known)


@pytest.mark.local_data
@pytest.mark.parametrize("unsupported", ["tối thiểu là 95%", "theo Nghị định 999/2099/NĐ-CP"])
def test_repeated_model_error_is_replaced_by_source_text(unsupported):
    question = "Mức tiền lương của người lao động trong thời gian thử việc được quy định như thế nào?"
    builder = ContextBuilder()
    chunk = builder._get_chunk_by_id("VBHN_18_2026#d26")
    calls = []

    def invoke(messages):
        calls.append(messages)
        claim = f"Lương thử việc {unsupported}."
        return SimpleNamespace(content=json.dumps({
            "answer": claim, "findings": [{"issue_id": "issue_1", "issue": question,
                                           "conclusion": claim, "evidence_ids": ["E1"]}]
        }, ensure_ascii=False))

    manager = SimpleNamespace(get_llm=lambda: SimpleNamespace(invoke=invoke))
    retriever = SimpleNamespace(bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path))
    chain = VietLaborRAGChain(hybrid_retriever=retriever, llm_manager=manager)
    issues = chain.decomposer.decompose(question)
    result = chain._generate_and_validate(
        question, question, chain.router.route(question), chain.premise_gate.evaluate(chain.issue_parser.parse(question)),
        [chunk], [chunk["chunk_id"]], {}, issues, chain.case_analyzer.analyze(question, issues), {},
    )["validated_resp"]
    assert len(calls) == 2
    assert result.is_fully_grounded and "85%" in result.final_answer
    assert chunk["chunk_id"] in result.cited_chunk_ids
    assert unsupported not in result.final_answer and all(unsupported not in f.finding for f in result.legal_findings)
