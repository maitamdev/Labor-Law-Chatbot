"""Regress actual false-positive benefits and missing conditional sources."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from app.chat_service import ChatService
from rag.chain import VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.evidence_selector import EvidenceSelector
from rag.legal_issue_parser import LegalIssueParser
from rag.social_insurance_boundaries import boundary_kind, social_insurance_boundaries
from rag.statutory_lookup import complete_topic_context

CASES = json.loads((Path(__file__).parent / "fixtures/bhxh_boundaries.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def builder():
    return ContextBuilder()


@pytest.mark.local_data
@pytest.mark.parametrize("case", CASES + [
    {"id": "written_supplement", "question": "Công ty ghi khoản bổ sung cố định trong hợp đồng lao động. "
     "Khoản này có được tính vào lương đóng BHXH không?", "sources": ["ND_158_2025#d7-k1-c"]},
    {"id": "written_allowance", "question": "Công ty ghi phụ cấp để bù đắp điều kiện lao động trong hợp đồng "
     "lao động. Khoản này có được tính vào lương đóng BHXH không?", "sources": ["ND_158_2025#d7-k1-b"]},
], ids=lambda c: c["id"])
def test_service_uses_complete_applicable_conditions_without_model_guess(builder, case):
    def unexpected(*args, **kwargs):
        pytest.fail("A reviewed statutory reading must not call the model or fuzzy retrieval")
    chain = VietLaborRAGChain(
        hybrid_retriever=cast(Any, SimpleNamespace(retrieve=unexpected,
            bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path), dense_ready=False, graph_available=False)),
        llm_manager=cast(Any, SimpleNamespace(get_llm=unexpected, model_name="unused")),
    )
    chain._resolve_followup = lambda q, *args: (q, False)
    payload = ChatService(chain).ask(case["question"], update_memory=False, bypass_cache=True)
    assert payload["is_fully_grounded"] and not payload["needs_clarification"]
    for cid in case["sources"]:
        assert cid in str(payload["citations"])
    assert "Verified BHXH" in payload["retrieval_method"]


@pytest.mark.parametrize("query", [
    "Năm 2024 nam đóng BHXH 15 năm thì tỷ lệ lương hưu có phải 40% không?",
    "Năm 2025 đi làm trước hạn sinh con có được hưởng dưỡng sức thai sản?",
    "Ngày 31/02/2026 nghỉ chăm con ốm được bao nhiêu ngày?",
])
def test_old_interval_and_invalid_date_never_inherit_new_rule(builder, query):
    result = social_insurance_boundaries(query, builder)
    assert result and result.clarification and result.topic is None


@pytest.mark.parametrize("query", [
    "Nghỉ chăm con ốm bao lâu và công ty sa thải tôi có đúng không?",
    "Nghỉ chăm con ốm bao lâu và dưỡng sức sau thai sản như thế nào?",
    "Hồ sơ hưởng dưỡng sức thai sản nộp ở đâu?",
    "Bán thời gian hợp đồng 2 tháng đóng BHXH và tính lương làm thêm thế nào?",
    "Nam nghỉ hưu sớm do suy giảm khả năng lao động, tỷ lệ lương hưu là 40% đúng không?",
    "Tuổi nghỉ hưu năm 2026 là bao nhiêu và tỷ lệ lương hưu thế nào?",
    "Tôi vừa đóng BHXH bắt buộc vừa đóng tự nguyện, tỷ lệ lương hưu tính thế nào?",
    "Hợp đồng bán thời gian được gia hạn liên tiếp có cần BHXH không?",
    "Nghỉ dưỡng sức sau khi ốm đau bao nhiêu ngày?",
])
def test_other_or_compound_issues_keep_the_reasoning_pipeline(query):
    assert boundary_kind(query) is None


@pytest.mark.local_data
@pytest.mark.parametrize("query,expected", [
    ("Nghỉ chăm sóc con bị bệnh: cha và mẹ có chung hạn mức ngày không?", "child_sickness_quota"),
    ("Con 2 tuổi bị ốm, bố và mẹ mỗi người được nghỉ tối đa mấy ngày?", "child_sickness_quota"),
    ("Con đã đủ 7 tuổi, tôi nghỉ chăm con ốm có hạn mức 15 ngày không?", "child_sickness_quota"),
    ("Tôi không đi làm sớm, đã hết thời gian nghỉ sinh con. Điều kiện dưỡng sức sau thai sản?", "maternity_convalescence"),
    ("Hợp đồng không trọn thời gian từ đủ 01 tháng, có phải đóng BHXH?", "parttime_contract_coverage"),
    ("Đã hết hạn nghỉ ốm đau dài ngày, vẫn điều trị thì được hưởng tiếp không?", "long_term_sickness"),
])
def test_paraphrases_use_conditions_not_a_memorized_case(builder, query, expected):
    result = social_insurance_boundaries(query, builder)
    assert result and result.topic and result.topic.key == "bhxh_" + expected


@pytest.mark.local_data
@pytest.mark.parametrize("scheme,required,forbidden", [
    ("BHXH bắt buộc", "d66", "d99"),
    ("BHXH tự nguyện", "d99", "d66"),
])
def test_pension_regime_keeps_its_own_basis(builder, scheme, required, forbidden):
    result = social_insurance_boundaries(f"Nam đóng {scheme} 15 năm, đã đủ điều kiện, tỷ lệ lương hưu?", builder)
    assert result and result.topic
    ids = result.topic.exact_chunk_ids
    assert any(required in cid for cid in ids) and not any(forbidden in cid for cid in ids)


@pytest.mark.local_data
def test_ambiguous_regime_is_not_silently_assumed_voluntary(builder):
    result = social_insurance_boundaries(CASES[-1]["question"], builder)
    assert result and result.topic
    assert "chưa xác định rõ loại BHXH" in result.topic.guide
    assert "tiền lương" in result.topic.guide and "thu nhập" in result.topic.guide


@pytest.mark.local_data
@pytest.mark.parametrize("term,expected", [
    ("2 tháng", "Hợp đồng 2 tháng đã đủ thời hạn"),
    ("11 tháng", "Hợp đồng 11 tháng đã đủ thời hạn"),
    ("2 năm", "Hợp đồng 2 năm đã đủ thời hạn"),
    ("3 tuần", "Hợp đồng dưới 1 tháng chưa đủ thời hạn"),
])
def test_mandatory_contract_duration_uses_statutory_threshold_not_the_suggested_one(builder, term, expected):
    question = f"HĐLĐ xác định thời hạn {term} có phải đóng BHXH bắt buộc hay chỉ hợp đồng từ 3 tháng mới phải đóng?"
    result = social_insurance_boundaries(question, builder)
    assert result and result.topic
    assert expected in result.topic.guide and "từ đủ 1 tháng" in result.topic.guide
    assert "công dân Việt Nam" in result.topic.guide and "khoản 1 Điều 2" in result.topic.guide
    assert result.topic.exact_chunk_ids == ("VBHN_58_2025#d2-k1-a",)


@pytest.mark.local_data
@pytest.mark.parametrize("months,status", [(11, "chưa đạt"), (12, "đạt"), (24, "đạt")])
def test_foreign_employee_uses_own_threshold_and_exceptions(builder, months, status):
    result = social_insurance_boundaries(f"Người lao động nước ngoài ký HĐLĐ {months} tháng tại Việt Nam "
                                         "có phải đóng BHXH bắt buộc không?", builder)
    assert result and result.topic and f"{months} tháng {status}" in result.topic.guide
    assert "nội bộ doanh nghiệp" in result.topic.guide and "tại thời điểm ký" in result.topic.guide
    assert "Điều ước quốc tế" in result.topic.guide and result.topic.provisions == (("VBHN_58_2025", 2, (2,)),)


@pytest.mark.local_data
def test_seconded_employee_keeps_insurance_regime_during_internship(builder):
    query = "Nhân viên được công ty cử đi thực tập ở nước ngoài, vẫn được trả lương tại Việt Nam, có phải đóng BHXH không?"
    result = social_insurance_boundaries(query, builder)
    assert result and result.topic and result.topic.exact_chunk_ids == ("ND_158_2025#d3-k1",)
    assert LegalIssueParser().parse(query).material_facts.get("claimed_label") != "internship"
    assert boundary_kind("Sinh viên thực tập theo giấy giới thiệu của trường có phải đóng BHXH không?") is None


@pytest.mark.local_data
def test_household_owner_contribution_timeline_distinguishes_the_revenue_boundary(builder):
    query = "Chủ hộ kinh doanh có đăng ký tham gia BHXH bắt buộc từ khi nào?"
    result = social_insurance_boundaries(query, builder)
    assert result and result.topic
    for condition in ("01/07/2025", "01/01/2026", "trên 1 tỷ đồng", "từ 1 tỷ đồng trở xuống", "01/07/2029", "ItemID=27103"):
        assert condition in result.topic.guide
    earlier = social_insurance_boundaries("Chủ hộ kinh doanh không nộp thuế theo phương pháp kê khai "
                                          "có phải tham gia BHXH bắt buộc ngay từ năm 2025 không?", builder)
    assert earlier and earlier.topic and "Trong năm 2025, bạn chưa phải" in earlier.topic.guide


@pytest.mark.local_data
@pytest.mark.parametrize("question,source", [
    ("Hoa hồng thay đổi theo doanh số có đưa vào lương đóng BHXH không?", "ND_158_2025#d7-k1-c"),
    ("Phụ cấp độc hại đã ghi trong hợp đồng có tính vào lương đóng BHXH không?", "ND_158_2025#d7-k1-b"),
    ("Lương theo chế độ tiền lương do Nhà nước quy định gồm khoản nào để làm căn cứ đóng BHXH?", "VBHN_58_2025#d31-k1-a"),
    ("Với HĐLĐ trả lương theo tuần, tiền lương làm căn cứ đóng BHXH được quy đổi như thế nào?", "ND_158_2025#d7-k2"),
])
def test_wage_base_depends_on_regime_and_payment_type(builder, question, source):
    result = social_insurance_boundaries(question, builder)
    assert result and result.topic and source in result.topic.exact_chunk_ids


def test_wage_base_does_not_absorb_benefit_or_leave_question():
    from rag.contribution_wages import contribution_wage_topic
    assert contribution_wage_topic("Phụ cấp tính vào lương đóng BHXH thế nào và tôi được nghỉ phép bao nhiêu ngày?") is None


@pytest.mark.local_data
@pytest.mark.parametrize("question,point,clause,details", [
    ("Người Việt đi làm việc ở nước ngoài theo hợp đồng đóng BHXH bao nhiêu phần trăm và kỳ đóng ra sao?",
     "g", 2, ("22%", "12 tháng", "đóng trước một lần")),
    ("Chủ hộ kinh doanh đã thuộc diện BHXH, tỷ lệ và phương thức đóng thế nào?",
     "m", 4, ("25%", "3%", "22%", "06 tháng")),
    ("Người quản lý doanh nghiệp không hưởng tiền lương đóng BHXH theo tỷ lệ nào?",
     "n", 4, ("25%", "3%", "22%")),
])
def test_contribution_terms_follow_the_subject_defined_in_another_article(builder, question, point, clause, details):
    result = social_insurance_boundaries(question, builder)
    assert result and result.topic
    assert f"VBHN_58_2025#d2-k1-{point}" in result.topic.exact_chunk_ids
    assert f"VBHN_58_2025#d33-k{clause}-a" in result.topic.exact_chunk_ids
    assert all(detail in result.topic.guide for detail in details)


def test_point_reference_list_preserves_d_and_cross_document_boundaries():
    from rag.evidence_mapper import same_document_point_references

    text = "điểm d và điểm đ khoản 1 Điều 2 của Luật này; điểm n khoản 2 Điều 3 Luật Việc làm"
    assert same_document_point_references(text, "DOC") == ("DOC#d2-k1-d", "DOC#d2-k1-đ")


@pytest.mark.local_data
def test_temporary_medical_absence_preserves_the_subject_for_retrieval_and_citations(builder):
    from rag.statutory_constraints import StatutoryConstraintEngine

    query = "Tôi nghỉ việc để điều trị viêm phổi, không phải bệnh nghề nghiệp, có được hưởng chế độ ốm đau không?"
    issue = LegalIssueParser().parse(query)
    assert {"TERMINATION", "OCCUPATIONAL_DISEASE"}.isdisjoint(issue.legal_events)
    assert "SICKNESS_ELIGIBILITY" in issue.required_evidence_roles
    assert "SICKNESS_BENEFIT_DURATION" not in issue.required_evidence_roles
    assert "PROTECTED_SICKNESS" not in {f.check.check_id for f in StatutoryConstraintEngine().plan(query).fired}
    assessment = social_insurance_boundaries(query, builder)
    assert assessment and assessment.topic and "VBHN_58_2025#d42-k1-a" in assessment.topic.exact_chunk_ids
    dismissal = query + " Công ty sa thải tôi khi còn nằm viện có đúng không?"
    assert "PROTECTED_SICKNESS" in {f.check.check_id for f in StatutoryConstraintEngine().plan(dismissal).fired}
    assert social_insurance_boundaries(dismissal, builder) is None


@pytest.mark.local_data
def test_missing_or_altered_exception_stops_assertion(monkeypatch, builder):
    query = CASES[1]["question"]
    result = social_insurance_boundaries(query, builder)
    assert result and result.topic
    context = complete_topic_context(builder, result.topic, query)
    assert context
    context.evidence_blocks = [replace(b, content="Được hưởng không cần điều kiện")
                              if b.chunk_id.endswith("d60-k4") else b for b in context.evidence_blocks]
    monkeypatch.setattr("rag.social_insurance_boundaries.complete_topic_context", lambda *args: context)
    result = social_insurance_boundaries(query, builder)
    assert result and result.clarification and not result.topic
    monkeypatch.setattr("rag.social_insurance_boundaries.complete_topic_context", lambda *args: None)
    result = social_insurance_boundaries(query, builder)
    assert result and result.clarification and not result.topic


@pytest.mark.local_data
@pytest.mark.parametrize("status", ["chưa hưởng lương hưu", "không đang hưởng lương hưu", "không phải lao động cao tuổi"])
def test_negated_status_does_not_lock_elderly_contract_sources(builder, status):
    query = f"Tôi {status}, ký hợp đồng bán thời gian 20 ngày, có phải đóng BHXH bắt buộc không?"
    issue = LegalIssueParser().parse(query)
    assert "ELDERLY_WORKER" not in issue.legal_events
    selected = EvidenceSelector().select_evidence(issue, [builder._get_chunk_by_id("VBHN_58_2025#d2-k1-a")])
    assert "VBHN_18_2026#d149-k1" not in selected.selected_chunk_ids
    assert "VBHN_18_2026#d148-k1" not in selected.selected_chunk_ids


def test_affirmative_elderly_contract_case_is_preserved():
    issue = LegalIssueParser().parse("Tôi đang hưởng lương hưu, muốn đi làm lại và ký hợp đồng xác định thời hạn nhiều lần được không?")
    assert "ELDERLY_WORKER" in issue.legal_events
