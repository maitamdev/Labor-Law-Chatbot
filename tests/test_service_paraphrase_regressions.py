"""Regression/adversarial variants found by running the frozen service probes."""
from types import SimpleNamespace

import pytest

from rag.birth_leave_intent import birth_leave_subject
from rag.calculation_grounding import calculation_topic
from rag.chain import VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.legal_calculator import BenefitCalculator
from rag.maternity_duration import birth_leave_duration
from rag.output_validator import LegalAnswer, LegalFinding, OutputValidator, ValidatedResponse
from rag.penalty_calculator import wage_penalty
from rag.query_router import QueryRouter
from rag.statutory_constraints import CHECKS, FiredCheck, StatutoryConstraintEngine
from rag.statutory_lookup import complete_topic_context


@pytest.fixture(scope="module")
def builder():
    return ContextBuilder()


@pytest.mark.parametrize("query,expected", [
    ("Tôi đủ điều kiện BHXH, đã có một con còn sống trước khi sinh đôi. Tôi nghỉ mấy tháng?", "mother"),
    ("Em đủ điều kiện BHXH và sinh một con, được nghỉ bao nhiêu tháng?", "mother"),
    ("Vợ tôi sinh đôi và được nghỉ mấy tháng?", "mother"),
    ("Vợ tôi sinh đôi, tôi được nghỉ mấy ngày?", "father"),
    ("Vợ của tôi sinh đôi. Tôi đang đóng BHXH, được nghỉ mấy ngày?", "father"),
    ("Lao động nam và lao động nữ được nghỉ sinh bao nhiêu ngày?", "ambiguous"),
    ("Sinh đôi thì được nghỉ bao nhiêu ngày?", "unknown"),
])
def test_parent_recognition_handles_facts_between_subject_and_birth(query, expected):
    assert birth_leave_subject(query) == expected


@pytest.mark.local_data
def test_maternity_leave_without_insurance_keyword_is_still_in_scope(builder):
    q = "Tôi sinh một con ngày 15/05/2025. Tổng thời gian nghỉ trước và sau sinh là mấy tháng?"
    assert QueryRouter().route(q).strategy != "out_of_scope"
    result = birth_leave_duration(q, builder)
    assert result and result.topic and "6 tháng" in result.topic.guide


def test_amount_of_leave_word_order_cannot_bypass_missing_date_gate(builder):
    result = birth_leave_duration("Tôi sinh con thứ hai năm 2026. Cần chốt chính xác số tháng nghỉ thai sản.", builder)
    assert result and result.clarification and result.topic is None


@pytest.mark.local_data
def test_confirming_wrong_first_birth_duration_gets_direct_negative(builder):
    q = "Tôi sinh con đầu tiên, chỉ một em bé ngày 01/08/2026. Có mặc nhiên được 7 tháng nghỉ thai sản không?"
    result = birth_leave_duration(q, builder)
    assert result and result.topic and result.topic.guide.startswith("Không.")
    assert "6 tháng" in result.topic.guide


@pytest.mark.parametrize("negation", ["không làm thêm", "không tăng ca", "không phải làm thêm", "không phải là làm thêm", "không hề làm thêm"])
def test_explicitly_negated_overtime_keeps_regular_night_rate(negation):
    q = f"Lương giờ 40.000 đồng, làm 5 giờ ban đêm bình thường, {negation}. Tính số tiền cho tôi."
    result = BenefitCalculator.extract_and_calculate(q)
    assert result and result.benefit_type == "NIGHT_WAGE" and result.total_amount == 260000
    assert result.variables["night_premium"] == 60000


@pytest.mark.parametrize("fact,expected", [("có", 252000), ("đã", 252000), ("không", 240000)])
def test_daytime_overtime_conjunction_is_an_input_not_a_second_issue(fact, expected):
    q = f"Tôi làm thêm 2 giờ ban đêm ngày làm việc bình thường và {fact} làm thêm ban ngày. Lương giờ 60.000 đồng. Tính tiền."
    result = BenefitCalculator.extract_and_calculate(q)
    assert result and result.total_amount == expected
    topic = calculation_topic(result, q)
    assert topic and "30%" in topic.guide


def test_real_mixed_dispute_is_not_swallowed_by_daytime_fact_exception():
    q = "Tôi làm thêm 2 giờ ban đêm ngày thường và có làm thêm ban ngày, lương giờ 60.000 đồng. Tính tiền và công ty có quyền sa thải tôi không?"
    result = BenefitCalculator.extract_and_calculate(q)
    assert result and calculation_topic(result, q) is None


@pytest.mark.local_data
@pytest.mark.parametrize("day_type,point,total", [("normal", "b1", 240000), ("weekly_off", "b2", 324000), ("holiday", "b3", 468000)])
def test_night_overtime_keeps_the_exact_subpoint(builder, day_type, point, total):
    from rag.labor_calculations import calculate_overtime_wage

    result = calculate_overtime_wage(60000, 2, day_type, is_night=True, daytime_overtime=False)
    topic = calculation_topic(result, "Tính tiền làm thêm ban đêm")
    assert result.total_amount == total and topic
    assert topic.exact_chunk_ids == (f"ND_145_2020#d57-k1-{point}",)
    context = complete_topic_context(builder, topic, "Tính tiền làm thêm ban đêm")
    assert context and topic.exact_chunk_ids[0] in context.available_chunk_ids


def test_monthly_salary_is_not_used_as_hourly_rate_with_precise_calculation_request():
    result = BenefitCalculator.extract_and_calculate("Lương tháng 9 triệu, làm 5 giờ ban đêm bình thường. Hãy tính chính xác tiền, chưa biết số giờ chuẩn.")
    assert result and result.needs_clarification
    assert "hourly_salary" in result.missing_fields and result.total_amount == 0


@pytest.mark.parametrize("wording", ["Tổng tiền 5 giờ này và phần cộng thêm ban đêm là bao nhiêu?",
                                      "Tổng lương ca này?", "Tính giúp số tiền được trả."])
def test_numeric_regular_night_request_does_not_require_overtime_words(wording):
    query = "Lương giờ thực trả của tôi là 42.000 đồng. Tôi làm 5 giờ ban đêm trong giờ làm bình thường, không làm thêm. " + wording
    result = BenefitCalculator.extract_and_calculate(query)
    assert result and result.total_amount == 273000 and result.variables["night_premium"] == 63000
    assert calculation_topic(result, query) is not None


@pytest.mark.parametrize("query", [
    "Chủ nhà giữ tiền đặt cọc phòng sau khi hết hợp đồng thuê. Có được không?",
    "Công ty tôi thuê nhà nhưng chủ nhà không trả tiền đặt cọc, kiện ở đâu?",
    "Con mèo nhà tôi sinh đôi, được nghỉ mấy tháng?",
])
def test_similar_words_do_not_make_rent_or_pet_questions_labor_law(query):
    assert QueryRouter().route(query).strategy == "out_of_scope"


def test_employer_housing_payroll_question_remains_in_scope():
    q = "Công ty thuê phòng cho công nhân rồi tự khấu trừ tiền lương của người lao động có được không?"
    assert QueryRouter().route(q).strategy != "out_of_scope"


@pytest.mark.local_data
@pytest.mark.parametrize("date,doc,article", [("01/10/2025", "ND_12_2022", 17), ("01/10/2026", "ND_283_2026", 23)])
def test_penalty_range_cites_the_exact_point_used_in_arithmetic(builder, date, doc, article):
    query = f"Công ty trả thiếu lương 12 lao động ngày {date}, hành vi đã kết thúc, bị phạt bao nhiêu?"
    result = wage_penalty(query, builder)
    assert result and result.topic
    exact = f"{doc}#d{article}-k2-b"
    assert exact in result.topic.exact_chunk_ids
    context = complete_topic_context(builder, result.topic, query)
    assert context and exact in {b.chunk_id for b in context.evidence_blocks}


@pytest.mark.parametrize("conclusion,contradiction", [
    ("Không. Doanh nghiệp không có quyền giữ bản chính bằng đại học.", False),
    ("Doanh nghiệp có quyền giữ bản chính bằng đại học.", True),
])
@pytest.mark.parametrize("style", ["bullet", "heading"])
def test_constraint_audit_separates_quoted_premise_label_from_actual_claim(conclusion, contradiction, style):
    issue = "Nhân sự nói doanh nghiệp có quyền giữ bản chính bằng đại học. Đúng không?"
    finding = LegalFinding(issue=issue, finding=conclusion, evidence_ids=["E1"])
    rendered = f"- **{issue}**: {conclusion}" if style == "bullet" else f"### {issue}\n{conclusion}"
    response = ValidatedResponse(raw_answer=conclusion, final_answer=f"{conclusion}\n\n{rendered}",
                                 legal_findings=[finding], cited_chunk_ids=[], rejected_chunk_ids=[], formatted_citations="")
    check = next(c for c in CHECKS if c.check_id == "PROHIBITED_ID_DEPOSIT_RETENTION")
    fired = FiredCheck(check, by_query=True)
    claims = VietLaborRAGChain._constraint_claims(response)
    assert (bool(StatutoryConstraintEngine.contradicted([fired], claims))) is contradiction


@pytest.mark.local_data
@pytest.mark.parametrize("false_premise,expected_no", [
    ("Nhân sự nói doanh nghiệp có quyền giữ bản chính bằng đại học. Khẳng định đó đúng không?", True),
    ("Doanh nghiệp không có quyền giữ bản chính bằng đại học. Khẳng định đó đúng không?", False),
    ("Người lao động có quyền đòi lại bản chính bằng đại học. Khẳng định đó đúng không?", False),
])
def test_full_validator_keeps_metadata_out_of_entailment_and_denies_only_false_claims(builder, false_premise, expected_no):
    ids = ["VBHN_18_2026#d17-k1", "VBHN_18_2026#d17-k2"]
    registry = {cid: builder._get_chunk_by_id(cid) for cid in ids}
    response = OutputValidator().validate_and_format(
        LegalAnswer(answer="Theo Điều 17, người sử dụng lao động không được giữ bản chính.", cited_chunk_ids=ids,
                    findings=[LegalFinding(issue_id="issue_1", issue=false_premise,
                                           finding="Theo Điều 17, không được giữ bản chính.", supporting_chunk_ids=ids)]),
        set(ids), registry, issue_evidence_map={"issue_1": ids}, query_text=false_premise,
        case_analysis={"facts": [], "issue_profiles": [{"issue_id": "issue_1", "legal_events": ["EMPLOYER_PROHIBITED_ACTS"]}]},
    )
    assert response.is_fully_grounded, response.abstain_reason
    assert response.legal_findings[0].finding.startswith("Không.") is expected_no


@pytest.mark.local_data
def test_model_written_issue_label_cannot_authorize_its_own_invented_money(builder):
    cid = "VBHN_18_2026#d17-k1"
    response = OutputValidator().validate_and_format(
        LegalAnswer(answer="Được nhận 100 triệu đồng.", cited_chunk_ids=[cid],
                    findings=[LegalFinding(issue="Quyền nhận 100 triệu đồng", finding="Được nhận 100 triệu đồng.", supporting_chunk_ids=[cid])]),
        {cid}, {cid: builder._get_chunk_by_id(cid)}, query_text="Công ty giữ bằng đại học của tôi thì xử lý thế nào?",
    )
    assert not response.is_fully_grounded
    assert response.abstain_reason and "100.000.000" in response.abstain_reason


@pytest.mark.parametrize("remedy_points,documents,money", [
    ([], False, False), (["d"], True, False), (["đ"], False, True), (["d", "đ"], True, True),
])
def test_document_and_deposit_remedies_require_their_own_exact_points(remedy_points, documents, money):
    finding = LegalFinding(issue_id="issue_1", issue="Giữ bản chính và đặt cọc", finding="Cần trả lại.")
    owned = ["VBHN_18_2026#d17-k1", "VBHN_18_2026#d17-k2", "ND_283_2026#d15-k3"]
    owned.extend(f"ND_283_2026#d15-k3-{p}" for p in remedy_points)
    OutputValidator._apply_deterministic_case_guards(
        [finding], {"issue_profiles": [{"issue_id": "issue_1", "legal_events": ["EMPLOYER_PROHIBITED_ACTS"]}]},
        {"issue_1": owned},
    )
    assert ("buộc trả lại bản chính" in finding.finding) is documents
    assert ("khoản tiền lãi" in finding.finding) is money
    assert ("điểm d khoản 3" in finding.finding) is documents
    assert ("điểm đ khoản 3" in finding.finding) is money


def test_deposit_ban_alone_does_not_authorize_document_retention_conclusions():
    finding = LegalFinding(issue_id="issue_1", issue="Doanh nghiệp có quyền giữ bản chính. Khẳng định đó đúng không?")
    OutputValidator._apply_deterministic_case_guards(
        [finding], {"issue_profiles": [{"issue_id": "issue_1", "legal_events": ["EMPLOYER_PROHIBITED_ACTS"]}]},
        {"issue_1": ["VBHN_18_2026#d17-k2", "ND_283_2026#d15-k3-đ"]},
    )
    assert not finding.finding.startswith("Không.")
    assert "bản chính" not in finding.finding and "khoản tiền lãi" in finding.finding


def test_permission_only_does_not_acquire_penalties_from_search_results():
    finding = LegalFinding(issue_id="issue_1", issue="Công ty có quyền giữ giấy tờ tùy thân không?")
    source = "VBHN_18_2026#d17-k1"
    profile = {"issue_id": "issue_1", "intent": "SUBSTANTIVE_RULE", "legal_events": ["EMPLOYER_PROHIBITED_ACTS"]}
    OutputValidator._apply_deterministic_case_guards([finding], {"issue_profiles": [profile]},
        {"issue_1": [source, "VBHN_18_2026#d17-k2", "ND_283_2026#d15-k2", "ND_283_2026#d15-k2-a", "ND_283_2026#d15-k3-d"]})
    assert finding.supporting_chunk_ids == [source]
    assert "tiền phạt" not in finding.finding and "đặt cọc" not in finding.finding


def test_uncertain_birth_date_never_calls_model_to_invent_number_of_days():
    def forbidden(*args, **kwargs):
        pytest.fail("Missing birth date must be clarified before retrieval or generation")
    chain = VietLaborRAGChain(hybrid_retriever=SimpleNamespace(retrieve=forbidden, bm25_retriever=SimpleNamespace()),
                             llm_manager=SimpleNamespace(get_llm=forbidden))
    result = chain.run("Tôi sinh con thứ hai năm 2026, chưa nhớ trước hay sau tháng 7. Hãy chốt số tháng nghỉ thai sản.", update_memory=False)
    assert result.validated_response.needs_clarification
