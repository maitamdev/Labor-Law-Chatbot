# -*- coding: utf-8 -*-
"""Comprehensive regression tests for RAG parser, router, decomposer, follow-up, premise gate, and calculators."""
from __future__ import annotations

import pytest

from rag.calculation_grounding import calculation_topic
from rag.calculation_inputs import (
    hourly_salary,
    overtime_hours,
    parse_daytime_overtime,
    parse_is_night_overtime,
    parse_minimum_wage_region,
    parse_overtime_day_type,
)
from rag.context_builder import ContextBuilder
from rag.followup_rewriter import looks_like_followup
from rag.issue_decomposer import IssueDecomposer
from rag.labor_calculations import (
    REGIONAL_MINIMUM_WAGE_2026,
    calculate_minimum_wage_comparison,
    calculate_overtime_wage,
)
from rag.legal_calculator import BenefitCalculator
from rag.legal_issue_parser import LegalIssueParser, detect_legal_events
from rag.material_premise_gate import MaterialPremiseGate
from rag.query_router import QueryRouter
from rag.statutory_lookup import complete_topic_context


# ---------------------------------------------------------------------------
# 1. IssueDecomposer fixes (S061, S076, S027, S092 Turn 2, Persona Propagation)
# ---------------------------------------------------------------------------
class TestIssueDecomposerFixes:
    def test_narrative_vua_di_hoc_vua_lam_them_not_split_into_vocational_training(self):
        decomposer = IssueDecomposer()
        query = (
            "Vì hoàn cảnh gia đình khó khăn nên em M vừa đi học vừa xin đi làm thêm phụ giúp gia đình. "
            "Em M hiện chưa đến 15 tuổi. Hỏi cơ sở kinh doanh có được nhận em M vào làm việc "
            "và bố trí em làm thêm giờ không?"
        )
        issues = decomposer.decompose(query)
        assert all("61" not in iss.retrieval_query for iss in issues)
        for iss in issues:
            assert "UNDER_15_WORKER" in iss.legal_events
            assert "MINOR_WORKER" in iss.legal_events
            assert "OVERTIME_CONSENT" not in iss.required_evidence_roles
            assert "OVERTIME_LIMIT" not in iss.required_evidence_roles
            assert "15 tuổi" in iss.raw_issue_text or "15 tuổi" in iss.retrieval_query
            assert "Điều 145" in iss.retrieval_query and "Điều 146" in iss.retrieval_query

    def test_persona_propagation_across_compound_issues_for_under_15_worker(self):
        decomposer = IssueDecomposer()
        query = (
            "Cháu K 14 tuổi xin vào phụ việc nhẹ tại tiệm bánh. "
            "Câu hỏi: 1. Tiệm bánh giao kết hợp đồng lao động như thế nào? "
            "2. Tiệm bánh có được yêu cầu cháu làm thêm giờ vào buổi tối không?"
        )
        issues = decomposer.decompose(query)
        assert len(issues) == 2
        for iss in issues:
            assert "14 tuổi" in iss.raw_issue_text or "15 tuổi" in iss.raw_issue_text
            assert "UNDER_15_WORKER" in iss.legal_events
            assert "Điều 145" in iss.retrieval_query and "Điều 146" in iss.retrieval_query

    def test_reported_speech_cho_rang_va_khong_tra_preserves_negation_and_does_not_split(self):
        decomposer = IssueDecomposer()
        query = (
            "Chị P làm giúp việc gia đình cho nhà bà T theo hợp đồng 12 tháng. "
            "Do bận việc quê nên chị P xin nghỉ việc và báo trước 15 ngày. "
            "Bà T không đồng ý, cho rằng chị P đã vi phạm thời hạn hợp đồng và không trả 01 tháng tiền lương. "
            "Hỏi bà T làm vậy có đúng quy định pháp luật không?"
        )
        issues = decomposer.decompose(query)
        assert len(issues) == 1
        iss = issues[0]
        assert "không trả 01 tháng tiền lương" in iss.raw_issue_text
        assert "DOMESTIC_WORKER" in iss.legal_events
        assert "EMPLOYEE_NOTICE_REQUIREMENT" not in iss.required_evidence_roles
        assert "WAGE_DEDUCTION_LIMIT" not in iss.required_evidence_roles
        assert "Điều 162" in iss.retrieval_query and "Điều 165" in iss.retrieval_query
        assert "89" in iss.retrieval_query

    def test_conjunction_split_preserves_khong_negation_on_genuine_two_part_question(self):
        decomposer = IssueDecomposer()
        query = (
            "Công ty đơn phương cho tôi nghỉ việc không báo trước có vi phạm pháp luật không "
            "và không trả tiền lương tháng cuối thì tôi khiếu nại ở đâu?"
        )
        issues = decomposer.decompose(query)
        assert len(issues) == 2
        assert "không trả tiền lương" in issues[1].raw_issue_text.lower()

    def test_multi_question_mark_splits_distinct_wage_definition_and_minimum_wage(self):
        decomposer = IssueDecomposer()
        query = "Tiền lương là gì? Đề nghị cho biết mức lương tối thiểu hiện nay được quy định như thế nào?"
        issues = decomposer.decompose(query)
        assert len(issues) == 2
        assert "MINIMUM_WAGE" not in issues[0].legal_events
        assert "Điều 90" in issues[0].retrieval_query
        assert "MINIMUM_WAGE" in issues[1].legal_events
        assert "293/2025" in issues[1].retrieval_query
        assert "Điều 91" in issues[1].retrieval_query

    def test_question_mark_with_trailing_declarative_fact_stays_single_issue(self):
        decomposer = IssueDecomposer()
        query = "Cũng 2 giờ đó nhưng làm thêm ban đêm ngày thường thì sao? Ban ngày hôm đó tôi không làm thêm."
        issues = decomposer.decompose(query)
        assert len(issues) == 1
        assert "ban ngày hôm đó tôi không làm thêm" in issues[0].raw_issue_text.lower()


# ---------------------------------------------------------------------------
# 2. LegalIssueParser, QueryRouter & MaterialPremiseGate fixes
#    (S060, S061, S064, S075/S076, S088, S089/S093, S100)
# ---------------------------------------------------------------------------
class TestParserRouterAndPremiseGateFixes:
    def test_minor_worker_comparators_and_tuoi_unit_preserved(self):
        parser = LegalIssueParser()
        issue = parser.parse("Người lao động chưa đến 15 tuổi có được làm thêm giờ hoặc làm việc ban đêm không?")
        assert "UNDER_15_WORKER" in issue.legal_events
        assert "MINOR_WORKER" in issue.legal_events
        assert "tuổi" in issue.units and 15 in issue.numbers
        assert issue.material_facts.get("worker_age_group") == "UNDER_15"
        assert issue.material_facts.get("worker_age_comparator") == "<15"
        comps = issue.material_facts.get("numeric_comparators", [])
        assert any(c["op"] == "<" and c["value"] == 15 for c in comps)

        issue_sym = parser.parse("Sử dụng lao động < 15 tuổi phải tuân thủ điều kiện gì?")
        assert "UNDER_15_WORKER" in issue_sym.legal_events
        assert issue_sym.material_facts.get("worker_age_comparator") == "<15"
        comps_sym = issue_sym.material_facts.get("numeric_comparators", [])
        assert any(c["op"] == "<" and c["value"] == 15 for c in comps_sym)

    def test_employee_child_age_does_not_trigger_minor_worker_regime(self):
        events = detect_legal_events(
            "Tôi là lao động nữ đang nuôi con dưới 12 tháng tuổi và có con nhỏ 3 tuổi thì có phải trực đêm không?"
        )
        assert "MATERNITY" in events
        assert "UNDER_15_WORKER" not in events
        assert "MINOR_WORKER" not in events

    def test_student_casual_part_time_job_is_not_classified_as_overtime(self):
        parser = LegalIssueParser()
        casual_q = "Học sinh 16 tuổi nhận việc làm thêm dịp Tết tại siêu thị thì giao kết hợp đồng thế nào?"
        issue = parser.parse(casual_q)
        assert "MINOR_WORKER" in issue.legal_events
        assert "OVERTIME" not in issue.legal_events
        assert issue.topic == "minor_worker"

        ot_q = "Người lao động 16 tuổi có được huy động làm thêm giờ trong công việc được phép không?"
        ot_issue = parser.parse(ot_q)
        assert "MINOR_WORKER" in ot_issue.legal_events
        assert "OVERTIME" in ot_issue.legal_events
        assert "minor_overtime" in ot_issue.qualifiers

    def test_elderly_worker_post_retirement_employment_routes_to_core_labor_d148_149(self):
        router = QueryRouter()
        parser = LegalIssueParser(router=router)
        q = (
            "Người lao động cao tuổi đã nghỉ hưu và đang hưởng lương hưu đi làm lại "
            "thì doanh nghiệp có được ký nhiều lần hợp đồng lao động xác định thời hạn không?"
        )
        route = router.route(q)
        assert route.domain == "CORE_LABOR"
        assert route.augmented_query is not None
        assert "Điều 148" in route.augmented_query and "Điều 149" in route.augmented_query

        parsed = parser.parse(q)
        assert "ELDERLY_WORKER" in parsed.legal_events
        assert "RETIREMENT" not in parsed.legal_events
        assert parsed.topic == "elderly_worker"

    def test_employer_unilateral_illness_termination_overrides_toi_ky_hop_dong_actor(self):
        router = QueryRouter()
        parser = LegalIssueParser(router=router)
        q = (
            "Tôi ký hợp đồng lao động 24 tháng, đã điều trị bệnh liên tục 7 tháng mà chưa hồi phục. "
            "Nếu công ty đơn phương vì đúng lý do này thì phải báo trước ít nhất bao nhiêu ngày?"
        )
        route = router.route(q)
        assert route.actor == "EMPLOYER"
        assert route.needs_clarification is False
        assert route.augmented_query is not None
        assert "Điều 36" in route.augmented_query
        assert "Điều 35" not in route.augmented_query

        parsed = parser.parse(q)
        assert parsed.actor == "EMPLOYER"
        assert "EMPLOYEE_NOTICE_REQUIREMENT" not in parsed.required_evidence_roles
        assert parsed.required_evidence_roles == []

    @pytest.mark.parametrize("duration_phrase", [
        "hợp đồng 8 tháng",
        "hợp đồng lao động 18 tháng",
        "hợp đồng 24 tháng",
        "hđlđ thời hạn 36 tháng",
        "hợp đồng 2 năm",
    ])
    def test_explicit_contract_durations_never_trigger_redundant_clarification(self, duration_phrase):
        router = QueryRouter()
        parser = LegalIssueParser(router=router)
        gate = MaterialPremiseGate()
        q = f"Tôi ký {duration_phrase}, nay tôi muốn nghỉ việc thì phải báo trước bao nhiêu ngày?"
        route = router.route(q)
        assert route.needs_clarification is False, q
        parsed = parser.parse(q)
        gate_res = gate.evaluate(parsed)
        assert gate_res.needs_clarification is False, q


# ---------------------------------------------------------------------------
# 3. Follow-up detection fixes (S091, S092, S093, S100)
# ---------------------------------------------------------------------------
class TestFollowupDetectionFixes:
    def test_pending_clarification_accepts_long_fact_answer_and_rejects_topic_switch_or_oos(self):
        long_answer = (
            "Hợp đồng lao động của tôi có thời hạn 8 tháng, công việc nhân viên kho bình thường "
            "tại chi nhánh công ty thương mại ở thành phố Cần Thơ."
        )
        assert len(long_answer.split()) >= 22
        assert looks_like_followup(long_answer, has_history=True, pending_clarification=True) is True

        topic_switch = "Câu hỏi khác: Người lao động kết hôn thì được nghỉ mấy ngày hưởng nguyên lương?"
        assert looks_like_followup(topic_switch, has_history=True, pending_clarification=True) is False

        oos_query = "Thủ tục chia thừa kế quyền sử dụng đất nông nghiệp thực hiện tại cơ quan nào?"
        assert looks_like_followup(oos_query, has_history=True, pending_clarification=True) is False

    @pytest.mark.parametrize("followup_q", [
        "Cũng 2 giờ đó nhưng làm thêm ban đêm ngày thường thì sao? Ban ngày hôm đó tôi không làm thêm.",
        "Cũng mức lương đó ở vùng III thì tính sao?",
        "Thế tính như thế nào?",
        "Ban ngày hôm đó tôi không làm thêm",
        "Hợp đồng của tôi 8 tháng",
    ])
    def test_inline_markers_and_fact_supplying_turns_detected(self, followup_q):
        assert looks_like_followup(followup_q, has_history=True, pending_clarification=False) is True

    def test_cung_cap_thong_tin_not_misclassified_as_cung_followup(self):
        q = "Người lao động có nghĩa vụ cung cấp thông tin gì cho người sử dụng lao động khi giao kết hợp đồng?"
        assert looks_like_followup(q, has_history=True, pending_clarification=False) is False


# ---------------------------------------------------------------------------
# 4. Calculator fixes (S082, S083, S085, S089, S092, S093)
# ---------------------------------------------------------------------------
class TestCalculatorFixes:
    def test_s082_uncertain_daytime_overtime_never_silently_outputs_single_210_percent(self):
        q = (
            "Lương giờ của tôi là 50.000 đồng. Tôi làm thêm 2 giờ từ 22h đến 24h vào ngày thường. "
            "Tôi chưa nói trước đó có làm thêm ban ngày không. Tính tiền đi."
        )
        assert hourly_salary(q) == 50_000
        assert parse_is_night_overtime(q) is True
        assert parse_daytime_overtime(q) is None

        direct = calculate_overtime_wage(50_000, 2, "normal", is_night=True, daytime_overtime=None)
        assert direct.needs_clarification is True and direct.variables["amount_no_day_ot"] == 200_000

        res = BenefitCalculator.extract_and_calculate(q)
        assert res is not None
        assert res.needs_clarification is True
        assert res.missing_fields == ["daytime_overtime"]
        assert res.total_amount == 0
        assert res.variables["amount_no_day_ot"] == 200_000
        assert res.variables["amount_with_day_ot"] == 210_000
        assert "200%" in res.explanation and "210%" in res.explanation

        topic = calculation_topic(res, q)
        assert topic is not None
        assert "200,000" in topic.guide and "210,000" in topic.guide

    def test_s083_monthly_salary_never_used_as_hourly_and_gives_formula_guidance(self):
        q = "Lương của tôi là 10 triệu/tháng, hôm qua làm thêm 3 giờ vào ngày thường thì tính tiền làm thêm như thế nào?"
        assert hourly_salary(q) is None
        res = BenefitCalculator.extract_and_calculate(q)
        assert res is not None
        assert res.needs_clarification is True
        assert res.missing_fields == ["hourly_salary"]
        assert res.total_amount == 0
        assert "Tiền lương giờ thực trả × 150% × 3 giờ" in res.formula_description
        assert "Tiền lương giờ thực trả × 150% × 3 giờ" in res.explanation

    def test_s085_scheduled_normal_sunday_with_wednesday_rest_day_uses_150_percent(self):
        q = (
            "Ngày nghỉ hằng tuần của tôi là thứ Tư. Chủ nhật là ngày làm việc bình thường 8 giờ, "
            "tôi làm thêm 2 giờ ban ngày chủ nhật. Lương giờ của tôi là 50.000 đồng, tính tiền làm thêm?"
        )
        assert parse_overtime_day_type(q) == "normal"
        assert overtime_hours(q) == 2.0
        res = BenefitCalculator.extract_and_calculate(q)
        assert res is not None
        assert res.needs_clarification is False
        assert res.variables["day_type"] == "normal"
        assert res.variables["multiplier"] == 1.5
        assert res.total_amount == 150_000

        # Scheduled Wednesday weekly rest day -> 200%
        q_wed = (
            "Ngày nghỉ hằng tuần của tôi là thứ Tư. Hôm thứ Tư tôi đi làm thêm 2 giờ ban ngày, "
            "lương giờ 50.000 đồng, tính tiền làm thêm?"
        )
        res_wed = BenefitCalculator.extract_and_calculate(q_wed)
        assert res_wed is not None and not res_wed.needs_clarification
        assert res_wed.total_amount == 200_000

    def test_s092_turn2_deictic_night_overtime_with_no_daytime_ot_gives_200_percent(self):
        q = "Cũng 2 giờ đó nhưng làm thêm ban đêm ngày thường thì sao? Ban ngày hôm đó tôi không làm thêm."
        assert overtime_hours(q) == 2.0
        assert parse_daytime_overtime(q) is False
        assert parse_is_night_overtime(q) is True
        assert parse_overtime_day_type(q) == "normal"

        res = BenefitCalculator.extract_and_calculate(q, {"hourly_salary": 50_000})
        assert res is not None
        assert res.needs_clarification is False
        assert res.variables["multiplier"] == 2.0
        assert res.total_amount == 200_000

    @pytest.mark.parametrize("region,expected_month,expected_hour", [
        ("I", 5_310_000, 25_500),
        ("II", 4_730_000, 22_700),
        ("III", 4_140_000, 20_000),
        ("IV", 3_700_000, 17_800),
    ])
    def test_s093_regional_minimum_wage_lookup_all_four_regions(self, region, expected_month, expected_hour):
        assert REGIONAL_MINIMUM_WAGE_2026[region] == {"month": expected_month, "hour": expected_hour}
        q = f"Mức lương tối thiểu tháng hiện nay ở vùng {region} là bao nhiêu?"
        res = BenefitCalculator.extract_and_calculate(q)
        assert res is not None
        assert res.benefit_type == "MINIMUM_WAGE"
        assert res.needs_clarification is False
        assert res.total_amount == expected_month
        assert res.variables["hourly_minimum"] == expected_hour

    @pytest.mark.local_data
    def test_s089_and_s093_minimum_wage_comparison_region_switch_and_grounding(self):
        # S089 pattern: long scenario (>130 chars) comparing paid wage against Region I floor
        q_comp = (
            "Hiện tại tháng 11/2026 tôi làm việc đủ giờ bình thường tại doanh nghiệp thuộc địa bàn vùng I, "
            "mức lương theo hợp đồng chỉ có 4.000.000 đồng/tháng. Có thấp hơn lương tối thiểu không?"
        )
        res_comp = BenefitCalculator.extract_and_calculate(q_comp)
        assert res_comp is not None
        assert res_comp.benefit_type == "MINIMUM_WAGE"
        assert res_comp.total_amount == 5_310_000
        assert res_comp.variables["is_below_minimum"] is True
        assert res_comp.variables["shortfall"] == 1_310_000
        assert "5.310.000" in res_comp.explanation

        topic = calculation_topic(res_comp, q_comp)
        assert topic is not None
        ctx = complete_topic_context(ContextBuilder(), topic)
        assert ctx is not None
        assert "ND_293_2025#d3-k1" in ctx.available_chunk_ids
        assert "VBHN_18_2026#d90-k1" in ctx.available_chunk_ids
        assert "VBHN_18_2026#d91-k1" in ctx.available_chunk_ids

        # Region switch with appended context suffix (Vùng I -> Vùng III)
        switched = "Còn mức lương tối thiểu tháng ở vùng III là bao nhiêu? (ngữ cảnh: vùng I)"
        assert parse_minimum_wage_region(switched) == "III"
        res_sw = BenefitCalculator.extract_and_calculate(switched)
        assert res_sw is not None and res_sw.total_amount == 4_140_000

        # Hourly comparison
        res_hr = calculate_minimum_wage_comparison("II", unit="hour", paid_wage=20_000)
        assert res_hr.variables["is_below_minimum"] is True
        assert res_hr.variables["shortfall"] == 2_700

    @pytest.mark.parametrize("question,monthly,hourly", [
        ("Mức lương tối thiểu tháng tại Vùng I là bao nhiêu?", True, False),
        ("Tháng 11/2026, lương tối thiểu vùng I theo giờ là bao nhiêu?", False, True),
        ("Vùng I có mức lương tối thiểu tháng và giờ là bao nhiêu?", True, True),
    ])
    def test_only_requested_minimum_rates_are_rendered_once(self, question, monthly, hourly):
        calc = BenefitCalculator.extract_and_calculate(question)
        topic = calculation_topic(calc, question)
        assert topic is not None and topic.guide.count("5.310.000") == int(monthly)
        assert topic.guide.count("25.500") == int(hourly)
        assert ("Mức tháng áp dụng" in topic.guide) is monthly
        assert ("Mức giờ áp dụng" in topic.guide) is hourly
