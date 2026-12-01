# -*- coding: utf-8 -*-
"""Comprehensive regression tests for anti-hallucination and anti-skew guarantees."""
from __future__ import annotations

from datetime import date

import pytest

from rag.birth_leave_intent import birth_leave_subject
from rag.calculation_grounding import calculation_topic
from rag.citation_integrity import supported_units, unsupported_provisions
from rag.context_builder import ContextBuilder
from rag.labor_calculations import calculate_historical_minimum_wage
from rag.legal_calculator import BenefitCalculator
from rag.legal_issue_parser import LegalIssueParser
from rag.material_premise_gate import MaterialPremiseGate
from rag.maternity_duration import birth_leave_duration
from rag.output_validator import check_entailment_and_numbers
from rag.penalty_lookup import assess_penalty
from rag.probation_duration import probation_duration
from rag.probation_facts import is_contract_under_one_month
from rag.statutory_constraints import CHECKS, FiredCheck, StatutoryConstraintEngine
from rag.statutory_lookup import complete_topic_context


@pytest.fixture(scope="module")
def builder() -> ContextBuilder:
    return ContextBuilder()


@pytest.mark.local_data
def test_verbatim_cross_references_are_supported_while_invented_clauses_are_rejected(builder: ContextBuilder) -> None:
    d20_c = builder._get_chunk_by_id("VBHN_18_2026#d20-k2-c")
    assert d20_c is not None
    units = supported_units([d20_c])
    assert ("BLLD", "149", "1", "") in units
    assert ("BLLD", "151", "2", "") in units
    assert ("BLLD", "177", "4", "") in units

    faithful_answer = (
        "Theo điểm c khoản 2 Điều 20 Bộ luật Lao động, hợp đồng xác định thời hạn chỉ được ký thêm 01 lần, "
        "trừ hợp đồng với người được thuê làm giám đốc trong doanh nghiệp có vốn nhà nước và trường hợp tại "
        "khoản 1 Điều 149, khoản 2 Điều 151 và khoản 4 Điều 177 Bộ luật Lao động."
    )
    assert unsupported_provisions(faithful_answer, [d20_c]) == []

    hallucinated_answer = faithful_answer + " Ngoài ra còn áp dụng khoản 3 Điều 149 Bộ luật Lao động."
    rejected = unsupported_provisions(hallucinated_answer, [d20_c])
    assert any("khoản 3 Điều 149" in r for r in rejected)


@pytest.mark.local_data
def test_same_article_point_cross_references_are_supported(builder: ContextBuilder) -> None:
    d36_k3 = builder._get_chunk_by_id("VBHN_18_2026#d36-k3")
    assert d36_k3 is not None
    units = supported_units([d36_k3])
    assert ("BLLD", "36", "1", "d") in units
    assert ("BLLD", "36", "1", "e") in units


def test_elderly_constraint_does_not_false_fire_on_general_d20_rule() -> None:
    check = next(c for c in CHECKS if c.check_id == "ELDERLY_MULTIPLE_FIXED_TERM")
    fired = FiredCheck(check=check, by_query=True)
    valid_claim = (
        "Hợp đồng lao động xác định thời hạn chỉ được ký thêm 01 lần, trừ trường hợp người lao động cao tuổi "
        "được giao kết nhiều lần hợp đồng lao động xác định thời hạn theo khoản 1 Điều 149."
    )
    assert StatutoryConstraintEngine.contradicted([fired], valid_claim) == []

    bad_claim = "Người lao động cao tuổi cũng chỉ được ký thêm 01 lần hợp đồng xác định thời hạn."
    assert len(StatutoryConstraintEngine.contradicted([fired], bad_claim)) == 1


@pytest.mark.local_data
def test_ungrounded_statutory_deadline_fabrication_is_caught(builder: ContextBuilder) -> None:
    d48_k1 = builder._get_chunk_by_id("VBHN_18_2026#d48-k1")
    d48_k3 = builder._get_chunk_by_id("VBHN_18_2026#d48-k3-a")
    assert d48_k1 and d48_k3
    ev = [d48_k1["content"], d48_k3["content"]]

    # Hallucinated 15-day deadline (classic parametric memory error) must be caught
    err_bad, _ = check_entailment_and_numbers(
        "Doanh nghiệp phải hoàn tất xác nhận BHXH và trả lại giấy tờ trong thời hạn 15 ngày kể từ ngày chấm dứt hợp đồng.",
        ev,
        ["Người lao động nghỉ việc thì doanh nghiệp trả lại giấy tờ trong thời hạn nào?"],
    )
    assert err_bad is not None and "15 ngày" in err_bad

    # The source contains both numbers but attaches them only to payment.
    err_records, _ = check_entailment_and_numbers(
        "Trong thời hạn 14 ngày làm việc kể từ ngày chấm dứt hợp đồng lao động (trường hợp đặc biệt kéo dài nhưng không quá 30 ngày), "
        "doanh nghiệp phải hoàn thành thủ tục xác nhận thời gian đóng BHXH và trả lại bản chính giấy tờ.",
        ev,
        ["Người lao động nghỉ việc thì doanh nghiệp trả lại giấy tờ trong thời hạn nào?"],
    )
    assert err_records and "giấy tờ" in err_records
    correct, _ = check_entailment_and_numbers(
        "Hai bên phải thanh toán trong thời hạn 14 ngày làm việc kể từ ngày chấm dứt hợp đồng. "
        "Công ty cũng phải xác nhận thời gian đóng BHXH và trả lại giấy tờ đã giữ.", ev, [])
    assert correct is None
    wrong, _ = check_entailment_and_numbers("Công ty phải chốt sổ trong 14 ngày làm việc.", ev, [])
    assert wrong and "giấy tờ" in wrong


@pytest.mark.local_data
@pytest.mark.parametrize("claim,verified", [
    ("Theo luật, công ty phải thanh toán trong thời hạn 14 tháng.", False),
    ("Công ty phải thanh toán trong thời hạn 14 ngày kể từ khi chấm dứt hợp đồng.", False),
    ("Công ty phải thanh toán trong thời hạn 15 ngày làm việc.", False),
    ("Công ty phải thanh toán trong thời hạn 14 ngày làm việc.", True),
    ("Công ty phải thanh toán trong thời hạn mười bốn ngày làm việc.", True),
    ("Công ty phải thanh toán trong thời hạn mười sáu ngày làm việc.", False),
    ("Công ty phải thanh toán trong thời hạn hai mươi mốt ngày.", False),
    ("Thông thường, hai bên phải thanh toán trong thời hạn 30 ngày kể từ ngày chấm dứt hợp đồng lao động.", False),
    ("Thời hạn thanh toán thông thường là 30 ngày sau khi nghỉ việc.", False),
    ("Công ty phải thanh toán trong 14 ngày làm việc sau khi chấm dứt hợp đồng lao động.", True),
    ("Nếu có thiên tai, thời hạn thanh toán khi chấm dứt hợp đồng có thể kéo dài nhưng không được quá 30 ngày.", True),
    ("Nếu có thiên tai, thời hạn thanh toán khi chấm dứt hợp đồng có thể kéo dài nhưng không được quá 14 ngày làm việc.", False),
    ("Theo thỏa thuận bạn nêu, công ty cam kết trả trong thời hạn 5 ngày.", True),
])
def test_settlement_deadline_keeps_its_statutory_unit(builder, claim, verified):
    source = builder._get_chunk_by_id("VBHN_18_2026#d48-k1")["content"]
    reason, _ = check_entailment_and_numbers(claim, [source], ["Tôi nghe nói là 15 ngày làm việc, hợp đồng ghi 5 ngày."])
    assert (reason is None) == verified


@pytest.mark.local_data
def test_maximum_duration_keeps_calendar_and_working_days_distinct(builder):
    source = builder._get_chunk_by_id("VBHN_18_2026#d70-k1")["content"]
    line = "Thời gian bắt đầu thương lượng tập thể sau khi nhận yêu cầu tối đa là 30 ngày"
    assert check_entailment_and_numbers(line + ".", [source], [])[0] is None
    assert check_entailment_and_numbers(line + " làm việc.", [source], [])[0]


@pytest.mark.local_data
@pytest.mark.parametrize("claim,valid", [
    ("Tỷ lệ đồng ý tối thiểu của người lao động để ký kết thỏa ước là 50%.", False),
    ("Chỉ cần 50% người lao động tán thành để ký thỏa ước.", False),
    ("Tỷ lệ đồng ý phải không thấp hơn 50%.", False),
    ("Thỏa ước phải có trên 50% người lao động tán thành.", True),
    ("Nếu đúng 50% tán thành thì chưa đủ để ký thỏa ước.", True),
    ("Tỷ lệ đồng ý tối thiểu để ký thỏa ước không phải là 50%.", True),
])
def test_voting_threshold_preserves_the_strict_inequality(builder, claim, valid):
    evidence = builder._get_chunk_by_id("VBHN_18_2026#d76-k1")["content"]
    assert (check_entailment_and_numbers(claim, [evidence], [])[0] is None) == valid


@pytest.mark.local_data
def test_strike_vote_cannot_be_declared_valid_at_exactly_half(builder):
    evidence = builder._get_chunk_by_id("VBHN_18_2026#d202-k1")["content"]
    assert check_entailment_and_numbers("Chỉ cần 50% số người được lấy ý kiến đồng ý để quyết định đình công.", [evidence], [])[0]


@pytest.mark.local_data
def test_d37_misclaimed_as_no_notice_termination_is_caught(builder: ContextBuilder) -> None:
    d37_k1 = builder._get_chunk_by_id("VBHN_18_2026#d37-k1")
    assert d37_k1 is not None
    err, _ = check_entailment_and_numbers(
        "Người sử dụng lao động không cần báo trước trong trường hợp người lao động ốm đau đang điều trị theo khoản 1 Điều 37.",
        [f"Điều 37 {d37_k1['content']}"],
        [],
    )
    assert err is not None and "Điều 37" in err


@pytest.mark.local_data
def test_context_builder_expands_intra_document_cross_references(builder: ContextBuilder) -> None:
    d20_c = builder._get_chunk_by_id("VBHN_18_2026#d20-k2-c")
    d36_k3 = builder._get_chunk_by_id("VBHN_18_2026#d36-k3")
    assert d20_c and d36_k3

    ctx_20 = builder.build_context([d20_c], query="điểm c khoản 2 Điều 20 có ngoại lệ nào?")
    assert {"VBHN_18_2026#d149-k1", "VBHN_18_2026#d151-k2", "VBHN_18_2026#d177-k4"} <= ctx_20.available_chunk_ids

    ctx_36 = builder.build_context([d36_k3], query="người sử dụng lao động đơn phương không cần báo trước trường hợp nào?")
    assert {"VBHN_18_2026#d36-k1-d", "VBHN_18_2026#d36-k1-e", "VBHN_18_2026#d31"} <= ctx_36.available_chunk_ids


@pytest.mark.local_data
def test_short_contract_under_one_month_probation_prohibition(builder: ContextBuilder) -> None:
    q = "Hợp đồng lao động có thời hạn 3 tuần vẫn được thỏa thuận thử việc 6 ngày làm việc đúng không?"
    assert is_contract_under_one_month(q) is True
    assert is_contract_under_one_month("Hợp đồng thử việc 6 ngày làm việc") is False

    # Premise gate must NOT demand job qualification on < 1 month contracts
    issue = LegalIssueParser().parse(q, issue_id="ISSUE_1")
    gate_res = MaterialPremiseGate().evaluate(issue)
    assert not gate_res.needs_clarification

    # Simple duration lookup yields to full pipeline, where Điều 24(3) is bridged and enforced
    assert probation_duration(q, builder) is None
    plan = StatutoryConstraintEngine().plan(q)
    assert any(f.check.check_id == "SHORT_CONTRACT_NO_PROBATION" for f in plan.fired)
    d25 = builder._get_chunk_by_id("VBHN_18_2026#d25-k4")
    assert d25 is not None
    ctx = builder.build_context([d25], query=q)
    assert "VBHN_18_2026#d24-k3" in ctx.available_chunk_ids


@pytest.mark.local_data
def test_dual_parent_birth_leave_duration_answers_both_without_breaking_ambiguous(builder: ContextBuilder) -> None:
    assert birth_leave_subject("Lao động nam và lao động nữ được nghỉ sinh bao nhiêu ngày?") == "ambiguous"
    q_both = (
        "Tháng 8/2026, hai vợ chồng cùng đang tham gia BHXH bắt buộc sinh con thứ hai (sinh thường một con) "
        "thì người mẹ được nghỉ thai sản mấy tháng và người chồng được nghỉ hưởng chế độ thai sản mấy ngày làm việc?"
    )
    assert birth_leave_subject(q_both) == "both"
    res = birth_leave_duration(q_both, builder)
    assert res is not None and res.topic is not None and not res.clarification
    assert "7 tháng" in res.topic.guide and "6 tháng" in res.topic.guide
    assert "10 ngày làm việc" in res.topic.guide
    ctx = complete_topic_context(builder, res.topic, q_both)
    assert ctx is not None
    assert {"VBHN_18_2026#d139-k1", "VBHN_58_2025#d53-k2", "VBHN_58_2025#d53-k2-c", "ND_168_2026#d2-k1"} <= ctx.available_chunk_ids


def test_historical_minimum_wage_includes_both_monthly_and_hourly_rates() -> None:
    res = calculate_historical_minimum_wage("I", unit="hour", paid_wage=None, reference_date=date(2025, 12, 31))
    assert "4.960.000" in res.explanation and "23.800" in res.explanation
    q = "Ngày 31/12/2025, mức lương tối thiểu tháng và mức lương tối thiểu giờ tại vùng I là bao nhiêu?"
    topic = calculation_topic(res, q)
    assert topic is not None
    assert "4.960.000 đồng/tháng" in topic.guide and "23.800 đồng/giờ" in topic.guide


def test_daytime_overtime_word_order_stays_in_deterministic_calculator() -> None:
    q = (
        "Tiền lương giờ thực trả là 60.000 đồng/giờ, làm thêm 2 giờ vào ban đêm của ngày làm việc bình thường "
        "và trước đó trong ban ngày KHÔNG làm thêm giờ thì được trả ít nhất bao nhiêu tiền?"
    )
    calc = BenefitCalculator.extract_and_calculate(q)
    assert calc is not None and calc.total_amount == 240_000
    topic = calculation_topic(calc, q)
    assert topic is not None
    assert "ND_145_2020#d57-k1-b1" in topic.exact_chunk_ids


@pytest.mark.local_data
def test_compound_substantive_and_penalty_queries_include_blld_basis(builder: ContextBuilder) -> None:
    q_doc = (
        "Hiện nay (tháng 11/2026), doanh nghiệp đang giữ bản chính bằng tốt nghiệp đại học của người lao động "
        "để ràng buộc làm việc thì có vi phạm điều cấm của Bộ luật Lao động không và mức phạt tiền đối với tổ chức là bao nhiêu?"
    )
    res_doc = assess_penalty(q_doc, builder, today=date(2026, 11, 15))
    assert res_doc and res_doc.topic
    assert "VBHN_18_2026#d17-k1" in res_doc.topic.exact_chunk_ids
    assert (res_doc.minimum, res_doc.maximum) == (40_000_000, 50_000_000)

    q_wage = (
        "Ngày 18/10/2026, một công ty cổ phần chậm trả lương 20 ngày cho 15 nhân viên (hành vi đã kết thúc). "
        "Ngoài việc có phải trả thêm tiền lãi chậm trả lương theo Bộ luật Lao động hay không, công ty bị phạt hành chính khung bao nhiêu tiền?"
    )
    res_wage = assess_penalty(q_wage, builder, today=date(2026, 11, 15))
    assert res_wage and res_wage.topic
    assert "VBHN_18_2026#d97-k4" in res_wage.topic.exact_chunk_ids
    assert (res_wage.minimum, res_wage.maximum) == (20_000_000, 40_000_000)
def test_suggested_threshold_cannot_become_an_exclusive_statutory_minimum():
    evidence = ["Hợp đồng xác định thời hạn có thời hạn từ đủ 01 tháng trở lên."]
    claim = "Chỉ hợp đồng từ 3 tháng trở lên mới phải đóng BHXH."
    assert check_entailment_and_numbers(claim, evidence, [claim])[0]
    assert check_entailment_and_numbers(claim.replace("3", "một"), evidence, [])[0] is None
    assert check_entailment_and_numbers("Không phải chỉ hợp đồng từ 3 tháng trở lên mới phải đóng.", evidence, [])[0] is None
    assert check_entailment_and_numbers("Bạn đã ký hợp đồng 3 tháng.", evidence, [claim])[0] is None
@pytest.mark.local_data
def test_mixed_statutory_reference_list_keeps_the_owner_of_each_point(builder):
    point = builder._get_chunk_by_id("VBHN_18_2026#d63-k2-c")
    units = supported_units([point])
    assert ("BLLD", "36", "1", "a") in units
    assert ("BLLD", "118", "", "") in units
    assert ("BLLD", "128", "1", "") in units
    assert not unsupported_provisions("Điểm a khoản 1 Điều 36 Bộ luật Lao động.", [point])
    assert unsupported_provisions("Điểm a khoản 1 Điều 118 Bộ luật Lao động.", [point])
    assert unsupported_provisions("Điểm b khoản 1 Điều 36 Bộ luật Lao động.", [point])
