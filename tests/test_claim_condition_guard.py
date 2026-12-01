"""Unit and OutputValidator integration tests for claim-by-claim condition & grounding verification."""
from __future__ import annotations

import pytest

from rag.claim_condition_guard import (
    bound_or_clarify_claim,
    split_answer_claims,
    verify_answer_claims,
)
from rag.context_builder import ContextBuilder
from rag.output_validator import LegalAnswer, LegalFinding, OutputValidator


@pytest.mark.local_data
def test_paid_annual_leave_cannot_take_the_day_count_and_conditions_from_sickness_insurance():
    corpus = ContextBuilder()
    sickness = corpus._get_chunk_by_id("VBHN_58_2025#d43-k1")["content"]
    annual = corpus._get_chunk_by_id("VBHN_18_2026#d113-k1")["content"]
    claim = "Công nhân một năm được nghỉ 30 ngày phép nếu đã đóng bảo hiểm xã hội dưới 15 năm."
    for evidence in ([sickness], [annual, sickness]):
        assert any(issue.category == "cross_issue_citation" for issue in verify_answer_claims(claim, evidence))
    accurate = ("Khi làm đủ 12 tháng cho cùng công ty trong điều kiện bình thường, bạn được nghỉ 12 ngày phép. "
                "Nếu bạn đóng BHXH dưới 15 năm và làm việc trong điều kiện bình thường thì thời gian hưởng "
                "chế độ ốm đau tối đa là 30 ngày làm việc trong năm.")
    assert not verify_answer_claims(accurate, [annual, sickness])


def test_discipline_principles_answer_only_the_applicable_issue():
    from rag.discipline_rules import disciplinary_rule

    cases = [
        ("Một vi phạm có thể áp dụng nhiều hình thức kỷ luật không?", "chỉ được áp dụng một hình thức", {"d122-k2", "d122-k3"}),
        ("Khi xử lý kỷ luật ai phải chứng minh lỗi của người lao động?", "Công ty phải chứng minh", {"d122-k1-a"}),
        ("Công đoàn có phải tham gia cuộc họp xử lý kỷ luật không?", "Nếu bạn là thành viên", {"d122-k1-b"}),
        ("Thời hiệu xử lý kỷ luật với hành vi liên quan trực tiếp đến tài chính?", "12 tháng kể từ", {"d123-k1"}),
        ("Thời hiệu xử lý kỷ luật thông thường khi không liên quan đến tài sản là bao lâu?", "6 tháng kể từ", {"d123-k1"}),
    ]
    for question, phrase, refs in cases:
        t = disciplinary_rule(question)
        assert t and phrase in t.guide and set(t.exact_chunk_ids) == {f"VBHN_18_2026#{r}" for r in refs}


@pytest.mark.local_data
def test_legal_no_notice_resignation_does_not_imply_half_month_compensation():
    builder = ContextBuilder()
    exemption = builder._get_chunk_by_id("VBHN_18_2026#d35-k2")["content"]
    sanction = builder._get_chunk_by_id("VBHN_18_2026#d40-k2")["content"]
    bad = "Nếu đủ tuổi nghỉ hưu bạn không cần báo trước nhưng phải bồi thường nửa tháng tiền lương."
    for sources in ([exemption], [exemption, sanction]):
        assert any(i.category == "missing_condition" for i in verify_answer_claims(bad, sources))
    allowed = "Nếu nghỉ hợp pháp thì không cần báo trước và không phải bồi thường nửa tháng tiền lương."
    assert not verify_answer_claims(allowed, [exemption])
    conditional = "Nếu được miễn thì không cần báo trước. Nếu đơn phương chấm dứt trái pháp luật, bạn phải bồi thường nửa tháng tiền lương."
    assert not verify_answer_claims(conditional, [exemption, sanction])


@pytest.mark.local_data
def test_no_trial_agreement_can_waive_the_employers_duty_to_report_results():
    clause = ContextBuilder()._get_chunk_by_id("VBHN_18_2026#d27-k1")["content"]
    bad = "Người sử dụng lao động không cần thông báo kết quả thử việc cho người lao động vì đã ghi trong hợp đồng."
    assert any(p.category == "polarity_inversion" for p in verify_answer_claims(bad, [clause]))
    for claim in ("Công ty phải thông báo kết quả thử việc cho người lao động.",
                  "Điều này không có nghĩa là công ty không cần thông báo kết quả.",
                  "Công ty không phải thông báo kết quả thử việc bằng văn bản theo riêng điều khoản này."):
        assert not verify_answer_claims(claim, [clause])


def test_split_answer_claims_strips_headings_citations_and_footers():
    text = (
        "### Vấn đề 1: Quyền nghỉ việc\n\n"
        "- Người lao động có quyền đơn phương chấm dứt hợp đồng lao động nếu báo trước đủ thời hạn [E1].\n"
        "- Trường hợp bị ngược đãi thì không cần báo trước [E2].\n\n"
        "### Căn cứ pháp lý\n- Điều 35 Bộ luật Lao động"
    )
    claims = split_answer_claims(text)
    assert len(claims) == 2
    assert "[E1]" not in claims[0]
    assert "Căn cứ pháp lý" not in " ".join(claims)


def test_modal_escalation_detected_while_bounded_or_negated_passes():
    ev = [
        "1. Người lao động có thể nghỉ hưu ở tuổi cao hơn khi thỏa thuận với người sử dụng lao động tiếp tục làm việc."
    ]
    # Escalated "có thể / thỏa thuận" -> "chắc chắn / bắt buộc / đương nhiên"
    bad = verify_answer_claims(
        "Người lao động đương nhiên được tiếp tục làm việc và công ty bắt buộc phải gia hạn hợp đồng.",
        ev,
    )
    assert any(i.category == "modal_escalation" for i in bad)

    # Negated / bounded conclusion must NOT false-positive
    good = verify_answer_claims(
        "Người lao động không đương nhiên được tiếp tục làm việc mà có thể thỏa thuận với người sử dụng lao động.",
        ev,
    )
    assert good == []


def test_dropped_statutory_exception_detected_and_qualified_answer_passes():
    ev = [
        "1. Người lao động làm nghề nặng nhọc từ đủ 15 năm có thể nghỉ hưu ở tuổi thấp hơn không quá 05 tuổi, trừ trường hợp pháp luật có quy định khác."
    ]
    bad = verify_answer_claims(
        "Trong mọi trường hợp tuyệt đối không có ngoại lệ nào được giảm quá 05 tuổi khi nghỉ hưu sớm.",
        ev,
    )
    assert any(i.category == "dropped_exception" for i in bad)

    good = verify_answer_claims(
        "Người lao động có thể nghỉ hưu thấp hơn không quá 05 tuổi, trừ trường hợp pháp luật có quy định khác.",
        ev,
    )
    assert good == []


def test_bare_prohibition_cannot_erase_worker_consent():
    evidence = ["Sử dụng người lao động là người khuyết tật nặng làm thêm giờ, làm việc vào ban đêm, "
                "trừ trường hợp người lao động là người khuyết tật đồng ý."]
    forbidden = "Công ty không được phép bố trí người khuyết tật nặng làm thêm giờ"
    for assertion in (forbidden + ".", forbidden + ", kể cả khi họ đồng ý."):
        assert any(i.category == "dropped_exception" for i in verify_answer_claims(assertion, evidence))
    assert not verify_answer_claims(forbidden + " nếu họ chưa đồng ý.", evidence)
    assert not verify_answer_claims("Công ty không được ép người khuyết tật nặng làm thêm giờ.", evidence)


def test_missing_statutory_condition_requests_clarification():
    ev = [
        "1. Người lao động khi nghỉ việc có thời gian đóng bảo hiểm xã hội bắt buộc từ đủ 15 năm trở lên thì được hưởng lương hưu nếu đủ tuổi nghỉ hưu."
    ]
    bad = verify_answer_claims(
        "Người lao động cứ đủ tuổi là được hưởng lương hưu hằng tháng ngay mà không cần điều kiện đóng BHXH.",
        ev,
    )
    assert any(i.category == "missing_condition" and i.resolution == "request_clarification" for i in bad)
    msg = bound_or_clarify_claim(bad[0])
    assert "Chưa đủ dữ kiện" in msg

    good = verify_answer_claims(
        "Người lao động được hưởng lương hưu khi nghỉ việc nếu đủ tuổi nghỉ hưu và có từ đủ 15 năm đóng BHXH bắt buộc trở lên.",
        ev,
    )
    assert good == []


def test_clause_polarity_inversion_detected_without_flagging_refutations():
    ev_probation = [
        "Chỉ được thử việc một lần đối với một công việc và không được kéo dài thời gian thử việc."
    ]
    bad = verify_answer_claims(
        "Công ty được phép kéo dài thời gian thử việc thêm 30 ngày nếu nhân viên đồng ý.",
        ev_probation,
    )
    assert any(i.category == "polarity_inversion" for i in bad)

    refutation = verify_answer_claims(
        "Không. Công ty không được phép kéo dài thời gian thử việc và chỉ được thử việc một lần đối với một công việc.",
        ev_probation,
    )
    assert refutation == []


def test_subject_actor_swap_detected_on_pregnant_resignation_and_voluntary_bhxh():
    ev_art37 = [
        "3. Người sử dụng lao động không được quyền đơn phương chấm dứt hợp đồng lao động đối với người lao động đang mang thai, nghỉ thai sản hoặc nuôi con dưới 12 tháng tuổi."
    ]
    bad_swap = verify_answer_claims(
        "Lao động nữ mang thai bị cấm đơn phương chấm dứt hợp đồng lao động theo quy định tại Điều 37.",
        ev_art37,
    )
    assert any(i.category == "subject_swap" for i in bad_swap)

    good_art37 = verify_answer_claims(
        "Điều 37 chỉ quy định người sử dụng lao động không được quyền đơn phương chấm dứt hợp đồng đối với lao động đang mang thai.",
        ev_art37,
    )
    assert good_art37 == []

    ev_voluntary = [
        "Bảo hiểm xã hội tự nguyện có các chế độ: trợ cấp thai sản; hưu trí; tử tuất; bảo hiểm tai nạn lao động theo quy định của Chính phủ."
    ]
    bad_vol = verify_answer_claims(
        "Người tham gia bảo hiểm xã hội tự nguyện được hưởng chế độ ốm đau và trợ cấp thất nghiệp hằng tháng.",
        ev_voluntary,
    )
    assert any(i.category == "subject_swap" for i in bad_vol)


@pytest.mark.local_data
def test_cross_issue_citation_mismatch_flagged_in_output_validator():
    cb = ContextBuilder()
    annual_leave_chunk = cb._get_chunk_by_id("VBHN_18_2026#d113-k1")
    probation_wage_chunk = cb._get_chunk_by_id("VBHN_18_2026#d26-k1") or cb._get_chunk_by_id("VBHN_18_2026#d26")
    assert annual_leave_chunk is not None and probation_wage_chunk is not None

    ctx = cb.build_context(
        [annual_leave_chunk, probation_wage_chunk],
        enforce_statutory_bridge=False,
        expand_siblings=False,
    )
    # Map E1 -> annual leave (d113), E2 -> probation wage (d26)
    e_annual = next(b.evidence_id for b in ctx.evidence_blocks if "d113" in b.chunk_id)
    e_probation = next(b.evidence_id for b in ctx.evidence_blocks if "d26" in b.chunk_id)

    validator = OutputValidator()
    # Model cites E1 (annual leave) to support a probation wage conclusion!
    mismatched_ans = (
        f"Tiền lương của người lao động trong thời gian thử việc phải ít nhất bằng 85% mức lương của công việc đó [{e_annual}]."
    )
    resp_bad = validator.validate_and_format(
        legal_answer=LegalAnswer(
            answer=mismatched_ans,
            findings=[
                LegalFinding(
                    issue_id="issue_1",
                    issue="Mức lương trong thời gian thử việc",
                    finding=mismatched_ans,
                    evidence_ids=[e_annual],
                )
            ],
        ),
        available_chunk_ids=ctx.available_chunk_ids,
        chunk_registry=ctx.chunk_metadata_registry,
        evidence_mapper=ctx.evidence_mapper,
        locked_chunk_ids=list(ctx.available_chunk_ids),
    )
    assert resp_bad.is_fully_grounded is False
    assert resp_bad.legal_findings[0].grounding_status == "insufficient"
    assert "vấn đề khác" in (resp_bad.legal_findings[0].grounding_reason or "")

    # Citing the actual probation wage chunk E2 passes cleanly!
    matched_ans = (
        f"Tiền lương của người lao động trong thời gian thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó [{e_probation}]."
    )
    resp_ok = validator.validate_and_format(
        legal_answer=LegalAnswer(
            answer=matched_ans,
            findings=[
                LegalFinding(
                    issue_id="issue_1",
                    issue="Mức lương trong thời gian thử việc",
                    finding=matched_ans,
                    evidence_ids=[e_probation],
                )
            ],
        ),
        available_chunk_ids=ctx.available_chunk_ids,
        chunk_registry=ctx.chunk_metadata_registry,
        evidence_mapper=ctx.evidence_mapper,
        locked_chunk_ids=list(ctx.available_chunk_ids),
    )
    assert resp_ok.is_fully_grounded is True


def test_elderly_fixed_term_contradiction_does_not_block_general_article_20_exception():
    from rag.output_validator import check_entailment_and_numbers

    d20_k2_c_evidence = [
        "Trường hợp hai bên ký kết hợp đồng lao động mới là hợp đồng lao động xác định thời hạn thì cũng chỉ được ký thêm 01 lần, "
        "trừ hợp đồng lao động đối với người được thuê làm giám đốc trong doanh nghiệp có vốn nhà nước và trường hợp quy định tại "
        "khoản 1 Điều 149, khoản 2 Điều 151 và khoản 4 Điều 177 của Bộ luật này."
    ]
    valid_d20_answer = (
        "Theo điểm c khoản 2 Điều 20 Bộ luật Lao động, hợp đồng lao động xác định thời hạn chỉ được ký thêm 01 lần, "
        "trừ hợp đồng đối với giám đốc doanh nghiệp có vốn nhà nước, người lao động cao tuổi (khoản 1 Điều 149), "
        "người lao động nước ngoài (khoản 2 Điều 151) và thành viên ban lãnh đạo tổ chức đại diện NLĐ (khoản 4 Điều 177)."
    )
    err_valid, nums_valid = check_entailment_and_numbers(valid_d20_answer, d20_k2_c_evidence, ["Điều 20"])
    assert err_valid is None, f"Valid Article 20(2)(c) answer was falsely blocked: {err_valid}"
    assert nums_valid == []

    contradicted_elderly = (
        "Đối với người lao động cao tuổi, hai bên cũng chỉ được ký thêm 01 lần hợp đồng lao động xác định thời hạn."
    )
    err_bad, _ = check_entailment_and_numbers(contradicted_elderly, d20_k2_c_evidence, [])
    assert err_bad is not None
    assert "Điều 149" in err_bad

def test_numeric_finding_requires_the_list_items_or_an_explicit_value_in_the_intro():
    from rag.claim_condition_guard import check_cross_issue_citation_support

    intro = "Mức hưởng được xác định như sau:"
    claim = "Bạn được hưởng 30 ngày trong năm."
    assert check_cross_issue_citation_support(claim, [{"content": intro}])
    assert not check_cross_issue_citation_support(claim, [{"content": intro + "\na) 30 ngày trong năm."}])


def test_deduction_limit_is_checked_even_if_the_following_sentence_quotes_the_law():
    from rag.output_validator import _unsupported_rate_limit
    cap = "Mức khấu trừ tiền lương hằng tháng không được quá 30% tiền lương thực trả."
    for rate in ("31", "45,5", "70"):
        assert _unsupported_rate_limit(f"Công ty được khấu trừ {rate}%. {cap}", [cap])
        assert not _unsupported_rate_limit(f"Công ty không được khấu trừ {rate}%. {cap}", [cap])
        assert not _unsupported_rate_limit(f"Ý kiến cho rằng công ty được khấu trừ {rate}% là sai. {cap}", [cap])


def test_duration_floor_does_not_become_a_cap_when_the_numeral_is_correct():
    from rag.output_validator import _check_ungrounded_statutory_deadlines
    source = "Khi chưa đủ 60 ngày thì người lao động vẫn được hưởng chế độ thai sản cho đến khi đủ 60 ngày."
    assert _check_ungrounded_statutory_deadlines("Bạn được nghỉ tối đa 60 ngày.", [source], [])
    assert not _check_ungrounded_statutory_deadlines("Bạn vẫn được nghỉ cho đủ 60 ngày.", [source], [])

def test_agreement_in_evidence_is_not_permission_to_act_unilaterally():
    from rag.claim_condition_guard import verify_answer_claims
    evidence = ["Người lao động có thể nghỉ hưu ở tuổi cao hơn khi thỏa thuận với người sử dụng lao động tiếp tục làm việc."]
    question = "Muốn tiếp tục làm việc sau tuổi nghỉ hưu có cần công ty đồng ý không?"
    assert verify_answer_claims("Việc này không cần sự đồng ý của công ty.", evidence, issue_text=question)
    assert not verify_answer_claims("Bạn có thể tiếp tục làm việc nếu doanh nghiệp đồng ý.", evidence, issue_text=question)
    assert not verify_answer_claims("Người lao động đơn phương nghỉ việc không cần sự đồng ý của công ty.", evidence)


def test_supported_claim_or_clarification_cannot_hide_a_second_unsupported_entitlement():
    from rag.claim_condition_guard import check_cross_issue_citation_support

    claims = ("Người lao động được nghỉ hằng năm theo điều kiện làm việc. "
              "Người lao động còn được hưởng trợ cấp thất nghiệp ngay khi nghỉ phép.")
    evidence = [{"content": "Người lao động làm đủ 12 tháng được nghỉ hằng năm."}]
    assert check_cross_issue_citation_support(claims, evidence)
    assert check_cross_issue_citation_support("Vui lòng cung cấp thêm thời điểm. " + claims, evidence)
    assert not check_cross_issue_citation_support(claims.split(". ")[0], evidence)

def test_a_verified_number_cannot_be_assigned_to_a_different_procedural_step():
    from rag.claim_condition_guard import verify_answer_claims

    source = ("Trong thời hạn 05 ngày làm việc hai bên thỏa thuận về địa điểm, thời gian bắt đầu. "
              "Thời gian bắt đầu thương lượng không được quá 18 ngày kể từ ngày nhận yêu cầu.")
    wrong = "Hai bên phải tổ chức phiên họp trong 5 ngày làm việc kể từ ngày nhận yêu cầu."
    right = "Trong 5 ngày làm việc hai bên thống nhất lịch. Hai bên bắt đầu thương lượng trong 18 ngày."
    assert any(i.category == "deadline_action" for i in verify_answer_claims(wrong, [source]))
    assert all(i.category != "deadline_action" for i in verify_answer_claims(right, [source]))


def test_strike_court_depends_on_procedure_in_cited_law():
    first = "Tòa án nhân dân khu vực nơi xảy ra đình công có thẩm quyền xét tính hợp pháp của cuộc đình công."
    appeal = ("Tòa án nhân dân cấp tỉnh có thẩm quyền giải quyết kháng cáo, kháng nghị đối với quyết định "
              "của Tòa án nhân dân khu vực về tính hợp pháp của cuộc đình công.")
    for source, wrong in ((first, first.replace("khu vực", "cấp tỉnh")), (appeal, appeal.replace("cấp tỉnh", "khu vực"))):
        assert any(i.category == "wrong_authority" for i in verify_answer_claims(wrong, [first, appeal]))
        assert all(i.category != "wrong_authority" for i in verify_answer_claims(source, [first, appeal]))
