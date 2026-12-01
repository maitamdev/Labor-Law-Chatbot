import pytest

from rag.answer_presentation import present_answer, requests_verbatim, without_question_echo
from rag.followup_rewriter import looks_like_followup
from rag.output_validator import LegalFinding, OutputValidator
from ui.components import approved_layout


@pytest.mark.parametrize("text", [
    "### Tôi được nghỉ mấy ngày?\n\nĐược nghỉ theo lịch.",
    "**Câu hỏi:** Tôi được nghỉ mấy ngày? **Trả lời:** Được nghỉ theo lịch.",
    "Tôi được nghỉ mấy ngày\nĐược nghỉ theo lịch.",
    "Tôi được nghỉ\nmấy ngày? Được nghỉ theo lịch.",
])
def test_open_with_answer_even_if_model_echoes_question(text):
    assert without_question_echo(text, "Tôi được nghỉ mấy ngày?") == "Được nghỉ theo lịch."


def test_preserve_answer_sharing_subject_and_real_clarifying_question():
    text = "Lương thử việc phải được hai bên thỏa thuận."
    assert without_question_echo(text, "Lương thử việc") == text
    q = "Bạn làm công việc gì?"
    assert without_question_echo(q, q) == q


def test_short_question_echo_preserves_answer_markdown():
    assert without_question_echo("**Thử việc?**\n\n**Tối đa** tùy công việc.", "Thử việc?") == "**Tối đa** tùy công việc."
    assert without_question_echo("Thử việc? Trả lời: **Tối đa** tùy công việc.", "Thử việc?") == "**Tối đa** tùy công việc."
    heading = "Thử việc\n\n**Tối đa** tùy công việc."
    assert without_question_echo(heading, "Thử việc") == heading


def test_single_finding_has_no_question_heading():
    finding = LegalFinding(issue="Tôi cần báo trước mấy ngày?", finding="Cần xác định loại hợp đồng.")
    assert OutputValidator.synthesize_answer_from_findings([finding]) == finding.finding


@pytest.mark.parametrize("marker", ["", "- "])
def test_number_saved_findings_preserves_explanation_and_verbatim_appendix(marker):
    findings = [{"issue": "Số ngày nghỉ", "text": "Chỉ tính ba ngày."},
                {"issue": "Quyết định sa thải", "text": "Công ty sai thủ tục."}]
    appendix = "\n\n### Nguyên văn điều khoản được viện dẫn\n\n> 1. Quyết định của công ty."
    original = f"Kết quả đối chiếu.\n\n{marker}Chỉ tính ba ngày.\n\nCó giấy xác nhận.\n\n{marker}Công ty sai thủ tục." + appendix
    expected = ("Kết quả đối chiếu.\n\n### 1. Số ngày nghỉ\n\nChỉ tính ba ngày.\n\nCó giấy xác nhận."
                "\n\n### 2. Quyết định sa thải\n\nCông ty sai thủ tục." + appendix)
    assert present_answer(original, "", findings) == expected
    assert present_answer(expected, "", findings) == expected


def test_self_contained_case_after_an_unrelated_turn_does_not_request_a_rewrite():
    assert not looks_like_followup("Công ty yêu cầu tôi thử việc 45 ngày như vậy là đúng hay sai luật?", True)
    assert looks_like_followup("Như vậy là đúng hay sai luật?", True)


def test_subquestion_without_question_mark_does_not_become_its_own_heading():
    from rag.answer_presentation import issue_heading

    assert issue_heading(1, "Tôi ký hợp đồng 12 tháng. Tôi được mấy ngày nghỉ phép trong năm") == "### 1."
    assert issue_heading(2, "Tham gia BHXH thì được hưởng bao nhiêu chế độ") == "### 2."
    assert issue_heading(1, "Số ngày nghỉ phép năm") == "### 1. Số ngày nghỉ phép năm"


def test_legal_attribution_does_not_duplicate_the_same_claim():
    claim = "Doanh nghiệp chỉ được tạm chuyển người lao động trong những trường hợp luật quy định (Điều 29)."
    text = "Theo Bộ luật Lao động 2019, " + claim[0].lower() + claim[1:]
    assert present_answer(text + "\n\n- " + claim, "") == text
    variant = claim.replace("trong những trường hợp luật quy định", "khi người lao động đồng ý")
    assert variant in present_answer(text + "\n\n- " + variant, "")


def test_echo_with_a_legal_citation_still_lacks_a_conclusion():
    from rag.answer_presentation import is_only_question_echo

    q = "Người lao động có thể tự rút thông báo nghỉ việc hay không?"
    assert is_only_question_echo(q.rstrip("?") + " (Điều 38 Bộ luật Lao động 2019).", q)
    assert is_only_question_echo(q + " [E1]", q)
    assert not is_only_question_echo(q + "\n\nBạn cần được công ty đồng ý.", q)


def test_rephrased_question_followed_by_references_has_no_conclusion():
    from rag.answer_presentation import is_only_question_echo

    subject = "Đại diện của bên người lao động"
    question = subject + " được xác định như thế nào?"
    bare = subject + " được xác định dựa trên các quy định cụ thể như sau: Theo Khoản 1 Điều 68 Bộ luật Lao động 2019, (Khoản 2 Điều 68 Bộ luật Lao động 2019)."
    assert is_only_question_echo(bare, question)
    assert not is_only_question_echo(bare + " Mỗi bên tự chọn thành phần.", question)


def test_restored_turns_and_copy_use_the_answer_only(monkeypatch):
    q = "Tôi được nghỉ mấy ngày?"
    messages = [dict(id="u", role="user", content=q),
                dict(id="a", role="assistant", content=f"### Cách đọc và áp dụng\n\n### {q}\n\nĐược nghỉ theo lịch.")]
    payload = {}
    monkeypatch.setattr(approved_layout, "get_surface", lambda: lambda **kwargs: payload.update(kwargs["data"]))
    approved_layout.render_approved_layout(view="chat", messages=messages, conversations=[])
    assert payload["messages"][0]["content"] == q
    assert payload["messages"][1]["content"] == "Được nghỉ theo lịch."
    assert messages[1]["content"].startswith("###")


def test_adjacent_duplicate_claim_keeps_the_cited_copy_and_substantive_exceptions():
    claim = "Người lao động có quyền thành lập tổ chức đại diện."
    cited = claim[:-1] + " (căn cứ: Khoản 1 Điều 170 Bộ luật Lao động 2019; Khoản 2 Điều 170 Bộ luật Lao động 2019)."
    assert present_answer(claim + "\n\n- " + cited, "Tôi có quyền gì?") == cited
    conditional = claim[:-1] + " (nếu đáp ứng điều kiện đăng ký)."
    two = claim + "\n\n- " + conditional
    assert present_answer(two, "Tôi có quyền gì?") == two


def test_legacy_citation_without_excerpt_has_no_empty_quote():
    assert "<blockquote>" not in approved_layout.render_citations({"citations": [{"article": "29"}]})


def test_statutory_attribution_does_not_repeat_a_definition_or_hide_a_condition():
    wording = "Người lao động chưa thành niên là người lao động chưa đủ 18 tuổi"
    source = " (Khoản 1 Điều 143 Bộ luật Lao động 2019)."
    lead = wording + " theo quy định của pháp luật lao động" + source
    assert present_answer(lead + "\n\n- " + wording + source, "Ai là người chưa thành niên?") == lead
    different = wording.replace("người lao động chưa đủ", "người lao động từ đủ") + source
    assert different in present_answer(lead + "\n\n- " + different, "Ai là người chưa thành niên?")


def test_list_introducer_does_not_duplicate_an_answer_or_hide_a_qualification():
    lead = "Hoạt động thương lượng phải đáp ứng các yêu cầu"
    principles = "tự nguyện, hợp tác, thiện chí, bình đẳng, công khai và minh bạch (Điều 66 Bộ luật Lao động 2019)."
    first = f"{lead} sau: {principles}"
    assert present_answer(first + f"\n\n- {lead} {principles}", "Các bên cần làm gì?") == first
    qualified = "Người lao động được hưởng chế độ sau 12 tháng đóng bảo hiểm."
    other = qualified.replace("12 tháng", "24 tháng")
    assert present_answer(qualified + "\n\n- " + other, "Điều kiện là gì?") == qualified + "\n\n- " + other


def test_direct_opening_preserves_actual_questions_and_statutory_quotations():
    q = "Tôi được nghỉ mấy ngày?"
    assert present_answer(f"### {q}\n\n**Cách đọc và áp dụng**\n\nBạn được nghỉ 3 ngày.", q) == "Bạn được nghỉ 3 ngày."
    quote = "> Cách đọc và áp dụng\n> Nguyên văn của nguồn."
    assert present_answer(quote, q) == quote
    assert requests_verbatim("Cho tôi xem nguyên văn khoản này.")
    assert not requests_verbatim("Tóm tắt giúp tôi, không cần trích nguyên văn.")


def test_duplicate_first_sentence_drops_only_the_echo_and_preserves_the_explanation():
    lead = "Công ty chỉ được thử việc một lần cho cùng một công việc."
    reason = "Theo Điều 25, thời gian thử việc phụ thuộc vào công việc."
    assert present_answer(lead + "\n\n- " + lead + " " + reason, "Thử việc mấy lần?") == lead + "\n\n" + reason
    limited = lead.replace("một lần", "hai lần")
    assert limited in present_answer(lead + "\n\n- " + limited + " " + reason, "")
def test_dangling_source_attribution_is_attached_without_changing_a_substantive_sentence():
    from rag.answer_presentation import present_answer
    lead = "Hai tổ chức có quyền đại diện cho người lao động."
    refs = "Theo khoản 3 Điều 170 Bộ luật Lao động 2019, (khoản 1 Điều 170 Bộ luật Lao động 2019)"
    assert present_answer(lead + "\n\n" + refs, "Ai có quyền đại diện?") == (
        lead[:-1] + " (khoản 3 Điều 170 Bộ luật Lao động 2019, khoản 1 Điều 170 Bộ luật Lao động 2019).")
    sentence = "Theo khoản 3 Điều 170 Bộ luật Lao động 2019, hai tổ chức bình đẳng."
    assert present_answer(lead + "\n\n" + sentence, "Ai có quyền đại diện?") == lead + "\n\n" + sentence


def test_repeated_statement_omitting_only_a_trailing_decree_preserves_the_source():
    from rag.answer_presentation import present_answer

    statement = "Người sử dụng lao động có thể nộp hồ sơ trực tuyến"
    cited = statement + " theo quy định của Nghị định 219/2025/NĐ-CP."
    assert present_answer(cited + "\n\n- " + statement + ".", "Nộp ở đâu?") == cited
    extra = statement + " nếu có giấy ủy quyền."
    assert extra in present_answer(cited + "\n\n- " + extra, "Nộp ở đâu?")


def test_yes_no_opener_is_preserved_when_the_following_sentence_is_identical():
    claim = "Đơn vị sử dụng không được tự kiểm định thiết bị nếu chưa đủ điều kiện."
    direct = "Không, " + claim[0].lower() + claim[1:]
    assert present_answer(claim + "\n\n- " + direct, "") == direct
    assert present_answer(direct + "\n\n- " + claim, "") == direct
    exception = direct[:-1] + " đối với thiết bị này."
    assert exception in present_answer(claim + "\n\n- " + exception, "")
