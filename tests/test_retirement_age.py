from rag.retirement_age import AGE_EVIDENCE_IDS, grounded_answer, request_details


def test_ambiguous_early_retirement_does_not_invent_ten_year_nd135_clauses():
    question = (
        "Một lao động nam nghỉ hưu trong năm 2026 thuộc trường hợp được nghỉ "
        "ở tuổi thấp hơn tuổi nghỉ hưu bình thường thì tuổi nghỉ hưu thấp nhất là bao nhiêu?"
    )
    answer = grounded_answer(question, set(AGE_EVIDENCE_IDS))

    assert answer is None
    assert grounded_answer(question, {AGE_EVIDENCE_IDS[0]}) is None


def test_female_query_does_not_match_vietnam_as_male():
    question = "Ở Việt Nam, lao động nữ nghỉ hưu sớm trong năm 2026 được tính tuổi thế nào?"

    assert request_details(question) == (2026, "nữ", "general")
    assert grounded_answer(question, set(AGE_EVIDENCE_IDS)) is None
    normal = 'Ở Việt Nam, tuổi nghỉ hưu của lao động nữ trong năm 2026 là bao nhiêu?'
    answer = grounded_answer(normal, set(AGE_EVIDENCE_IDS))
    assert answer and '57 tuổi' in answer


def test_five_year_table_does_not_claim_automatic_pension_entitlement():
    q='Lao động nam làm nghề nặng nhọc nghỉ hưu sớm trong năm 2026 tính tuổi thế nào?'
    answer=grounded_answer(q,set(AGE_EVIDENCE_IDS))
    assert answer and '56 tuổi 6 tháng' in answer
    assert 'khoản 2 Điều 5' in answer and 'không tự chứng minh đủ điều kiện' in answer
    assert 'khoản 5' not in answer and 'khoản 6' not in answer
