"""Money explicitly supplied in common shorthand remains input evidence."""
import pytest

from rag.output_validator import check_entailment_and_numbers, extract_monetary_amounts_vnd


@pytest.mark.parametrize("text,expected", [
    ("Công ty chỉ trả 5tr.", {5_000_000}),
    ("Lương 5,2 tr/tháng.", {5_200_000}),
    ("Lương giờ 50k.", {50_000}),
    ("Đã trả 50.000đ.", {50_000}),
    ("Khung phạt từ 2 đến 5tr.", {2_000_000, 5_000_000}),
    ("Khoản tiền 50-100k.", {50_000, 100_000}),
])
def test_explicit_currency_shorthand_is_normalized(text, expected):
    assert extract_monetary_amounts_vnd(text) == expected


@pytest.mark.parametrize("text", [
    "Điều 5 trong Nghị định 50/2026/NĐ-CP, 30% và 5 trường hợp.",
    "Có 50kg hàng hóa và 20km đường đi.",
    "Tôi viết 5tr2 nhưng chưa xác nhận con số chính xác.",
])
def test_non_money_units_and_ambiguous_shorthand_do_not_authorize_values(text):
    assert not extract_monetary_amounts_vnd(text)


def test_reported_shorthand_wage_is_not_falsely_rejected_or_doubled():
    source = ["Người sử dụng lao động phải trả lương đầy đủ, đúng hạn."]
    question = ["Thỏa thuận 8 triệu nhưng công ty chỉ trả 5tr và giữ 3 triệu phí."]
    contradiction, amounts = check_entailment_and_numbers(
        "Bạn khai đã nhận 5.000.000 đồng.", source, question
    )
    assert contradiction is None and amounts == []
    _, amounts = check_entailment_and_numbers(
        "Bạn được nhận 10.000.000 đồng.", source, question
    )
    assert amounts == [10_000_000]
