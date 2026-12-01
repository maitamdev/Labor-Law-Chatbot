"""Source-backed wage fine ranges. No model arithmetic or guessed violation date."""
from __future__ import annotations

import re
from datetime import date

from rag.calculation_inputs import parse_minimum_wage_region
from rag.context_builder import ContextBuilder
from rag.legal_time import resolve_source_version
from rag.penalty_common import (
    PenaltyAssessment,
    actor_basis,
    checked_rows,
    fixed_money_range,
    penalty_scope,
    range_guide,
)
from rag.statutory_lookup import LookupTopic


def wage_penalty_request(query: str) -> bool:
    q = query.lower()
    return bool(re.search(r"(?:phạt|xử phạt)", q) and re.search(
        r"chậm (?:trả )?lương|trả lương (?:chậm|không đúng hạn)|"
        r"(?:không trả|trả thiếu|trả không đủ|nợ) (?:tiền )?lương|"
        r"lương.{0,25}(?:thấp hơn|dưới).{0,20}tối thiểu", q))


def wage_penalty(query: str, builder: ContextBuilder, *, today: date | None = None) -> PenaltyAssessment | None:
    if not wage_penalty_request(query):
        return None
    q = query.lower()
    if re.search(r"(?:không|chưa)\s+(?:(?:hề|có)\s+)*(?:chậm (?:trả )?lương|trả lương chậm|trả thiếu (?:tiền )?lương|nợ lương|trả lương (?:dưới|thấp hơn))", q):
        return PenaltyAssessment(clarification="Câu hỏi đang phủ định hành vi vi phạm về lương. Cần làm rõ hành vi thực tế; không áp khung phạt chỉ vì câu hỏi nhắc đến tên hành vi.")
    has_below_min_wage = bool(re.search(r"(?:thấp hơn|dưới).{0,25}tối thiểu", q))
    has_late_or_underpaid = bool(
        re.search(
            r"chậm (?:trả )?lương|trả lương (?:chậm|không đúng hạn)|"
            r"(?:không trả|trả thiếu|trả không đủ|nợ) (?:tiền )?lương",
            q,
        )
    )
    has_si_equiv = bool(re.search(r"tương đương.{0,30}(?:bảo hiểm xã hội|bhxh)", q))
    if (has_below_min_wage and has_late_or_underpaid) or has_si_equiv:
        return PenaltyAssessment(
            clarification=(
                "Câu hỏi nêu nhiều hành vi vi phạm về tiền lương thuộc các khoản khác nhau "
                "(ví dụ: vừa chậm/trả thiếu lương, vừa trả thấp hơn mức lương tối thiểu hoặc khoản tương đương đóng BHXH). "
                "Cần tách từng hành vi và số người bị ảnh hưởng của từng hành vi để xác định khung phạt riêng; chưa thể gộp chung."
            )
        )
    scope = penalty_scope(query, today)
    if isinstance(scope, PenaltyAssessment):
        return scope
    counts = {int(n) for n in re.findall(r"(\d+)\s*(?:người\s+lao\s+động|lao\s+động|nhân\s+viên|công\s+nhân|nlđ)\b", q)}
    if len(counts) != 1 or next(iter(counts)) < 1:
        return PenaltyAssessment(clarification="Cần số người lao động bị ảnh hưởng bởi chính hành vi này (không phải tổng nhân sự của doanh nghiệp).")
    affected = next(iter(counts))
    article = 17 if scope.old else 23
    clause = 3 if has_below_min_wage else 2
    limits = (10, 50, float("inf")) if clause == 3 else (10, 50, 100, 300, float("inf"))
    point = ("a", "b", "c", "d", "đ")[next(i for i, limit in enumerate(limits) if affected <= limit)]
    cid = f"{scope.doc}#d{article}-k{clause}-{point}"
    remedy_id = f"{scope.doc}#d{article}-k5-a"
    rows = checked_rows(builder, scope, (cid, remedy_id))
    if not rows:
        return PenaltyAssessment(clarification="Chưa có đủ điều khoản xử phạt, biện pháp khắc phục và quy tắc chủ thể đã kiểm chứng cho thời điểm này.")
    base = fixed_money_range(rows[0]["content"])
    if base is None:
        return PenaltyAssessment(clarification="Chưa đọc được khung tiền phạt từ nguồn; hệ thống không tự suy đoán số tiền.")
    basis = actor_basis(builder, scope, article, clause)
    if isinstance(basis, PenaltyAssessment):
        return basis
    multiplier, actor_ids, organization_base = basis
    lo, hi = (value * multiplier for value in base)
    provisions = ((scope.doc, article, (clause, 5)),)
    substantive_ids: tuple[str, ...] = ()
    asks_substantive = bool(
        re.search(
            r"bộ luật lao động|bllđ|tiền lãi|lãi chậm trả|trả thêm.{0,20}lãi|điều 97|điều 90|điều 91",
            q,
        )
    )
    substantive_prefix = ""
    if asks_substantive:
        raw_sub_ids = ("VBHN_18_2026#d90-k1", "VBHN_18_2026#d91-k1") if has_below_min_wage else ("VBHN_18_2026#d97-k4", "VBHN_18_2026#d94-k1")
        resolved_subs = []
        for rcid in raw_sub_ids:
            base_row = builder._get_chunk_by_id(rcid)
            res_row = resolve_source_version(base_row, scope.event, builder._get_chunk_by_id) if base_row else None
            if res_row is not None:
                resolved_subs.append(str(res_row["chunk_id"]))
        if resolved_subs:
            substantive_ids = tuple(dict.fromkeys(resolved_subs))
            if has_below_min_wage:
                substantive_prefix = (
                    "**1. Quy định tiền lương theo Bộ luật Lao động:** Theo khoản 1 Điều 90 và khoản 1 Điều 91 Bộ luật Lao động, "
                    "mức lương theo công việc hoặc chức danh không được thấp hơn mức lương tối thiểu.\n\n"
                    "**2. Khung xử phạt vi phạm hành chính:**\n\n"
                )
            else:
                substantive_prefix = (
                    "**1. Nghĩa vụ đền bù tiền lãi khi chậm trả lương theo Bộ luật Lao động:** Theo khoản 1 Điều 94 và "
                    "**khoản 4 Điều 97 Bộ luật Lao động**, người sử dụng lao động phải trả lương trực tiếp, đầy đủ, đúng hạn; "
                    "nếu trả lương chậm từ 15 ngày trở lên thì người sử dụng lao động **phải đền bù cho người lao động một khoản tiền "
                    "ít nhất bằng số tiền lãi của số tiền trả chậm** tính theo lãi suất huy động tiền gửi có kỳ hạn 01 tháng do ngân hàng "
                    "nơi người sử dụng lao động mở tài khoản trả lương cho người lao động công bố tại thời điểm trả lương.\n\n"
                    "**2. Khung xử phạt vi phạm hành chính:**\n\n"
                )
    if has_below_min_wage and re.search(r"lương tối thiểu(?:(?!phạt|vi phạm|hành vi).){0,90}(?:bao nhiêu|mấy đồng)", q):
        region = parse_minimum_wage_region(q)
        if not region:
            return PenaltyAssessment(clarification="Bạn muốn tra lương tối thiểu của vùng nào tại thời điểm vi phạm?")
        # Use the rate table in force for the same event as the sanction.
        rate_doc = "ND_293_2025" if scope.event.start >= date(2026, 1, 1) else "ND_74_2024"
        rate_rows = checked_rows(builder, scope, (f"{rate_doc}#d3-k1",))
        if not rate_rows:
            return None
        row = re.search(rf"\|\s*Vùng {region}\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|",
                        rate_rows[0]["content"], re.I)
        if not row:
            return None  # Let retrieval resolve both issues together.
        substantive_prefix = (
            f"**1. Mức lương tối thiểu vùng {region}**\n\nỞ thời điểm bạn nêu, mức lương tối thiểu "
            f"là **{row[1]} đồng/tháng** hoặc **{row[2]} đồng/giờ**, tùy hình thức trả lương "
            f"(khoản 1 Điều 3 Nghị định {rate_doc[3:].replace('_', '/')}/NĐ-CP).\n\n"
            "**2. Khung xử phạt**\n\n"
        )
        substantive_ids += (rate_rows[0]["chunk_id"],)
    remedy_text = (
        f"Biện pháp khắc phục hậu quả (điểm a khoản 5 Điều {article} Nghị định {scope.name}): "
        "buộc người sử dụng lao động trả đủ tiền lương cộng với khoản tiền lãi của số tiền lương chậm trả, trả thiếu "
        "cho người lao động tính theo mức lãi suất tiền gửi không kỳ hạn cao nhất của các ngân hàng thương mại nhà nước "
        "công bố tại thời điểm xử phạt. Tiền lương phải trả và tiền lãi khắc phục hậu quả là khoản riêng, không phải tiền phạt trả cho người lao động."
    )
    guide = (
        substantive_prefix
        + range_guide(
            scope,
            base,
            multiplier,
            f"Đối chiếu {affected} người lao động bị ảnh hưởng với điểm {point} khoản {clause} Điều {article}",
            organization_base,
        )
        + "\n\n"
        + remedy_text
    )
    formula_str = f"[{base[0]}; {base[1]}] × {multiplier} = [{lo}; {hi}] đồng"
    stat_basis = f"điểm {point} khoản {clause} và điểm a khoản 5 Điều {article}, khoản 1 Điều {scope.actor_article} Nghị định {scope.name}"
    topic = LookupTopic(
        "wage_penalty",
        "",
        provisions,
        guide,
        applicability_query=f"ngày {scope.event.end.isoformat()}",
        exact_chunk_ids=(*substantive_ids, cid, remedy_id, *actor_ids),
    )
    return PenaltyAssessment(
        topic,
        minimum=lo,
        maximum=hi,
        unit="đồng",
        formula=formula_str,
        statutory_basis=stat_basis,
        inputs={
            "actor": scope.actor,
            "affected_workers": affected,
            "event_date": scope.event.end.isoformat(),
            "ongoing": scope.ongoing,
            "multiplier": multiplier,
            "base_range": list(base),
        },
        remedial_measures=(remedy_id,),
        organization_base=organization_base,
    )
