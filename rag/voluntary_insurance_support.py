"""Grounded schedule for state support of voluntary social-insurance dues."""
from __future__ import annotations

import re
from dataclasses import replace

from rag.conversational import fold_vietnamese
from rag.statutory_lookup import INSURANCE, LookupTopic, _has_separate_requests, complete_topic_context

SUPPORT_EVIDENCE_IDS = (
    "ND_159_2025#d5-k1",
    "ND_159_2025#d5-k1-a",
    "ND_159_2025#d5-k1-b",
    "ND_159_2025#d5-k1-c",
    "ND_159_2025#d5-k1-d",
)


def _catchup_guide(q, rule):
    years, months, target = rule.groups()
    general = (f"Người tham gia BHXH tự nguyện đã đủ tuổi nghỉ hưu và còn thiếu không quá **{years} năm "
               f"({months} tháng)** được đóng một lần cho đủ **{target} năm** để hưởng lương hưu.")
    if re.search(r"(?:chua|khong) (?:du|den) tuoi (?:nghi )?huu", q):
        return "**Bạn chưa thể đóng bù theo phương thức này khi chưa đủ tuổi nghỉ hưu.** " + general
    gaps = re.findall(r"\bthieu (\d+) (nam|thang)(?: (?:va |le )?(\d+) thang)?\b", q)
    if len(gaps) != 1 or re.search(r"\b(?:hoac|hay|gia su|co the da du|khong ro)\b", q):
        return general
    value, unit, extra = gaps[0]
    missing = int(value) * (12 if unit == "nam" else 1) + int(extra or 0)
    if not missing or (extra and (unit != "nam" or int(extra) >= 12)):
        return general
    stated = value + (" năm" if unit == "nam" else " tháng") + (f" {extra} tháng" if extra else "")
    if missing > int(months):
        return f"**Bạn chưa thể đóng một lần cho toàn bộ {stated} còn thiếu** vì vượt giới hạn {months} tháng. " + general
    positive_age = re.search(r"\bda (?:du|den) tuoi (?:nghi )?huu\b", q)
    target_years = re.findall(r"(?:de |cho )du (\d+) nam", q)
    if positive_age and not any(y != target for y in target_years):
        return (f"**Bạn được đóng một lần cho {stated} còn thiếu.** Bạn đã đủ tuổi nghỉ hưu và thời gian còn thiếu "
                f"nằm trong giới hạn {years} năm ({months} tháng). Khoản đóng này giúp bạn đủ {target} năm để hưởng lương hưu.")
    return general


def voluntary_payment_options(query: str, builder) -> LookupTopic | None:
    from graph.schema import DEFAULT_STATUTORY_BRIDGES, LegalRelationType
    from rag.evidence_mapper import enumerated_clause_points
    q = fold_vietnamese(query)
    if not re.search(r"(?:bhxh|bao hiem xa hoi) tu nguyen", q) or _has_separate_requests(query):
        return None
    if (re.search(r"(?:thay doi|doi sang|dieu chinh|doi (?:phuong thuc|muc thu nhap))", q)
            and re.search(r"phuong thuc dong|muc thu nhap", q)
            and not re.search(r"hoan tra|ho tro|bao nhieu tien|tuoi nghi huu|con thieu|dong bu", q)):
        from rag.answer_quality import prior_completion
        timing = LookupTopic("voluntary_contribution_change", "", (("ND_159_2025", 4, ()),), "", applicability_query=query)
        context = complete_topic_context(builder, timing, query)
        if context and len(context.evidence_blocks) == 1:
            guide = prior_completion(query, context.evidence_blocks[0])
            if guide:
                return replace(timing, guide=guide)
        return None
    asks_options = re.search(r"phuong thuc (?:dong |nao)|(?:ky|chu ky) dong .{0,24}(?:nao|dai hon)|"
                             r"(?:co|theo) nhung cach dong nao|co the dong theo .{0,20}nao", q)
    asks_advance_limit = (re.search(r"dong truoc|dong mot lan cho nhieu nam|nhieu nam (?:ve )?sau", q)
                          and re.search(r"(?:bao nhieu|may) (?:nam|thang)|toi da|nhieu nhat", q)
                          and not re.search(r"con thieu|dong bu|da dong|nghi huu|luong huu|co duoc khong|"
                                            r"\d+ (?:nam|thang)|\b(?:so tien|bao nhieu dong|chi phi|tinh tien|phi dong)\b", q))
    asks_catchup = (re.search(r"\b(?:dong (?:bu|mot lan|1 lan)|dong cho du)\b", q)
                    and re.search(r"con thieu|thoi gian thieu|thieu \d+ (?:nam|thang)", q)
                    and re.search(r"(?:nghi huu|luong huu|tuoi huu)", q)
                    and not re.search(r"bat buoc|dong truoc|so tien|bao nhieu dong|chi phi|tinh tien|"
                                      r"lai gop|lai don|bao luu|rut bhxh|bhxh mot lan|tu khi nao|tu thang nao", q))
    if (not (asks_options or asks_advance_limit or asks_catchup)
            or re.search(r"cong thuc|lai suat|trieu|ho so|ho tro|thu tuc|hoan tra|"
                         r"bao nhieu tien|phai nop khi nao|muc thu nhap|doi tuong nao|ty le|phan tram", q)
            or ("thoi han" in q and not asks_advance_limit)):
        return None
    article, clause = 36, "2"
    parent = f"{INSURANCE}#d{article}-k{clause}"
    links = {b["target_point"]: b for b in DEFAULT_STATUTORY_BRIDGES
             if (b.get("target_doc_id"), b.get("target_article"), b.get("target_clause"), b.get("rel_type")) ==
                (INSURANCE, article, clause, LegalRelationType.GUIDES) and b.get("target_point")}
    asks_list = re.search(r"(?:phuong thuc|cach|ky) dong.{0,24}nao", q)
    points = ("e",) if asks_catchup and not asks_list else ("đ",) if asks_advance_limit and not asks_list else ("đ", "e")
    if not all(point in links for point in points):
        return None
    limits = {p: f"{links[p]['source_doc_id']}#d{links[p]['source_article']}-k1" for p in points}
    topic = LookupTopic("voluntary_payment_options", "", (), "", applicability_query=query,
                        exact_chunk_ids=tuple(limits.values()) if len(points) == 1 else (parent, *limits.values()))
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    blocks = {b.chunk_id: b.content for b in context.evidence_blocks}
    arrears = None
    if "e" in limits:
        arrears = re.search(r"đã đủ tuổi nghỉ hưu .+? còn thiếu không quá (\d+) năm \((\d+) tháng\) "
                            r"thì được đóng một lần cho đủ (\d+) năm để hưởng lương hưu", " ".join(blocks[limits["e"]].split()))
        if not arrears:
            return None
        if len(points) == 1:
            return replace(topic, guide=_catchup_guide(q, arrears))
    future = re.search(r"không quá (\d+) năm \((\d+) tháng\) một lần", blocks[limits["đ"]])
    if not future:
        return None
    advance = f"Bạn được đóng trước BHXH tự nguyện tối đa **{future[1]} năm ({future[2]} tháng)** mỗi lần."
    if len(points) == 1:
        return replace(topic, guide=advance)
    options = enumerated_clause_points(blocks[parent])
    if len(options) != 6 or not options[0].lower().startswith("hằng tháng"):
        return None
    months = [str(int(period[1])) for option in options[1:4]
              if (period := re.fullmatch(r"(\d+) tháng một lần", option))]
    if len(months) != 3 or not arrears:
        return None
    guide = ("Bạn có thể chọn kỳ đóng BHXH tự nguyện dài hơn một tháng.\n\n"
             f"1. **Đóng theo kỳ.** Ngoài cách đóng hằng tháng, bạn có thể đóng {months[0]}, {months[1]} hoặc "
             f"{months[2]} tháng một lần.\n\n"
             f"2. **Đóng trước cho nhiều năm.** {advance}\n\n"
             f"3. **Đóng cho thời gian còn thiếu để hưởng lương hưu.** Khi đã đủ tuổi nghỉ hưu và còn thiếu "
             f"không quá **{arrears[1]} năm ({arrears[2]} tháng)**, bạn được đóng một lần cho đủ {arrears[3]} năm.")
    return replace(topic, guide=guide)


def is_support_question(query: str) -> bool:
    q = fold_vietnamese(query)
    return bool(re.search(r"(?:bhxh|bao hiem xa hoi) tu nguyen", q) and "ho tro" in q
                and not re.search(r"134 2015|nam (?:2015|2020)|truoc 2025", q))


_SUPPORT_DURATION = (r"thoi (?:gian|han) .{0,40}ho tro|ho tro.{0,60}(?:bao lau|(?:bao nhieu|may) (?:nam|thang)|"
                     r"suot doi|trong suot|toi da \d+ nam)")
_SUPPORT_OTHER = r"hoan tra|phuong thuc ho tro|kinh phi|ngan sach|thu tuc|ho so|nop o dau|truy thu"


def asks_support_rates(query: str) -> bool:
    q = fold_vietnamese(query)
    return bool(is_support_question(query) and not re.search(_SUPPORT_DURATION + "|" + _SUPPORT_OTHER, q))


def support_duration_topic(query: str, builder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (not is_support_question(query) or not re.search(_SUPPORT_DURATION, q)
            or re.search(_SUPPORT_OTHER + r"|muc huong|sinh con|thai san|luong huu|dong bu|khi chet|tuat|ho tro them|"
                                          r"dia phuong|da nhan|da duoc ho tro|con (?:duoc )?bao (?:nhieu|lau)", q)):
        return None
    with_rates = bool(re.search(r"ty le|phan tram|muc ho tro|nhung (?:nhom|doi tuong) nao", q))
    if _has_separate_requests(query) and not with_rates:
        return None
    duration_id = "ND_159_2025#d5-k2"
    topic = LookupTopic("voluntary_support_duration", "", (), "", applicability_query=query,
                        exact_chunk_ids=(*SUPPORT_EVIDENCE_IDS, duration_id) if with_rates else (duration_id,))
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rule = next((b.content for b in context.evidence_blocks if b.chunk_id == duration_id), "")
    limit = re.search(r"thời gian tham gia .+? thực tế của mỗi người nhưng không quá (\d+) năm \((\d+) tháng\)", rule, re.I)
    if not limit:
        return None
    guide = (f"Nhà nước hỗ trợ tiền đóng BHXH tự nguyện trong **tối đa {limit[1]} năm ({limit[2]} tháng)**. "
             "Thời gian bạn thực tế được hỗ trợ phụ thuộc vào thời gian bạn tham gia BHXH tự nguyện.")
    return replace(topic, guide=("1. **Mức hỗ trợ.** " + _SUPPORT + "\n\n2. **Thời gian hỗ trợ.** " + guide) if with_rates else guide)


def grounded_answer(query: str, available_chunk_ids: set[str]) -> str | None:
    if (not asks_support_rates(query) or not set(SUPPORT_EVIDENCE_IDS).issubset(available_chunk_ids)
            or re.search(r"sinh con|thai san|huu tri|luong huu|tu tuat|mai tang|rut mot lan", fold_vietnamese(query))):
        return None
    return _SUPPORT


_SUPPORT = ("Khoản 1 Điều 5 Nghị định 159/2025/NĐ-CP tính hỗ trợ trên mức đóng BHXH tự nguyện hằng tháng "
            "theo chuẩn hộ nghèo khu vực nông thôn. Người thuộc hộ nghèo hoặc đang sinh sống tại xã đảo, đặc khu "
            "được hỗ trợ **50%**. Người thuộc hộ cận nghèo được **40%**, người dân tộc thiểu số được **30%**, "
            "và người tham gia khác được **20%**. Nếu bạn thuộc nhiều nhóm, áp dụng mức hỗ trợ cao nhất.")


def support_and_birth(query: str) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (not is_support_question(query) or not re.search(r"tro cap thai san|tro cap (?:khi )?sinh con", q)
            or not re.search(r"bao nhieu|muc|phan tram", q)
            or re.search(r"ho so|thu tuc|huu tri|tu tuat|mai tang|bao nhieu nam|dong bu|mot lan cho|"
                         r"nuoc ngoai|vo chet|me chet|chet luu|di lam lai|thu nhap bao nhieu", q)):
        return None
    return LookupTopic("voluntary_contributions_and_birth", "", ((INSURANCE, 94, (1, 3, 4)), (INSURANCE, 95, (1,))),
                       "1. **Hỗ trợ tiền đóng.** " + _SUPPORT + "\n\n2. **Trợ cấp khi sinh con.** Người mẹ sinh con "
                       "hoặc người cha có vợ sinh con được hưởng **2.000.000 đồng cho mỗi con sinh ra** nếu "
                       "đã đóng BHXH tự nguyện, hoặc đóng kết hợp bắt buộc và tự nguyện, từ đủ **6 tháng trong "
                       "12 tháng trước khi sinh**. Nếu cả cha và mẹ cùng đủ điều kiện theo khoản 1 Điều 94 thì "
                       "chỉ một người được hưởng khoản trợ cấp này. Người đồng thời đủ điều kiện hưởng thai sản "
                       "theo cả hai chế độ hưởng theo BHXH bắt buộc (Điều 94 và Điều 95 Luật Bảo hiểm xã hội).",
                       applicability_query=query, exact_chunk_ids=SUPPORT_EVIDENCE_IDS)
