"""Bind a daytime overtime floor to its day of work and its Article 98 point."""
from __future__ import annotations

import re
from dataclasses import replace
from decimal import Decimal

from rag.answer_presentation import issue_heading
from rag.calculation_inputs import (
    OVERTIME_DAY,
    has_asserted_overtime,
    has_holiday_rest_overlap,
    parse_daytime_overtime,
    parse_is_night_overtime,
    parse_overtime_day_type,
)
from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.statutory_lookup import DECREE, LABOR, LookupTopic, _has_separate_requests, complete_topic_context

DAY_POINTS = {"normal": "a", "weekly_off": "b", "holiday": "c"}
_LABELS = {"normal": "ngày làm việc bình thường", "weekly_off": "ngày nghỉ hằng tuần",
           "holiday": "ngày lễ, Tết hoặc ngày nghỉ có hưởng lương"}
_NUMBER = r"\d+(?:[.,]\d+)?"
_PERCENT = re.compile(rf"(?<![\d.,])({_NUMBER})\s*(?:%|phần trăm\b)", re.I)
_POINT_FLOOR = re.compile(
    rf"\bvào (?P<days>ngày [^:;%.\n]{{1,85}}?),\s*ít nhất (?:phải )?bằng (?P<rate>{_NUMBER})\s*%", re.I
)
_DECREE_FLOOR = re.compile(
    rf"\bmức ít nhất bằng (?P<rate>{_NUMBER})\s*%[^%;\n]{{0,180}},\s*áp dụng đối với (?:giờ|sản phẩm) làm thêm vào ", re.I
)
# Remove only understood phrases. An extra request about hours, money, tax,
# sanctions, night work or another employment issue must keep the full pipeline.
_RATE_WORDING = re.compile(
    r"\b(?:lam them(?: gio)?|tang ca|ban ngay|tien luong|muc luong|luong|he so|phan tram|bao nhieu|may|"
    r"nghi bu|chu nhat|cuoi tuan|thu (?:hai|ba|tu|nam|sau|bay|[2-7])|"
    r"(?:loai )?ngay nao|ngay|trung|do|khi|vi|chinh|vao|voi|cho|cua|tren|so voi|"
    r"toi thieu|it nhat|theo (?:quy dinh|luat)|mac dinh|nhu vay|dung|phai|khong|"
    r"cong ty|doanh nghiep|nguoi su dung lao dong|nguoi lao dong|t[yi] le|chi tra|"
    r"toi|em|minh|chi|da|tra|duoc|huong|tinh|theo|"
    r"bang|la|muc|co|thi|gio|du|chua|a)\b"
)
_OVERTIME_WORK = r"(?:tang ca|lam them(?: gio)?)"
_ORDER_DEADLINE = r"(?:(?:de |vi )?(?:kip (?:tien do |han )?giao hang|(?:phai )?giao hang gap|(?:co )?don hang gap))"
_CONSENT_QUESTION = re.compile(
    rf"quyen tu choi {_OVERTIME_WORK}|"
    r"(?:(?:cong ty|doanh nghiep|sep|nguoi su dung lao dong) (?:co )?(?:duoc |quyen |duoc phep )?"
    r"(?:bat buoc|bat|ep buoc|ep) (?:toi |em |minh |nhan vien |nguoi lao dong )?"
    r"|(?:(?:toi|em|minh|nguoi lao dong) )?(?:co )?(?:(?:duoc |quyen |the )?tu choi|bat buoc|phai) )"
    rf"(?:(?:phai )?{_OVERTIME_WORK}(?: {_ORDER_DEADLINE})? )?(?:khong|duoc khong|hay khong)"
)
_CONSENT_EXCEPTIONS = (
    "Theo Điều 108 Bộ luật Lao động, công ty chỉ có thể buộc bạn làm thêm trong hai trường hợp sau.\n\n"
    "1. Bạn phải thực hiện **lệnh động viên hoặc huy động** theo luật để làm nhiệm vụ quốc phòng, an ninh.\n"
    "2. Công ty cần bạn **bảo vệ tính mạng hoặc tài sản** khi phòng ngừa hoặc khắc phục hậu quả thiên tai, "
    "hỏa hoạn, dịch bệnh nguy hiểm hoặc thảm họa. **Bạn vẫn được từ chối** nếu công việc này có nguy cơ "
    "gây hại cho sức khỏe hoặc tính mạng của bạn."
)
_CONSENT = LookupTopic(
    "overtime_consent", "", (),
    "**Thông thường, bạn có quyền từ chối tăng ca.** Ví dụ, dù cần giao hàng gấp, công ty chỉ được "
    "xếp bạn làm thêm khi bạn đồng ý.\n\n" + _CONSENT_EXCEPTIONS,
    exact_chunk_ids=(f"{LABOR}#d107-k2-a", f"{LABOR}#d108", f"{LABOR}#d108-k1", f"{LABOR}#d108-k2"),
    requested_reference="quy định về sự đồng ý làm thêm giờ",
)


def source_day_floors(text: str) -> dict[str, set[Decimal]]:
    """Read each floor together with the condition printed on the same statutory line."""
    rates: dict[str, set[Decimal]] = {}
    for match in _POINT_FLOOR.finditer(text):
        kinds = {m.lastgroup for m in OVERTIME_DAY.finditer(match["days"]) if m.lastgroup}
        if len(kinds) == 1:
            rates.setdefault(kinds.pop(), set()).add(Decimal(match["rate"].replace(",", ".")))
    for match in _DECREE_FLOOR.finditer(text):
        # Article 55 names a normal day's wage as the denominator before
        # specifying which day the worker actually worked.
        day = OVERTIME_DAY.match(text, match.end())
        if day and day.lastgroup:
            rates.setdefault(day.lastgroup, set()).add(Decimal(match["rate"].replace(",", ".")))
    return rates


def day_of_rate_claim(prose: str, start: int, end: int) -> str | None:
    """Match the workday qualifying a minimum, excluding wage bases and night premiums."""
    if not re.search(r"làm thêm|tăng ca", prose, re.I):
        return None
    before = re.split(r"[;.!?\n]|,\s*(?:còn|nhưng)\b", prose[:start].lower())[-1]
    after = re.split(r"[;.!?\n]|,\s*(?:còn|nhưng)\b", prose[end:].lower(), maxsplit=1)[0]
    if re.search(r"ban đêm|ca đêm|trả thêm|phụ cấp|tiền thưởng", before + " " + after):
        return None
    if re.search(r"ban đêm|ca đêm|làm thêm đêm", prose, re.I) and "ban ngày" not in before + after:
        return None
    # "... ít nhất 200% vào ngày nghỉ hằng tuần" specifies the event. In
    # contrast, "... ít nhất 200% lương của ngày thường" names the wage basis.
    link = re.match(r"\s*(?:vào|đối với|áp dụng cho|khi làm thêm(?: giờ)?(?: ban ngày)?(?: vào)?)\s+", after)
    if link:
        day = OVERTIME_DAY.match(after, link.end())
        if day:
            return day.lastgroup
    days = list(OVERTIME_DAY.finditer(before))
    if days:
        day = days[-1]
        link_text = fold_vietnamese(before[day.end():])
        if (not re.search(r"(?:lương|đơn giá)(?:\s+(?:giờ|của|thực trả|vào))*\s*$", before[:day.start()])
                and set(link_text.split()) <= {"duoc", "phai", "tra", "huong", "tinh", "theo", "tien", "luong",
                                               "lam", "them", "gio", "tang", "ca", "la", "thi", "muc", "he", "so",
                                               "ban", "ngay"}):
            return day.lastgroup
    return None


def daytime_overtime_rate(query: str, builder: ContextBuilder) -> LookupTopic | None:
    piecework = bool(re.search(r"lương (?:theo )?sản phẩm|đơn giá (?:tiền lương )?sản phẩm", query, re.I))
    if not has_asserted_overtime(query) or not (piecework or re.search(r"%|phần trăm|hệ số|t[ỷỉ] lệ", query, re.I)):
        return None
    stated = list(_PERCENT.finditer(query))
    overlap = has_holiday_rest_overlap(query)
    compares_rates = (len(stated) == 2 and overlap and
                      bool(re.fullmatch(r"\s*(?:hay|hoặc)\s*", query[stated[0].end():stated[1].start()], re.I)))
    if len(stated) > 1 and not compares_rates:
        return None
    remaining = _PERCENT.sub(" ", OVERTIME_DAY.sub(" ", query))
    wording = fold_vietnamese(remaining)
    if piecework:
        wording = re.sub(r"\b(?:theo san pham|don gia|san pham|nhu the nao|the nao|ra sao)\b", " ", wording)
    if overlap:
        wording = re.sub(r"\b(?:trung|dung|lai la|cung la|cua toi|neu toi|toi di|di|thi tinh|it nhat|hay|hoac)\b", " ", wording)
    if _RATE_WORDING.sub("", wording).strip():
        return None

    kind = parse_overtime_day_type(query)
    kinds = (kind,) if kind else tuple(DAY_POINTS)
    points = {day: f"{LABOR}#d98-k1-{DAY_POINTS[day]}" for day in kinds}
    ids = list(points.values())
    product_clause = f"{DECREE}#d55-k2"
    if piecework:
        ids.append(product_clause)
    makeup = "nghỉ bù" in query.lower()
    if makeup or overlap:
        ids.append(f"{DECREE}#d55-k3")
    if kind is None:
        ids.append(f"{LABOR}#d111-k2")
    topic = LookupTopic("daytime_overtime_rate", "", (), "", exact_chunk_ids=tuple(ids),
                        requested_reference="các quy định áp dụng cho tiền lương làm thêm", inline_provisions=True)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return topic
    blocks = {b.chunk_id: b.content for b in context.evidence_blocks}
    product_rates = source_day_floors(blocks[product_clause]) if piecework else {}
    floors = {}
    for day, cid in points.items():
        values = source_day_floors(blocks[cid]).get(day, set())
        if len(values) != 1 or (piecework and product_rates.get(day) != values):
            return topic  # Show the applicable provisions verbatim if the source format changes.
        floors[day] = values.pop()

    basis = ("đơn giá tiền lương sản phẩm của ngày làm việc bình thường" if piecework else
             "đơn giá tiền lương hoặc tiền lương thực trả theo công việc đang làm")
    if kind is None:
        lines = [f"{i}. Với {_LABELS[day]}, người lao động được trả ít nhất **{value}%**."
                 for i, (day, value) in enumerate(floors.items(), 1)]
        guide = ("Mức lương làm thêm ban ngày phụ thuộc vào loại ngày đã làm. Công ty phải ghi ngày nghỉ "
                 f"hằng tuần trong nội quy lao động. Theo khoản 1 Điều 98, mức tối thiểu tính trên {basis} "
                 "như sau.\n\n" + "\n".join(lines))
        if "chủ nhật" in query.lower():
            guide = "Chủ nhật có thể là ngày làm việc bình thường theo lịch của bạn. " + guide
        if makeup:
            guide += ("\n\nNếu bạn làm vào ngày nghỉ bù do ngày lễ, Tết trùng ngày nghỉ hằng tuần, "
                      "bạn áp dụng mức của ngày nghỉ hằng tuần. Bạn nghỉ bù trong trường hợp nào?")
    else:
        floor = floors[kind]
        guide = (f"Khi làm thêm ban ngày vào {_LABELS[kind]}, người lao động được trả ít nhất **{floor}%** "
                 f"{basis} "
                 f"(điểm {DAY_POINTS[kind]} khoản 1 Điều 98 Bộ luật Lao động).")
        if overlap:
            reason = ("Bạn làm vào ngày nghỉ bù nên được tính theo ngày nghỉ hằng tuần." if kind == "weekly_off"
                      else "Bạn làm vào chính ngày lễ trùng ngày nghỉ hằng tuần nên được tính theo ngày lễ.")
            guide = f"{reason} {guide}"
        if stated and not compares_rates:
            value = Decimal(stated[0][1].replace(",", "."))
            relation = "thấp hơn" if value < floor else "cao hơn" if value > floor else "bằng"
            guide += f" Mức {stated[0][1]}% bạn nêu {relation} mức tối thiểu này."
    if piecework:
        guide += (" Theo khoản 2 Điều 55 Nghị định 145/2020/NĐ-CP, bạn lấy đơn giá làm thêm đó nhân với "
                  "số sản phẩm làm thêm ngoài giờ làm việc bình thường và ngoài định mức đã thỏa thuận.")
    elif "holiday" in floors:
        guide += (" Với người hưởng lương ngày, tiền làm thêm vào ngày lễ, Tết hoặc ngày nghỉ có hưởng lương "
                  "chưa bao gồm tiền lương của ngày nghỉ đó.")
    return replace(topic, guide=guide, inline_provisions=False)


_HOLIDAYS = {"quoc khanh": "đ", "tet duong lich": "a", "tet tay": "a", "tet am lich": "b",
             "tet nguyen dan": "b", "quoc te lao dong": "d", "gio to hung vuong": "e", "ngay chien thang": "c"}
_COUNTRY = (r"viet nam|nhat(?: ban)?|han quoc|trung quoc|thai lan|lao|campuchia|"
            r"hoa ky|my|anh|duc|phap|nga|uc|singapore|malaysia|an do|indonesia")
_CITIZEN = r"(?:la (?:nguoi|cong dan)|(?:co|mang) quoc tich)"
_DECLARED_COUNTRY = re.compile(r"\b(?:toi|em|minh|nguoi lao dong) (?:la cong dan|(?:co|mang) quoc tich) "
                               r"([a-z]+(?: [a-z]+){0,4}?) (?=(?:(?:hien|dang) )?lam(?: viec)? (?:tai|o) viet nam\b)")


def holiday_nationality_reply(query: str, pending: str, builder: ContextBuilder) -> LookupTopic | None:
    prior = fold_vietnamese(pending)
    if not re.search(r"quoc khanh|tet co truyen", prior):
        return None
    country = re.fullmatch(rf"(?:(?:toi|em|minh) {_CITIZEN} |quoc tich (?:cua toi la )?)?({_COUNTRY})(?: a)?",
                           fold_vietnamese(query))
    if country:
        return _holiday_days_and_pay(pending, f"{prior} toi mang quoc tich {country[1]}", builder)
    return None


def _holiday_days_and_pay(query: str, text: str, builder: ContextBuilder) -> LookupTopic | None:
    national = re.search(rf"\b(?:toi|em|minh|nguoi lao dong) {_CITIZEN} ({_COUNTRY})\b", text)
    stated = _DECLARED_COUNTRY.search(text)
    if not national and stated and not re.search(r"\b(?:chua|khong|viet|va|hoac|hai|nuoc nao|nuoc khac)\b", stated[1]):
        national = stated
    extra = re.search(r"nghi them|them (?:ngay|bao nhieu|may|nhung)|ngoai (?:cac )?ngay|cua nuoc (?:toi|em|minh|ho)", text)
    foreign = re.search(r"(?:nguoi|lao dong|cong dan) nuoc ngoai", text)
    in_vietnam = re.search(r"(?:lam|lam viec)(?: tai| o) viet nam", text)
    asks_home_holidays = re.search(r"quoc khanh|tet co truyen", text)
    holiday_country = re.search(rf"(?:quoc khanh|tet co truyen) (?:cua )?({_COUNTRY})\b", text)
    holiday_label = "ngày Tết cổ truyền" if "tet co truyen" in text and "quoc khanh" not in text else "ngày Quốc khánh"
    if ((foreign or (in_vietnam and (national or holiday_country))) and extra
            and re.search(r"ngay (?:nghi )?le|nghi tet|nghi le|quoc khanh|tet co truyen", text)
            and not re.search(r"lam them|tang ca|nghi bu|trung (?:vao|voi|ngay)|khong (?:tra|cho)|bao hiem|phep nam|"
                              r"\b(?:tong|tat ca)\b|xu phat|thu tuc|hai quoc tich|song tich|kiem nhiem", text)
            and not _has_separate_requests(query)):
        if holiday_country and holiday_country[1] == "viet nam":
            return None  # Vietnam's own National Day falls under the common holiday schedule.
        if holiday_country and not national and not foreign:
            return LookupTopic("worker_nationality_holidays", "", (),
                               "Quyền nghỉ thêm phụ thuộc vào quốc tịch của người lao động. Theo khoản 2 Điều 112 "
                               "Bộ luật Lao động, nếu bạn là người nước ngoài làm việc tại Việt Nam, bạn được nghỉ "
                               "thêm 1 ngày Quốc khánh và 1 ngày Tết cổ truyền của nước mình. Riêng việc làm cho "
                               f"một công ty nước ngoài chưa xác định được bạn có quyền nghỉ {holiday_label} của nước đó.",
                               clarification="Bạn mang quốc tịch nước nào?", applicability_query=query,
                               exact_chunk_ids=(f"{LABOR}#d112-k2",))
        if national and national[1] == "viet nam" and asks_home_holidays:
            return LookupTopic("worker_nationality_holidays", "", (),
                               "Bạn là người lao động Việt Nam nên được hưởng các ngày lễ, Tết của Việt Nam "
                               "theo khoản 1 Điều 112 Bộ luật Lao động. Việc công ty có chủ nước ngoài không "
                               f"làm phát sinh quyền nghỉ hưởng nguyên lương vào {holiday_label} của nước đó. "
                               "Khoản 2 Điều 112 dành ngày nghỉ thêm cho người lao động nước ngoài làm việc tại Việt Nam.",
                               applicability_query=query, exact_chunk_ids=(f"{LABOR}#d112-k1", f"{LABOR}#d112-k2"))
        if national and national[1] == "viet nam":
            return None
        aliases = {"nhat": "nhat ban", "my": "hoa ky"}
        if (national and holiday_country and re.fullmatch(_COUNTRY, national[1])
                and aliases.get(national[1], national[1]) != aliases.get(holiday_country[1], holiday_country[1])):
            return LookupTopic("worker_nationality_holidays", "", (),
                               "**Không.** Theo khoản 2 Điều 112 Bộ luật Lao động, bạn được nghỉ thêm **1 ngày "
                               "Quốc khánh của nước bạn mang quốc tịch** và 1 ngày Tết cổ truyền của nước mình. "
                               f"Bạn đang hỏi {holiday_label} của nước khác. Luật không cho bạn thêm ngày nghỉ "
                               "hưởng nguyên lương chỉ vì công ty có chủ ở nước đó.", applicability_query=query,
                               exact_chunk_ids=(f"{LABOR}#d112-k2",))
        return LookupTopic("foreign_workers_additional_holidays", "", (),
                           "Người lao động nước ngoài làm việc tại Việt Nam được **nghỉ thêm 2 ngày hưởng "
                           "nguyên lương** ngoài các ngày lễ, Tết chung của Việt Nam.\n\n"
                           "1. Bạn được nghỉ **1 ngày Tết cổ truyền dân tộc** của nước mình.\n\n"
                           "2. Bạn được nghỉ **1 ngày Quốc khánh** của nước mình.\n\n"
                           "Quyền này được quy định tại khoản 2 Điều 112 Bộ luật Lao động.",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d112-k2",))
    points = list(dict.fromkeys(point for name, point in _HOLIDAYS.items() if name in text))
    if (len(points) != 1 or not re.search(r"may ngay|bao nhieu ngay|so ngay", text)
            or re.search(r"nghi bu|nuoc ngoai|nghi viec|theo ca|ban dem|ca dem|xu phat|"
                         r"nghi hang tuan|ngay nghi tuan|phai dong y|tu choi|lich nghi nam|bao nhieu tien|bao nhieu dong|"
                         r"\b(?:19|20)\d{2}\b", text)):
        return None
    overtime = has_asserted_overtime(query)
    if overtime and not re.search(r"phan tram|he so|muc luong", text):
        return None
    schedule_id = f"{LABOR}#d112-k1-{points[0]}"
    rate_id = f"{LABOR}#d98-k1-c"
    ids = (schedule_id, rate_id) if overtime else (schedule_id,)
    if points[0] in {"b", "đ"} and not overtime:
        ids += (f"{LABOR}#d112-k3",)
    topic = LookupTopic("holiday_entitlement", "", (), "", exact_chunk_ids=ids, applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    blocks = {b.chunk_id: b.content for b in context.evidence_blocks}
    listing = re.search(r"[a-zđ]\) ([^:\n]+):\s*0?(\d+) ngày(?:\s*\(([^)]+)\))?[;.]", blocks[schedule_id], re.I)
    if not listing:
        return None
    dates = f", gồm {listing[3]}" if listing[3] else ""
    guide = (f"Bạn được nghỉ **{int(listing[2])} ngày hưởng nguyên lương** dịp {listing[1]}{dates} "
             f"(điểm {points[0]} khoản 1 Điều 112 Bộ luật Lao động).")
    if f"{LABOR}#d112-k3" in ids:
        guide += " Hằng năm, Thủ tướng Chính phủ quyết định cụ thể ngày nghỉ của dịp này theo khoản 3 Điều 112."
    if overtime:
        floors = source_day_floors(blocks[rate_id]).get("holiday", set())
        if len(floors) != 1:
            return None
        guide = (f"1. **Số ngày nghỉ.** {guide}\n\n2. **Nếu làm thêm ban ngày vào chính ngày lễ.** "
                 f"Công ty phải trả ít nhất **{floors.pop()}%** đơn giá tiền lương hoặc tiền lương thực trả theo công việc đang làm. "
                 "Đối với người hưởng lương ngày, mức này chưa kể tiền lương ngày lễ (điểm c khoản 1 Điều 98).")
    return replace(topic, guide=guide)


def _overtime_limit(query: str, text: str) -> LookupTopic | None:
    if (not re.search(r"lam them|tang ca", text)
            or not re.search(r"toi da|gioi han|nhieu nhat|may gio|bao nhieu gio|khong duoc vuot", text)
            or re.search(r"\bluong\b|bao nhieu tien|tu choi|dong y|xu phat|mang thai|chua thanh nien|"
                         r"\d+ tuoi|tranh chap|thien tai|quoc phong|su co", text)
            or _has_separate_requests(query)):
        return None
    month = re.search(r"(?:mot|0?1|moi|trong|theo) thang\b|gio thang\b", text)
    year = re.search(r"(?:mot|0?1|moi|trong|theo) nam\b|gio nam\b", text)
    day = re.search(r"(?:mot|0?1|moi|trong|theo|cua) ngay|ngay (?:lam viec |nghi )?(?:binh thuong|le|tet|hang tuan)", text)
    if month or year:
        if (day or month and year or re.search(r"truong hop nao|nganh nao|liet ke|nganh nghe|"
                                              r"thu tuc|thong bao|nop|bao nhieu ngay|thoi han|\d+ gio", text)):
            return None
        if month:
            return LookupTopic("monthly_overtime_limit", "", (),
                               "Trong điều kiện làm việc thông thường, công ty được bố trí bạn làm thêm **tối đa "
                               "40 giờ trong một tháng** (điểm b khoản 2 Điều 107 Bộ luật Lao động).",
                               applicability_query=query, exact_chunk_ids=(f"{LABOR}#d107-k2-b",))
        return LookupTopic("yearly_overtime_limit", "", (),
                           "**Trong trường hợp thông thường, bạn được làm thêm tối đa 200 giờ trong một năm** "
                           "(điểm c khoản 2 Điều 107 Bộ luật Lao động).\n\n"
                           "Một số ngành, công việc hoặc trường hợp luật định có thể tổ chức làm thêm **đến "
                           "300 giờ trong một năm** theo khoản 3 Điều 107. Khi sử dụng mức cao hơn này, công ty "
                           "phải thông báo bằng văn bản cho cơ quan chuyên môn về lao động thuộc UBND cấp tỉnh "
                           "theo khoản 4 Điều 107.", applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d107-k2-c", f"{LABOR}#d107-k3", f"{LABOR}#d107-k4"))
    if not day:
        return None
    rule = f"{DECREE}#d60-k"
    if re.search(r"ngay (?:nghi )?(?:le|tet)|ngay nghi (?:hang )?tuan", text):
        answer = ("Khi làm thêm vào ngày nghỉ hằng tuần hoặc ngày nghỉ lễ, Tết, tổng số giờ làm thêm "
                  "**không quá 12 giờ trong một ngày**, theo khoản 4 Điều 60 Nghị định 145/2020/NĐ-CP.")
        ids = (rule + "4",)
    elif re.search(r"khong tron thoi gian|ban thoi gian|part time", text):
        answer = ("Nếu làm việc không trọn thời gian, **tổng giờ làm bình thường và giờ làm thêm không quá "
                  "12 giờ trong một ngày**, theo khoản 3 Điều 60 Nghị định 145/2020/NĐ-CP.")
        ids = (rule + "3",)
    else:
        daily = ("Nếu công ty quy định giờ làm bình thường **theo ngày**, khi bạn làm thêm vào ngày làm việc "
                 "bình thường, số giờ làm thêm tối đa bằng **50% số giờ làm việc bình thường trong ngày đó**. "
                 "Ví dụ, nếu ngày làm việc bình thường của bạn là 8 giờ, bạn được làm thêm tối đa 4 giờ.")
        weekly = ("Nếu công ty quy định giờ làm bình thường **theo tuần**, tổng giờ làm bình thường và giờ "
                  "làm thêm **không quá 12 giờ trong một ngày**.")
        week_only = bool(re.search(r"(?:binh thuong|lam viec|ap dung|che do|tinh) theo tuan", text)) and "theo ngay" not in text
        answer = weekly if week_only else f"1. {daily}\n\n2. {weekly}"
        answer += " Căn cứ điểm b khoản 2 Điều 107 Bộ luật Lao động."
        ids = (f"{LABOR}#d107-k2-b", rule + "2") if week_only else (f"{LABOR}#d107-k2-b", rule + "1", rule + "2")
    return LookupTopic("daily_overtime_limit", "", (), answer, applicability_query=query, exact_chunk_ids=ids)


def _night_overtime_rate(query: str, text: str) -> LookupTopic | None:
    if (not parse_is_night_overtime(query) or not has_asserted_overtime(query)
            or not (re.search(r"phan tram|he so|t[yi] le|tong muc|tong cong", text) or "%" in query)
            or re.search(r"\d+\s*(?:gio|tieng|dong|trieu|nghin|ngan)|bao nhieu tien|con thieu|"
                         r"thieu bao nhieu|con phai tra|tien con lai|duoc tra them bao nhieu|ngoai .{0,30}khoan|"
                         r"nghi bu|khieu nai|xu phat|tu choi|gioi han|bat buoc|boi thuong|co duoc phep", text)
            or _has_separate_requests(query)):
        return None
    kind = parse_overtime_day_type(query)
    product = "san pham" in text
    daytime = parse_daytime_overtime(query)
    formula = f"{DECREE}#d57-k{2 if product else 1}"
    point_ids = ({"normal": "a", "weekly_off": "b", "holiday": "c"} if product else
                 {"normal": "b1", "weekly_off": "b2", "holiday": "b3"})
    if (re.search(r"\b20\s*(?:%|phần trăm)", query, re.I)
            and re.search(r"co so|can cu|tinh (?:tren|dua|theo)|thoi diem nao|cua ngay nao|muc luong nao", text)):
        base = "đơn giá sản phẩm ban ngày" if product else "tiền lương theo công việc làm vào ban ngày"
        lines = {
            "normal": ("Vào ngày làm việc bình thường, cơ sở tính ít nhất là **100%** nếu bạn chưa làm thêm "
                       "ban ngày hôm đó, hoặc **150%** nếu bạn đã làm thêm ban ngày trước khi tăng ca đêm."),
            "weekly_off": "Vào ngày nghỉ hằng tuần, cơ sở tính ít nhất là **200%**.",
            "holiday": "Vào ngày lễ, Tết hoặc ngày nghỉ có hưởng lương, cơ sở tính ít nhất là **300%**.",
        }
        if daytime is not None:
            base_rate, prior = (150, "đã") if daytime else (100, "chưa")
            lines["normal"] = (f"Vào ngày làm việc bình thường, vì bạn **{prior} làm thêm ban ngày** "
                               f"trước khi tăng ca đêm, cơ sở tính ít nhất là **{base_rate}%**.")
        days = (kind,) if kind else tuple(lines)
        guide = (f"Khoản trả thêm **20%** được tính trên **{base} của loại ngày bạn làm thêm** "
                 "(khoản 3 Điều 98 Bộ luật Lao động). Khoản " + ("2" if product else "1") +
                 " Điều 57 Nghị định 145/2020/NĐ-CP xác định cơ sở đó so với " +
                 ("đơn giá sản phẩm" if product else "tiền lương giờ thực trả") + " của ngày làm việc bình thường.")
        guide += "\n\n" + (lines[kind] if kind else "\n\n".join(f"{i}. {lines[d]}" for i, d in enumerate(days, 1)))
        return LookupTopic("night_overtime_premium_basis", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d98-k3", formula, *(f"{formula}-{point_ids[d]}" for d in days)))
    if kind is None:
        return None
    from rag.labor_calculations import overtime_rate_percent

    basis = "đơn giá sản phẩm của ngày làm việc bình thường" if product else "tiền lương giờ thực trả của công việc vào ngày làm việc bình thường"
    point = DAY_POINTS[kind]
    detail = point_ids[kind]
    ids = (f"{LABOR}#d98-k1-{point}", f"{LABOR}#d98-k2", f"{LABOR}#d98-k3", formula, f"{formula}-{detail}")
    if kind == "normal" and daytime is None:
        guide = f"Tiền làm thêm ban đêm vào ngày làm việc bình thường có hai mức tối thiểu, cùng tính theo {basis}."
        for index, prior in enumerate((False, True), 1):
            floor, base, total = overtime_rate_percent(kind, True, prior)
            condition = "đã" if prior else "chưa"
            guide += (f"\n\n{index}. Nếu bạn **{condition} làm thêm ban ngày hôm đó** trước khi tăng ca đêm, "
                      f"bạn được trả ít nhất **{total}%** ({floor}% + 30% + 20% × {base}%).")
    else:
        floor, base, total = overtime_rate_percent(kind, True, daytime)
        guide = f"Khi làm thêm ban đêm vào {_LABELS[kind]}, bạn được trả ít nhất **{total}%** {basis}"
        if kind == "normal":
            guide += f" vì bạn {'đã' if daytime else 'chưa'} làm thêm ban ngày hôm đó"
        guide += f". Mức này gồm {floor}% tiền làm thêm, 30% tiền làm ban đêm và 20% tính trên mức {base}%."
        if kind == "holiday" and not product:
            guide += " Nếu bạn hưởng lương ngày, khoản này chưa bao gồm tiền lương của chính ngày nghỉ."
    guide += f" Cách tính này được quy định tại Điều 98 Bộ luật Lao động và khoản {2 if product else 1} Điều 57 Nghị định 145/2020/NĐ-CP."
    return LookupTopic("night_overtime_rate", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def overtime_lookup(query: str, builder: ContextBuilder) -> LookupTopic | None:
    text = fold_vietnamese(query)
    night_rate = _night_overtime_rate(query, text)
    if night_rate:
        return night_rate
    if (re.search(r"\bnghi bu\b", text) and re.search(_OVERTIME_WORK, text)
            and re.search(r"quy doi|doi .{0,45}nghi bu|(?:thay|thay the) (?:cho |viec )?(?:tra|tien|luong|thanh toan)|"
                          r"(?:khoi|mien|khong (?:can |phai )?|con (?:phai |duoc )?|van (?:phai |duoc )?|co phai )"
                          r"(?:tra|thanh toan|nhan) (?:tien|luong)", text)
            and not _has_separate_requests(query)
            and not re.search(r"bao nhieu (?:tien|phan tram)|tinh tien|\d+\s*(?:%|dong)|xu phat|khieu nai|"
                              r"khoi kien|chua lam them|doi lich|doi ca", text)):
        return LookupTopic("compensatory_rest_and_overtime_pay", "", (),
                           "**Công ty vẫn phải trả tiền cho những giờ bạn đã làm thêm**, kể cả khi công ty "
                           "cho bạn nghỉ bù sau đó. Khoản 1 Điều 98 Bộ luật Lao động quy định người lao động "
                           "được trả lương cho giờ làm thêm. Vì vậy, công ty có thể bố trí thêm thời gian nghỉ, "
                           "nhưng không thể dùng số giờ nghỉ đó để thay cho tiền lương làm thêm.",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d98-k1",))
    limit = _overtime_limit(query, text)
    if limit:
        return limit
    holiday = _holiday_days_and_pay(query, text, builder)
    if holiday:
        return holiday
    if (parse_is_night_overtime(query) and not has_asserted_overtime(query)
            and re.search(r"phan tram|\d+\s*%|he so|t[yi] le", query.lower() + " " + text)
            and re.search(r"khong (?:phai )?(?:tang ca|lam them)|gio lam viec binh thuong|"
                          r"tra them|cong them|phu cap|luong (?:ca |ban )?dem|luong.{0,22}(?:phan tram|he so)|"
                          r"don gia (?:tien luong )?san pham|luong theo san pham", text)
            and not _has_separate_requests(query)
            and not re.search(r"ngay le|hang tuan|xu phat|boi thuong|bao nhieu tien|thieu bao nhieu|"
                              r"khoi kien|khieu nai|tranh chap|dong (?:bao hiem|bhxh)|mien thue|"
                              r"\d+ (?:san pham|dong|trieu|nghin|ngan)", text)):
        cid = f"{LABOR}#d98-k2"
        product = bool(re.search(r"luong (?:theo )?san pham|don gia (?:tien luong )?san pham", text))
        product_rule = f"{DECREE}#d56-k2"
        ids = (cid, product_rule) if product else (cid,)
        topic = LookupTopic("ordinary_night_rate", "", (), "", exact_chunk_ids=ids)
        context = complete_topic_context(builder, topic, query)
        blocks = {b.chunk_id: b.content for b in context.evidence_blocks} if context else {}
        rate = re.search(r"trả thêm ít nhất bằng (\d+)%", blocks.get(cid, ""))
        if rate:
            if product:
                if f"Mức ít nhất {rate[1]}%" not in blocks.get(product_rule, ""):
                    return None
                return replace(topic, guide=(
                    f"Mỗi sản phẩm bạn làm trong giờ làm việc ban đêm được **cộng thêm ít nhất {rate[1]}% "
                    f"đơn giá sản phẩm của ngày làm việc bình thường**. Để tính lương, bạn lấy đơn giá ban đêm "
                    f"(ít nhất {100 + int(rate[1])}% đơn giá ngày thường) nhân với số sản phẩm làm vào ban đêm "
                    "(khoản 2 Điều 56 Nghị định 145/2020/NĐ-CP và khoản 2 Điều 98 Bộ luật Lao động)."))
            return replace(topic, guide=(
                f"Khi làm ban đêm trong giờ làm việc bình thường, bạn được **trả thêm ít nhất {rate[1]}%** "
                f"đơn giá tiền lương hoặc tiền lương thực trả theo công việc của ngày làm việc bình thường. "
                f"Như vậy, tính cả lương giờ bình thường, mức tối thiểu là **{100 + int(rate[1])}%** "
                "theo khoản 2 Điều 98 Bộ luật Lao động."))
    # A request to stay at work beyond the shift can be a consent question
    # even when the worker never uses the legal term "làm thêm giờ".
    if (re.search(r"\b(?:xuong|cong ty|cty|sep|quan doc|quan ly)\b.{0,50}\b(?:bat|ep|yeu cau|de nghi) "
                  r"(?:(?:toi|em|minh|nhan vien) )?(?:phai )?o lai\b.{0,44}\b(?:sau gio lam|sau khi het ca|qua gio tan ca)\b", text)
            and re.search(r"\b(?:khong dong y|duoc tu choi|co quyen tu choi)\b", text)
            and not re.search(r"\b(?:luong|phu cap|tien|gioi han|toi da|bao nhieu|xu phat|ky luat|sa thai|khieu nai|"
                              r"hop cong doan|cho xe|cham con|thai san|chua thanh nien|mang thai)\b", text)
            and not _has_separate_requests(query)):
        return replace(_CONSENT, applicability_query=query)
    if not re.search(r"\b(?:lam them|tang ca)\b", text):
        return None
    if (re.search(r"dieu kien (?:tien quyet|dau tien|can thiet)|su dong y (?:ve|doi voi) (?:noi dung|nhung gi)|"
                  r"can (?:nguoi lao dong|nhan vien) dong y (?:ve|nhung)", text)
            and re.search(r"huy dong|to chuc|yeu cau|dong y", text)
            and not _has_separate_requests(query)
            and not re.search(r"bao nhieu gio|gioi han|thu tuc|\d+ gio|luong|tien cong|muc phat|xu phat|"
                              r"mang thai|nuoi con|chua thanh nien|bi (?:duoi viec|sa thai)", text)):
        return replace(_CONSENT, guide="**Thông thường, công ty phải được người lao động đồng ý trước khi xếp làm thêm giờ.** "
                       "Theo điểm a khoản 2 Điều 107 Bộ luật Lao động và khoản 1 Điều 59 Nghị định 145/2020/NĐ-CP, "
                       "bạn cần đồng ý về cả **thời gian, địa điểm và công việc làm thêm**. Bạn có thể từ chối nếu "
                       "không đồng ý với việc làm thêm đó.\n\n" + _CONSENT_EXCEPTIONS,
                       applicability_query=query, exact_chunk_ids=(*_CONSENT.exact_chunk_ids,
                       *(f"{DECREE}#d59-k1{p}" for p in ("", "-a", "-b", "-c"))))
    parts = [part.strip(" ,.?") for part in re.split(r"\s+(?:và|còn)\s+|\s*[?;]\s*", query, flags=re.I)
             if part.strip(" ,.?")]
    consent_parts = [i for i, part in enumerate(parts) if _CONSENT_QUESTION.fullmatch(fold_vietnamese(part))]
    consent = _CONSENT
    if any(re.search(_ORDER_DEADLINE, fold_vietnamese(parts[i])) for i in consent_parts):
        consent = replace(_CONSENT, guide="**Bạn có quyền từ chối tăng ca để kịp giao hàng.** "
                          "Dù đơn hàng gấp, công ty vẫn phải có sự đồng ý của bạn trước khi xếp bạn làm thêm.\n\n" + _CONSENT_EXCEPTIONS)
    if parts and len(consent_parts) == len(parts):
        return consent
    if len(parts) == 2 and len(consent_parts) == 1:
        consent_idx = consent_parts[0]
        rate = daytime_overtime_rate(parts[1 - consent_idx], builder)
        if rate and rate.guide:
            sections = [("Tiền lương làm thêm", rate.guide)]
            sections.insert(consent_idx, ("Quyền từ chối làm thêm", consent.guide))
            guide = "\n\n".join(f"{issue_heading(i, label)}\n\n{body}"
                                for i, (label, body) in enumerate(sections, 1))
            return replace(rate, key="overtime_rate_and_consent", guide=guide,
                           exact_chunk_ids=rate.exact_chunk_ids + _CONSENT.exact_chunk_ids,
                           requested_reference="quy định về tiền lương và sự đồng ý làm thêm giờ")
    return daytime_overtime_rate(query, builder)
