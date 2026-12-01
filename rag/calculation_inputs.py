"""Conservative extraction of monetary and contribution inputs.

Ambiguous values stay unknown; arithmetic must never pick the first unrelated
number in a legal scenario. Explicit structured zeroes must also stay zero.
"""
from __future__ import annotations

import re
from datetime import date, datetime

from config.settings import VIETNAM_TIME

_NUMBER = r"(?:\d{1,3}(?:[.,\s]\d{3})+|\d+(?:[.,]\d+)?)"
_MONEY = re.compile(rf"(?<![\w.,+-])({_NUMBER})\s*(triệu|tr(?![a-zà-ỹ])|nghìn|ngàn|k\b|đồng|vnđ|vnd|đ\b)", re.I)


def asks_formula_only(query: str, facts: dict) -> bool:
    """A request for the statutory calculation method does not need a personal salary."""
    from rag.conversational import fold_vietnamese
    q = fold_vietnamese(query)
    if not re.search(r"\b(?:cong thuc|cach tinh|tinh (?:nhu )?the nao|tinh ra sao|chia (?:cho )?(?:may|bao nhieu))\b", q):
        return False
    if re.search(r"bao nhieu (?:tien|dong|trieu)|tinh (?:giup|gium|ho|tong|so tien cu the)|tong (?:so )?tien", q):
        return False
    if _MONEY.search(query) or any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in facts.values()):
        return False
    # Counts/durations can be operands even without a stated wage. A legal
    # provision number or event date on its own is not an arithmetic input.
    q = re.sub(r"\b(?:(?:muc|tro cap|tien luong|muc huong)(?: (?:cua|cho|trong))? )0?1 "
               r"(?:gio|ngay|thang|nam)\b", "", q)
    return not re.search(r"\b\d+(?:[.,]\d+)? (?:gio|tieng|ngay|thang|nam|con|lan)\b", q)


def asks_night_work_window(query: str) -> bool:
    """Distinguish the statutory clock interval from pay, shift length and break questions."""
    from rag.conversational import fold_vietnamese

    text = fold_vietnamese(query)
    if (not re.search(r"ban dem|ca dem|lam dem", text)
            or re.search(r"\d+|phan tram|ty le|he so|tang ca|lam them|nghi|tu choi|bao nhieu tien|"
                         r"mang thai|nuoi con|chua thanh nien|xu phat|luong.{0,18}(?:the nao|bao nhieu)", text)):
        return False
    return bool(re.search(r"(?:khung|khoang) (?:thoi gian|gio) nao|gio nao.{0,50}(?:ban dem|ca dem)|"
                          r"(?:ban dem|ca dem).{0,38}(?:may gio|gio nao|khung gio nao)|"
                          r"tu (?:may gio|gio nao).{0,28}(?:den|toi) (?:may gio|gio nao)", text))


def asks_allowance_wage_basis(folded: str) -> bool:
    """Distinguish the statutory wage base from a request for an allowance amount."""
    if not re.search(r"tro cap (?:thoi|mat) viec", folded):
        return False
    amount = re.search(r"moi nam|cong thuc|bao nhieu (?:tien|dong)|(?:tinh|chot) (?:so |tong )?tien tro cap|"
                       r"tinh (?:giup |cho toi )?tro cap (?:thoi|mat) viec(?: lam)? (?:giup|cho (?:toi|minh))|"
                       r"(?:nhan|huong) (?:duoc )?bao nhieu(?! thang)|tro cap (?:thoi|mat) viec(?: lam)? (?:la )?bao nhieu", folded)
    basis = re.search(r"luong (?:lam can cu|(?:dung )?de tinh|tinh tro cap|nao)|"
                      r"binh quan (?:cua )?(?:may|bao nhieu) thang|luong binh quan (?:gom|bao gom|la gi)|"
                      r"(?:tinh theo|lay) (?:muc |tien )?luong", folded)
    return bool(basis and not amount)


def parse_salary(text: str) -> float | None:
    candidates: list[tuple[int, float]] = []
    for match in _MONEY.finditer(text):                                                                                             
        raw, unit = match.groups()
        unit = unit.lower()
        if unit in {"triệu", "tr", "nghìn", "ngàn", "k"}:
            if raw.count(".") + raw.count(",") > 1 or " " in raw:
                continue
            value = float(raw.replace(",", ".")) * (1_000_000 if unit in {"triệu", "tr"} else 1_000)
        else:
            value = float(re.sub(r"[.,\s]", "", raw))
        prefix = text[max(0, match.start() - 90):match.start()]
        # Prefer the closest label, not a salary mentioned in a previous clause.
        labels = list(re.finditer(r"lương cơ sở|lương|thu nhập|thưởng|phụ cấp|bồi thường|trợ cấp|phạt|mức tham chiếu", prefix))
        label = labels[-1] if labels else None
        if label and label.group() not in {"lương", "thu nhập"}:
            continue
        score = 0
        if label and not re.search(r"[,;.!?]", prefix[label.end():]):
            score = 1
            if re.search(r"(?:đóng\s*(?:bhxh|bảo hiểm)|bình quân|bq)", prefix[max(0, label.start() - 25):]):
                score = 2
        candidates.append((score, value))
    if not candidates:
        return None
    best = max(score for score, _ in candidates)
    values = {value for score, value in candidates if score == best}
    return values.pop() if len(values) == 1 else None


def contribution_years(text: str) -> float | None:
    duration = r"(\d+(?:[.,]\d+)?)\s*năm(?:\s*(\d+)\s*tháng)?"
    patterns = (
        rf"(?:đóng|tham gia)\s*(?:bhxh|bảo hiểm xã hội|bảo hiểm|quỹ tnlđ)(?:\s+(?:bắt buộc|tự nguyện))?(?:\s+(?:được|là|đủ|tổng cộng))?\s*{duration}",
        rf"(?:đóng|tham gia)\s*{duration}\s*(?:bhxh|bảo hiểm)",
        rf"(?<![.,\d])\b{duration}\s+(?:đóng|tham gia)\s+(?:bhxh|bảo hiểm xã hội)\b",
    )
    values = set()
    for pattern in patterns:
        for match in re.finditer(pattern, text.lower()):
            if re.search(r"(?:chưa đủ|dưới|trên|hơn|ít nhất|tối đa|vượt|từ đủ)\s*$", text[:match.start()].lower()):
                continue
            years, months = match.groups()
            if int(months or 0) >= 12:
                return None
            values.add(float(years.replace(",", ".")) + int(months or 0) / 12)
    return values.pop() if len(values) == 1 else None


def hourly_salary(text: str) -> float | None:
    """Accept explicit hourly labels/rates; conflicting amounts remain unknown."""
    text = text.lower()
    values = set()
    for match in _MONEY.finditer(text):
        prefix = text[max(0, match.start() - 90):match.start()]
        suffix = text[match.end():match.end() + 35]
        # A contradictory monthly/daily/weekly/annual unit cannot become an hourly wage.
        if re.match(r"\s*(?:/|mỗi|một|theo)?\s*(?:tháng|ngày|năm|tuần)\b", suffix):
            continue
        if re.search(
            r"lương\s+(?:cơ\s+bản\s+|hợp\s+đồng\s+)?(?:theo\s+|hàng\s+|hằng\s+|mỗi\s+)?tháng"
            r"(?:\s+của\s+\S+)?\s*(?:là|:|=)?\s*$",
            prefix,
        ):
            continue
        labelled = re.search(
            r"(?:tiền\s+|mức\s+|đơn\s+giá\s+)?lương\s+(?:theo\s+)?giờ(?:\s+thực\s+trả)?"
            r"(?:\s+(?:của|theo|cho)\s+(?:công\s+việc(?:\s+đang\s+làm)?|chức\s+danh))?"
            r"(?:\s+của\s+(?:tôi|em|mình|bạn|người\s+lao\s+động|nlđ))?"
            r"(?:\s+hiện\s+(?:tại|nay))?\s*(?:(?:là|:|=)\s*)?$",
            prefix,
        )
        per_hour = re.match(r"\s*(?:/|mỗi|một|theo)\s*(?:giờ|tiếng|h)\b", suffix)
        if not (labelled or per_hour):
            continue
        labels = list(re.finditer(r"lương|thu nhập|thưởng|phụ cấp|bồi thường|trợ cấp|phạt", prefix))
        if labels and labels[-1].group() not in {"lương", "thu nhập"}:
            continue
        amount = parse_salary(match.group())
        if amount is not None:
            values.add(amount)
    return values.pop() if len(values) == 1 else None


def monthly_salary_explicit(text: str) -> float | None:
    """Conservatively extract an explicit monthly actual wage; ambiguous values return None."""
    t = text.lower()
    values: set[float] = set()
    for match in _MONEY.finditer(t):
        prefix = t[max(0, match.start() - 95) : match.start()]
        suffix = t[match.end() : match.end() + 35]
        if re.match(r"\s*(?:/|mỗi|một|theo)\s*(?:giờ|tiếng|h|ngày|năm|tuần)\b", suffix):
            continue
        if re.search(
            r"(?:đã|mới|vừa)\s+(?:thanh\s+toán|trả|chi\s+trả|nhận(?:\s+được)?)\s*(?:cho\s+\S+\s*)?(?:là\s*)?$",
            prefix,
        ):
            continue
        labelled_monthly = re.search(
            r"(?:tiền\s+|mức\s+)?lương(?:\s+thực\s+trả)?(?:\s+(?:cơ\s+bản|hợp\s+đồng))?"
            r"(?:\s+(?:theo|hàng|hằng|mỗi|của))?\s+tháng"
            r"(?:\s+của\s+(?:tôi|em|mình|bạn|người\s+lao\s+động|nlđ))?"
            r"(?:\s+hiện\s+(?:tại|nay))?\s*(?:(?:là|:|=)\s*)?$",
            prefix,
        )
        per_month = re.match(r"\s*(?:/|mỗi|một|theo)\s*tháng\b", suffix)
        if not (labelled_monthly or per_month):
            continue
        # Reject contradictory 'lương giờ X/tháng'
        if re.search(r"lương\s+(?:theo\s+)?giờ\s*(?:là|:|=)?\s*$", prefix):
            return None
        labels = list(re.finditer(r"lương|thu nhập|thưởng|phụ cấp|bồi thường|trợ cấp|phạt", prefix))
        if labels and labels[-1].group() not in {"lương", "thu nhập"}:
            continue
        amount = parse_salary(match.group())
        if amount is not None:
            values.add(amount)
    return values.pop() if len(values) == 1 else None


def standard_monthly_hours(text: str) -> float | None:
    """Extract explicit normal working hours in the month (directly or days_in_month * hours_per_day).

    Never assumes 26 days or 8 hours/day if either factor is omitted.
    """
    t = text.lower()
    # Explicit non-disclosure guard ("chưa cho số ngày và giờ làm việc bình thường")
    if re.search(
        r"(?:chưa|không)\s+(?:cho(?:\s+biết)?|cung\s+cấp|nêu|rõ|biết)\s+[^.!?\n]{0,45}?"
        r"(?:giờ|ngày)\s+làm\s+việc\s+bình\s+thường",
        t,
    ):
        return None

    direct_patterns = (
        r"(?:tổng\s+)?(?:số\s+)?giờ\s+làm\s+việc\s+bình\s+thường(?:\s+trong\s+tháng|\s+của\s+tháng)?\s*(?:là|:|=)?\s*(\d+(?:[.,]\d+)?)\s*(?:giờ|tiếng|h)\b",
        r"(\d+(?:[.,]\d+)?)\s*(?:giờ|tiếng|h)\s+(?:làm\s+việc\s+bình\s+thường|công\s+chuẩn|chuẩn)\s*(?:/|trong\s+|mỗi\s+|của\s+)?tháng\b",
        r"giờ\s+(?:công\s+)?chuẩn(?:\s+trong\s+tháng|\s+tháng(?:\s+đó)?)?\s*(?:là|:|=)\s*(\d+(?:[.,]\d+)?)\s*(?:giờ|tiếng|h)?\b",
    )
    direct_vals: set[float] = set()
    for pat in direct_patterns:
        for m in re.finditer(pat, t):
            val = float(m.group(1).replace(",", "."))
            if 20.0 <= val <= 310.0:
                direct_vals.add(val)
    if len(direct_vals) > 1:
        return None

    day_patterns = (
        r"(\d+(?:[.,]\d+)?)\s*ngày\s+(?:làm\s+việc\s+bình\s+thường|công\s+chuẩn|làm\s+việc\s+chuẩn)(?:\s*(?:/|trong|của|mỗi)\s*tháng)?",
        r"(?:số\s+)?ngày\s+(?:làm\s+việc\s+bình\s+thường|công\s+chuẩn)(?:\s+trong\s+tháng|\s+của\s+tháng)?\s*(?:là|:|=)\s*(\d+(?:[.,]\d+)?)\s*ngày",
    )
    hour_per_day_patterns = (
        r"(\d+(?:[.,]\d+)?)\s*(?:giờ|tiếng|h)\s*(?:/|mỗi|một)\s*ngày\b",
        r"mỗi\s+ngày(?:\s+làm\s+việc(?:\s+bình\s+thường)?)?\s*(\d+(?:[.,]\d+)?)\s*(?:giờ|tiếng|h)\b",
        r"(?:số\s+)?giờ\s+làm\s+việc\s+bình\s+thường\s+(?:trong\s+)?(?:0?1|một|mỗi)\s+ngày\s*(?:là|:|=)\s*(\d+(?:[.,]\d+)?)\s*(?:giờ|tiếng|h)?\b",
    )
    day_vals = {
        float(m.group(1).replace(",", "."))
        for pat in day_patterns
        for m in re.finditer(pat, t)
        if 1.0 <= float(m.group(1).replace(",", ".")) <= 31.0
    }
    hpd_vals = {
        float(m.group(1).replace(",", "."))
        for pat in hour_per_day_patterns
        for m in re.finditer(pat, t)
        if 1.0 <= float(m.group(1).replace(",", ".")) <= 12.0
    }
    derived_val: float | None = None
    if len(day_vals) == 1 and len(hpd_vals) == 1:
        derived_val = next(iter(day_vals)) * next(iter(hpd_vals))
    elif len(day_vals) > 1 or len(hpd_vals) > 1:
        return None

    if len(direct_vals) == 1:
        d_val = next(iter(direct_vals))
        if derived_val is not None and abs(d_val - derived_val) > 1e-6:
            return None
        return d_val
    return derived_val


def already_paid_amount(text: str) -> float | None:
    """Extract an explicit amount already paid toward the shift/overtime being calculated."""
    t = text.lower()
    values: set[float] = set()
    payment_prefix_re = re.compile(
        r"(?:công\s+ty\s+|doanh\s+nghiệp\s+|người\s+sử\s+dụng\s+lao\s+động\s+|chủ\s+)?"
        r"(?:đã|mới|vừa)\s+(?:thanh\s+toán|trả|chi\s+trả|ứng|nhận(?:\s+được)?)"
        r"(?:\s+(?:trước|cho\s+tôi|cho\s+em|tiền\s+làm\s+thêm|tiền\s+ca\s+đêm|lương\s+cơ\s+bản|khoản\s+này))*"
        r"\s*(?:là|:|=)?\s*$"
    )
    for match in _MONEY.finditer(t):
        prefix = t[max(0, match.start() - 80) : match.start()]
        suffix = t[match.end() : match.end() + 25]
        if re.match(r"\s*(?:/|mỗi|một|theo)\s*(?:giờ|tiếng|h|tháng|ngày|năm|tuần)\b", suffix):
            continue
        if re.search(r"(?:không|chưa)\s+(?:thanh\s+toán|trả|chi\s+trả|nhận)\s*$", prefix):
            continue
        if not payment_prefix_re.search(prefix):
            continue
        amount = parse_salary(match.group())
        if amount is not None:
            values.add(amount)
    return values.pop() if len(values) == 1 else None


def overtime_hours(text: str) -> float | None:
    """Recognize night/day and deictic wording without treating clock times or shift lengths as OT durations."""
    text = text.lower()
    duration = r"(?<![\w.,+-])(\d+(?:[.,]\d+)?)\s*(?:giờ|tiếng)\b"
    labelled = re.findall(
        r"(?:làm\s+thêm|tăng\s+ca)(?:\s+giờ)?(?:\s+(?:vào\s+)?ban\s+(?:ngày|đêm))?"
        r"(?:\s+(?:vào\s+)?(?:ngày\s+(?:thường|lễ|tết|nghỉ(?:\s+h[ằà]ng\s+tuần)?)|chủ\s+nhật|thứ\s+(?:hai|ba|tư|năm|sáu|bảy|[2-7])))?"
        r"(?:\s+(?:là|trong|thêm))?\s+" + duration,
        text,
    )
    if not labelled:
        labelled = re.findall(
            duration + r"(?:\s+(?:đó|này|trên|ấy))?(?:\s+(?:nhưng|mà))?\s+(?:làm\s+thêm|tăng\s+ca)\b",
            text,
        )
    if not labelled and not has_asserted_overtime(text):
        labelled = re.findall(
            r"(?:làm\s+(?:việc\s+)?(?:bình\s+thường\s+)?(?:vào\s+)?)?(?:ban\s+đêm|ca\s+đêm)"
            r"(?:\s+(?:bình\s+thường|trong\s+(?:khung\s+)?giờ\s+(?:làm\s+việc\s+)?bình\s+thường))?"
            r"(?:\s+(?:là|trong))?\s+" + duration,
            text,
        )
    if labelled:
        values = {float(value.replace(",", ".")) for value in labelled}
    else:
        values = {
            float(match.group(1).replace(",", "."))
            for match in re.finditer(duration, text)
            if not re.search(
                r"(?:từ|đến|lúc|vào|hơn|kém|bình\s+thường|tiêu\s+chuẩn|hành\s+chính)\s*$"
                r"|giờ\s+(?:làm\s+việc\s+bình\s+thường|công\s+chuẩn|chuẩn)[^.!?;,\n]{0,35}$",
                text[max(0, match.start() - 55):match.start()],
            )
            and not re.match(
                r"\s*(?:(?:/|mỗi|một|trong)\s*(?:ngày|tháng|tuần)\b|(?:làm\s+việc\s+bình\s+thường|công\s+chuẩn|chuẩn)\b)",
                text[match.end():match.end() + 30],
            )
        }
    return values.pop() if len(values) == 1 else None


_WEEKDAY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("mon", re.compile(r"\bthứ\s*(?:hai|2)\b")),
    ("tue", re.compile(r"\bthứ\s*(?:ba|3)\b")),
    ("wed", re.compile(r"\bthứ\s*(?:tư|4)\b")),
    ("thu", re.compile(r"\bthứ\s*(?:năm|5)\b")),
    ("fri", re.compile(r"\bthứ\s*(?:sáu|6)\b")),
    ("sat", re.compile(r"\bthứ\s*(?:bảy|7)\b")),
    ("sun", re.compile(r"\b(?:chủ\s+nhật|chúa\s+nhật|cn)\b")),
)


def _extract_weekdays(segment: str) -> set[str]:
    return {code for code, pat in _WEEKDAY_PATTERNS if pat.search(segment)}


def parse_is_night_overtime(text: str) -> bool:
    """Detect overtime performed at night (including statutory 22:00-06:00 clock windows)."""
    t = text.lower()
    if re.search(r"\b(?:ban\s+đêm|ca\s+đêm)\b", t) and not re.search(
        r"(?:không|chưa)\s+(?:phải\s+)?(?:làm\s+(?:thêm\s+)?(?:giờ\s+)?(?:vào\s+)?)?(?:ban\s+đêm|ca\s+đêm)",
        t,
    ):
        return True
    # Statutory night hours under Điều 106 Bộ luật Lao động: from 22:00 to 06:00 next day.
    if re.search(
        r"\btừ\s*(?:22|23|0?[0-5])\s*(?:h|giờ)(?:\s*(?:00|30|\d{1,2})\s*(?:phút|p)?)?\s*(?:đến|-|–|tới)\s*"
        r"(?:23|24|0?[0-6])\s*(?:h|giờ)\b",
        t,
    ):
        return True
    return False


def has_asserted_overtime(text: str) -> bool:
    """An explicitly negated mention is not a declaration of overtime work.

Keep other affirmative mentions: 'làm thêm đêm, không làm thêm ban ngày'
still describes overtime, whereas 'làm đêm bình thường, không làm thêm' does not.
"""
    cleaned = re.sub(r"\b(?:không|chưa)\s+(?:(?:phải|là|có|hề)\s+)*(?:làm thêm|tăng ca)\b", " ", text.lower())
    return bool(re.search(r"\b(?:làm thêm|tăng ca)\b", cleaned))


def has_regional_minimum_wage_phrase(text: str) -> bool:
    """Separate a regional floor from the minimum total payable for overtime.

    Remove only the hour-specific total phrase, preserving a separate request
    about regional minimum wages in the same question.
    """
    cleaned = text.lower()
    if has_asserted_overtime(cleaned) or parse_is_night_overtime(cleaned):
        cleaned = re.sub(
            r"\blương\s+tối\s+thiểu\s+(?:cho|của|trong)\s+"
            r"(?:\d+(?:[.,]\d+)?\s*(?:giờ|tiếng)\b|(?:ca|giờ)\s+(?:làm\s+thêm|ban\s+đêm)\b)",
            " ", cleaned,
        )
    return bool(re.search(r"\blương\s+tối\s+thiểu\b|\btối\s+thiểu\s+vùng\b", cleaned))


def parse_daytime_overtime(text: str) -> bool | None:
    """Conservatively parse whether prior daytime overtime occurred on the same normal workday.

    Uncertainty/non-disclosure ('chưa nói ... có làm thêm ban ngày không', 'chưa rõ', 'không biết')
    and interrogative clauses stay None so 210% is never silently assumed.
    """
    t = text.lower()
    found: set[bool] = set()
    for clause in re.split(r"[.!?;,\n]+", t):
        c = clause.strip()
        if not c:
            continue
        # Uncertainty / explicit non-disclosure wrapper -> never treat as affirmative or negative fact.
        if re.search(
            r"\b(?:chưa\s+nói|không\s+nói|chưa\s+cho\s+biết|chưa\s+cung\s+cấp|chưa\s+rõ|"
            r"không\s+rõ|không\s+biết|chưa\s+đề\s+cập|chưa\s+xác\s+định)\b",
            c,
        ):
            continue
        # Interrogative ("có làm thêm ban ngày không / chưa / hay không") -> question, not assertion.
        if re.search(r"\bcó\s+(?:làm\s+thêm|tăng\s+ca)\b.*?\b(?:không|chưa|hay\s+không)\b", c):
            continue

        if (
            re.search(r"(?:không|chưa)\s+(?:có\s+|hề\s+)?(?:làm\s+thêm|tăng\s+ca)(?:\s+giờ)?(?:\s+vào)?\s+ban\s+ngày", c)
            or re.search(
                r"ban\s+ngày(?:\s+(?:hôm\s+đó|hôm\s+ấy|ngày\s+hôm\s+đó|trước\s+đó))?"
                r"(?:\s+(?:tôi|em|mình|anh|chị|người\s+lao\s+động|nlđ))?\s+(?:không|chưa)\s+(?:có\s+|hề\s+)?(?:làm\s+thêm|tăng\s+ca)",
                c,
            )
            or re.search(
                r"trước\s+đó(?:\s+(?:tôi|em|mình))?\s+(?:không|chưa)\s+(?:có\s+|hề\s+)?(?:làm\s+thêm|tăng\s+ca)",
                c,
            )
        ):
            found.add(False)
            continue

        if (
            re.search(
                r"(?:đã\s+có|có|đã)\s+(?:làm\s+thêm|tăng\s+ca)(?:\s+\d+(?:[.,]\d+)?\s*(?:giờ|tiếng))?"
                r"(?:\s+giờ)?(?:\s+vào)?\s+ban\s+ngày",
                c,
            )
            or re.search(
                r"ban\s+ngày(?:\s+(?:hôm\s+đó|hôm\s+ấy|ngày\s+hôm\s+đó|trước\s+đó))?"
                r"(?:\s+(?:tôi|em|mình|anh|chị|người\s+lao\s+động|nlđ))?\s+(?:đã\s+có|có|đã)\s+(?:làm\s+thêm|tăng\s+ca)",
                c,
            )
            or re.search(
                r"trước\s+đó(?:\s+(?:trong\s+)?ban\s+ngày)?(?:\s+(?:tôi|em|mình))?\s+(?:đã\s+có|có|đã)\s+(?:làm\s+thêm|tăng\s+ca)",
                c,
            )
        ):
            found.add(True)

    return found.pop() if len(found) == 1 else None


NORMAL_DAY = r"ngày (?:thường|(?:làm việc )?bình thường)"
WEEKLY_REST_DAY = r"ngày nghỉ h[ằà]ng tuần"
PUBLIC_HOLIDAY = (r"(?:(?:ngày |dịp )?(?:quốc khánh|quốc tế lao động|giỗ tổ hùng vương|tết (?:nguyên đán|dương lịch|âm lịch))|"
                  r"(?:ngày (?:nghỉ )?|dịp )(?:lễ(?:,? tết)?|tết))")
PAID_DAY = rf"(?:{PUBLIC_HOLIDAY}|ngày nghỉ có hưởng lương)"
OVERTIME_DAY = re.compile(
    rf"\b(?:(?P<normal>{NORMAL_DAY})|(?P<weekly_off>{WEEKLY_REST_DAY})|(?P<holiday>{PAID_DAY}))\b", re.I
)
_COINCIDES = r" (?:trùng(?: (?:đúng|với|vào))?|rơi (?:đúng )?vào|lại là|cũng là) "
_HOLIDAY_OVERLAP = re.compile(
    rf"\b(?:{PUBLIC_HOLIDAY}{_COINCIDES}{WEEKLY_REST_DAY}|{WEEKLY_REST_DAY}{_COINCIDES}{PUBLIC_HOLIDAY})\b", re.I
)
_MAKEUP_DAY = re.compile(r"\b(?:ngày )?nghỉ bù\b", re.I)
_NONASSERTED_OVERLAP = re.compile(
    r"\b(?:không phải|chưa (?:rõ|biết)|không (?:rõ|biết))\s+(?:là )?"
    r"(?:(?:ngày )?nghỉ bù )?(?:(?:do|vì|khi|có phải) )?" + _HOLIDAY_OVERLAP.pattern, re.I,
)


def has_holiday_rest_overlap(text: str) -> bool:
    return bool(_HOLIDAY_OVERLAP.search(_NONASSERTED_OVERLAP.sub(" ", text)))


def _event_day_labels(segment: str, *, overlap: bool) -> set[str]:
    # The collision describes the reason for the replacement day. It is not
    # a second shift on the actual holiday.
    segment = _NONASSERTED_OVERLAP.sub(" ", segment)
    segment = re.sub(r"\bkhông (?:phải )?(?:là |vào )?(?:ngày )?nghỉ bù\b", " ", segment)
    segment = _HOLIDAY_OVERLAP.sub("ngày lễ", segment)
    segment = re.sub(r"(nghỉ bù) (?:do|vì|khi|cho|của) (?:hôm (?:đó|qua) là )?ngày lễ\b", r"\1", segment)
    if _MAKEUP_DAY.search(segment):
        if not overlap:
            return {"unspecified"}
        segment = _MAKEUP_DAY.sub("ngày nghỉ hằng tuần", segment)
    # A normal day's wage is also the denominator for holiday overtime.
    segment = re.sub(rf"\b(?:tiền lương|mức lương|lương giờ|đơn giá(?: tiền lương)?)(?: sản phẩm| thực trả)? "
                     rf"(?:của )?{NORMAL_DAY}", " ", segment)
    return {match.lastgroup for match in OVERTIME_DAY.finditer(segment)
            if match.lastgroup and not re.search(r"không (?:phải )?(?:là |vào )?$", segment[:match.start()])}


def parse_overtime_day_type(text: str) -> str | None:
    """Determine the day_type ('normal', 'weekly_off', 'holiday') of the overtime event itself.

    Respects explicit work-schedule declarations (e.g. Wednesday is weekly rest day while Sunday is
    a normal workday) and never assumes bare Sunday is a weekly rest day without schedule evidence.
    """
    t = re.sub(r"lễ,\s*tết", "lễ tết", text.lower())
    overlap = has_holiday_rest_overlap(t)

    normal_weekdays: set[str] = set()
    weekly_off_weekdays: set[str] = set()
    described_day: set[str] = set()
    ot_subclauses: list[str] = []

    for sub in re.split(r"[.!?;,\n]+", t):
        s = sub.strip()
        if not s:
            continue
        days_in_s = _extract_weekdays(s)
        has_ot_verb = has_asserted_overtime(s)

        if not has_ot_verb and re.match(r"(?:hôm đó|ngày đó|ngày hôm đó) (?:là|rơi vào) ", s):
            described_day.update(_event_day_labels(s, overlap=overlap))
        if days_in_s and not has_ot_verb:
            if overlap and len(days_in_s) == 1 and re.search(r"nghỉ bù (?:vào )?(?:thứ|chủ nhật)", s):
                weekly_off_weekdays.update(days_in_s)
            if re.search(
                r"(?:ngày\s+)?nghỉ\s+h[ằà]ng\s+tuần.*?\b(?:là|vào)\b|\blà\s+ngày\s+nghỉ\s+h[ằà]ng\s+tuần",
                s,
            ) and not re.search(r"không\s+phải", s):
                weekly_off_weekdays.update(days_in_s)
            if re.search(
                r"\blà\s+ngày\s+(?:làm\s+việc\s+)?bình\s+thường|\blà\s+ngày\s+thường"
                r"|ngày\s+(?:làm\s+việc\s+)?bình\s+thường.*?\blà\b"
                r"|không\s+phải\s+(?:là\s+)?ngày\s+nghỉ\s+h[ằà]ng\s+tuần",
                s,
            ):
                normal_weekdays.update(days_in_s)

        if has_ot_verb:
            ot_subclauses.append(s)

    event_types: set[str] = set()
    for ot_s in ot_subclauses:
        labels = _event_day_labels(ot_s, overlap=overlap)
        event_types.update(labels)
        ot_days = _extract_weekdays(ot_s)
        if ot_days and not labels:
            if ot_days <= normal_weekdays and not (ot_days & weekly_off_weekdays):
                event_types.add("normal")
            elif ot_days <= weekly_off_weekdays and not (ot_days & normal_weekdays):
                event_types.add("weekly_off")
            else:
                event_types.add("unspecified")
    if event_types == {"unspecified"} and len(described_day) == 1 and len(ot_subclauses) == 1:
        event_types = described_day
    if event_types:
        return event_types.pop() if len(event_types) == 1 and "unspecified" not in event_types else None

    # Fallback: check sentences containing overtime verbs (e.g., colon-delimited attachment headers)
    ot_sentences = [
        sent.strip()
        for sent in re.split(r"[.!?\n]+", t)
        if has_asserted_overtime(sent)
    ]
    for sent in ot_sentences:
        # Strip any schedule-declaration subclauses before checking residual day-type labels
        residual_parts = [
            part
            for part in re.split(r"[,;]+", sent)
            if not (
                _extract_weekdays(part)
                and not any(k in part for k in ("làm thêm", "tăng ca"))
                and re.search(r"nghỉ\s+h[ằà]ng\s+tuần|bình\s+thường|ngày\s+thường", part)
            )
        ]
        residual = " , ".join(residual_parts)
        event_types.update(_event_day_labels(residual, overlap=overlap))
    return event_types.pop() if len(event_types) == 1 and "unspecified" not in event_types else None


_REGION_MAP: dict[str, str] = {
    "i": "I", "1": "I", "một": "I",
    "ii": "II", "2": "II", "hai": "II",
    "iii": "III", "3": "III", "ba": "III",
    "iv": "IV", "4": "IV", "bốn": "IV",
}
_REGION_RE = re.compile(r"\bvùng\s*(iv|iii|ii|i|4|3|2|1|bốn|ba|hai|một)\b", re.IGNORECASE)


def minimum_wage_units(text: str) -> set[str]:
    """Read wage units without treating a calendar month as the monthly rate."""
    from rag.conversational import fold_vietnamese

    wording = re.sub(r"\bthang \d+\b", "", fold_vietnamese(text))
    if re.search(r"\b(?:thang (?:va |hoac )?(?:theo )?gio|gio (?:va |hoac )?(?:theo )?thang)\b", wording):
        return {"month", "hour"}
    rates = re.findall(r"\b(?:toi thieu|tinh theo|tra theo|theo|dong|muc|luong|moi) (?:theo )?(thang|gio)\b", wording)
    return {"month" if unit == "thang" else "hour" for unit in rates}


def parse_minimum_wage_region(text: str) -> str | None:
    """Extract a single explicit statutory minimum-wage region ('I', 'II', 'III', 'IV').

    Prioritizes the active user query before any appended conversational context suffix so
    region-switching follow-ups (e.g., Vùng I -> Vùng III) pick the new region cleanly.
    """
    active, *rest = re.split(r"\(\s*(?:ngữ\s+cảnh|bối\s+cảnh|thời\s+hạn|thực\s+tập)", text.lower(), maxsplit=1)
    active_regions = {_REGION_MAP[m.group(1).lower()] for m in _REGION_RE.finditer(active)}
    if len(active_regions) == 1:
        return active_regions.pop()
    if len(active_regions) > 1:
        return None
    if rest:
        ctx_regions = {_REGION_MAP[m.group(1).lower()] for m in _REGION_RE.finditer(rest[0])}
        if len(ctx_regions) == 1:
            return ctx_regions.pop()
    return None


def vietnam_today() -> date:
    return datetime.now(VIETNAM_TIME).date()


def reference_salary_rule(when: date | str | None = None, lookup=None) -> tuple[int, str, str, str] | None:
    """Read the monetary amount from the dated provision that the chat cites."""
    from ingestion.base_salary_source import salary_clauses
    when = date.fromisoformat(when) if isinstance(when, str) else when or vietnam_today()
    day = when.isoformat()
    for record in salary_clauses():
        row = lookup(record["chunk_id"]) if lookup else record
        if not row or row.get("chunk_id") != record["chunk_id"] or not row.get("effective_from"):
            continue
        if not row["effective_from"] <= day <= (row.get("effective_to") or "9999-12-31"):
            continue
        amount = re.search(r"mức lương cơ sở là\s+(\d{1,3}(?:\.\d{3})+|\d+)\s+đồng/tháng", row["content"], re.I)
        if amount:
            return int(amount[1].replace(".", "")), row["document_no"], row["official_source"], row["chunk_id"]
    return None


def reference_salary_source(when: date | str | None = None) -> tuple[int, str, str] | None:
    rule = reference_salary_rule(when)
    return (rule[0], rule[1], rule[2]) if rule else None


def reference_salary_at(when: date | str | None = None) -> float | None:
    rule = reference_salary_source(when)
    return rule[0] if rule else None


def event_date(text: str) -> date | None:
    """Accept one explicit event date, never interpret contribution years as dates."""
    found = set()
    for match in re.finditer(r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](20\d{2})(?!\d)", text):
        day, month, year = map(int, match.groups())
        try:
            found.add(date(year, month, day))
        except ValueError:
            return None
    return found.pop() if len(found) == 1 else None
