"""Arithmetic on the employee's reported annual-leave ledger for one period."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from decimal import Decimal

from rag.conversational import fold_accents
from rag.query_processor import asks_leave_payment
from rag.statutory_lookup import INSURANCE, LABOR, LookupTopic

_BALANCE = re.compile(r"\b(?:con(?: lai)? (?:duoc (?:nghi )?)?(?:(?:chinh xac|thuc te) )?(?:bao nhieu|may|\d+) ngay(?: (?:nghi )?phep)?|"
                      r"(?:ngay )?phep(?: nam)? (?:con lai|con (?:may|bao nhieu)|chua dung)|so du phep)\b")
_LEAVE = re.compile(r"\b(?:phep nam|nghi hang nam|ngay (?:nghi )?phep|quy phep|so du phep)\b")
_OTHER = re.compile(r"\b(?:thanh toan|tra tien|tien phep|quy (?:doi|ra)|nghi viec|thoi viec|cham dut|"
                    r"chuyen (?:sang|tu)|phep ton|cong don|bao luu|nghi om|nghi benh|nghi khong luong|"
                    r"thu viec|bao hiem|bhxh|tang ca|boi thuong|ngay le|nghi bu|bao truoc|ket hon|thai san|"
                    r"muc phat|xu phat|nghi khong phep|du dinh nghi|du kien nghi|se nghi|tru luong)\b")
_PERIOD = re.compile(r"\bnam (ngoai|truoc|sau|nay|\d{4})\b")
_NEW = re.compile(r"\b(?:nam moi|ky (?:truoc|sau|moi|khac)|(?:cong ty|nguoi|truong hop) (?:moi|khac))\b")
_LINK = re.compile(r"\b(?:dinh chinh|sua lai|tinh lai|ky (?:do|tren)|thuc ra|van la|"
                   r"con neu|nham|noi lai)\b")
_APPROX = r"(?P<approx>(?:(?:tam|khoang|hon|gan|it nhat|toi da|tu) )?)"
_NUMBER = r"(?P<days>\d+(?:[.,]\d+)?)"
_AMOUNT = _APPROX + _NUMBER + r"(?P<range>\s*(?:[-–]|den|hay|hoac)\s*\d+(?:[.,]\d+)?)?\s*ngay\b"
_TOTAL = re.compile(r"\b(?:"
                    r"so (?:du )?phep(?: nam)?(?: cua (?:toi|em|minh))? (?:dau (?:ky|nam)(?: nay)? )?(?:co|la|ghi nhan)|"
                    r"dau (?:ky|nam)(?: nay)? (?:(?:toi|em|minh) )?(?:co|duoc cap)(?= .{0,22}ngay (?:nghi )?phep)|"
                    r"(?:so phep(?: nam)?(?: nay)?(?: cua (?:toi|em|minh))? ghi(?: nhan)?|ghi nhan|cap)(?: cho (?:toi|em|minh))?|(?:cong ty )?cho (?:toi|em|minh)|duoc (?:huong|tinh)|"
                    r"(?:tong(?: cong| so(?: ngay phep(?: nam)?)?)?|quy phep(?: nam)?)(?: cua (?:toi|em|minh))?(?: la)?|"
                    r"(?<!nghi )duoc(?= .{0,22}ngay (?:nghi )?phep)|(?:toi|em|minh) co(?= .{0,22}ngay (?:nghi )?phep)"
                    r")\s+" + _AMOUNT)
_USED = re.compile(r"\b(?:(?:da|moi) (?:dung|su dung|nghi|tru)(?: het)?(?: phep(?: nam)?)?|"
                   r"(?:toi|em|minh) (?:dung|su dung|nghi) phep(?: nam)?)\s+" + _AMOUNT)
_CREDITED_DAYS = re.compile(_AMOUNT + r"\s+(?:nghi )?phep(?: nam)? (?:da )?duoc (?:cap|ghi nhan)\b")
_ZERO = re.compile(r"\b(?:chua(?: he)?|khong) (?:nghi|dung|su dung)(?: phep(?: nam)?)? "
                   r"(?:(?:bat ky|mot) )?ngay(?: phep)? nao\b")
_BARE = re.compile(r"(?:la |da |dung )?" + _AMOUNT + r"(?: phep(?: nam)?)?(?: a)?[.! ]*")


def _values(pattern: re.Pattern, text: str) -> set[Decimal | None]:
    values = set()
    for match in pattern.finditer(text):
        uncertain = (match["approx"] or match["range"] or
                     re.search(r"\b(?:khong|chua)(?: phai| duoc)? $", text[:match.start()]) or
                     re.match(r"\s*(?:hay|hoac|den|[-–])\s*\d", text[match.end():]))
        values.add(None if uncertain else Decimal(match["days"].replace(",", ".")))
    return values


@dataclass(frozen=True)
class LeaveLedger:
    total: Decimal | None = None
    used: Decimal | None = None
    period: str | None = None


_DIGITS = {word: n for n, word in enumerate(("khong", "mot", "hai", "ba", "bon", "nam", "sau", "bay", "tam", "chin"))}
_DIGITS.update({"tu": 4, "lam": 5})
_DIGIT_WORD = "|".join(_DIGITS)
_DAY_WORDS = re.compile(r"\b(?:(?:(" + _DIGIT_WORD + r") )?muoi(?: (" + _DIGIT_WORD +
                        r"))?|(" + _DIGIT_WORD + r")) ngay\b")


def _days_in_digits(match: re.Match) -> str:
    tens, ones, unit = match.groups()
    days = _DIGITS[unit] if unit else 10 * (_DIGITS[tens] if tens else 1) + _DIGITS.get(ones, 0)
    return f"{days} ngay"


def _ledger_wording(query: str) -> tuple[str, bool]:
    text = " ".join(fold_accents(query).split())
    text = _DAY_WORDS.sub(_days_in_digits, text)
    text = re.sub(r"(?<![.,])\b(\d+) ngay ruoi\b", r"\1,5 ngay", text)
    text = re.sub(r"\bnua ngay\b", "0,5 ngay", text)
    if not re.search(r"\bnghi (?:om|benh)\b", text):
        return text, False
    sentences = re.split(r"(?<=[.;!?])\s+", text.strip(" ?."))
    if not (_BALANCE.search(sentences[-1]) and _LEAVE.search(sentences[-1])):
        return text, False
    if re.search(r"\b(?:tru (?:vao |ca |them )?(?:quy |ngay )?phep|tinh (?:ca |them )?vao (?:quy |ngay )?phep|"
                 r"trung (?:voi |vao )?(?:ngay )?(?:nghi )?phep|(?:van|lai|cung|bi) tru)\b", text):
        return text, False
    kept = []
    for sentence in sentences:
        sickness = re.search(r"\bnghi (?:om|benh)\b", sentence)
        paid = re.search(r"\bda (?:duoc )?(?:huong (?:che do|tro cap) om dau|"
                         r"(?:bhxh|bao hiem xa hoi) (?:chi )?tra)\b", sentence)
        uncertain = re.search(r"\b(?:khong|chua|cho duyet|chong|vo|con toi|tu nhan|neu|gia su|"
                              r"du kien|thu tuc|tranh chap|dang doi|co phai|bao nhieu)\b|[?]", sentence)
        distinct = re.search(r"\b(?:rieng|tach biet|ghi rieng|dot khac)\b", sentence)
        if _LEAVE.search(sentence) or not (sickness and paid and distinct) or uncertain:
            kept.append(sentence)
    return " ".join(kept), len(kept) != len(sentences)


def read_ledger(query: str, previous: LeaveLedger | None = None) -> LeaveLedger | None:
    text, _ = _ledger_wording(query)
    return _read_ledger(text, previous)


def _read_ledger(text: str, previous: LeaveLedger | None) -> LeaveLedger | None:
    if (_OTHER.search(text) or asks_leave_payment(text) or "?" in text.rstrip("?.! ")
            or re.search(r"(?:^|\s)\d+[.)]\s|\b(?:dong nghiep|ban toi|vo toi|chong toi)\b", text)):
        return None
    anchor = bool(_BALANCE.search(text) and _LEAVE.search(text))
    if not anchor and previous is None:
        return None
    periods = set(_PERIOD.findall(text))
    if len(periods) > 1:
        return None
    period = next(iter(periods), None)
    amounts = {"total": set(), "used": set()}
    # An explicit correction supersedes only the field it restates. Contradictory
    # numbers in the same statement still need clarification.
    for statement in re.split(r"\b(?:dinh chinh|sua lai|noi lai cho dung)\b", text):
        totals = _values(_TOTAL, statement) | _values(_CREDITED_DAYS, statement)
        used = _values(_USED, statement)
        if _ZERO.search(statement):
            used.add(Decimal(0))
        if totals:
            amounts["total"] = totals
        if used:
            amounts["used"] = used
    mentioned = {field: next(iter(values)) if len(values) == 1 else None
                 for field, values in amounts.items() if values}
    # Keep separate ledgers for independent requests and different leave periods.
    if _NEW.search(text) or (period and previous and previous.period != period):
        previous = None
    if not anchor:
        if previous is None:
            return None
        bare = _BARE.fullmatch(text)
        if bare:
            missing = [field for field in ("total", "used") if getattr(previous, field) is None]
            if len(missing) == 1 and not (bare["approx"] or bare["range"]):
                mentioned[missing[0]] = Decimal(bare["days"].replace(",", "."))
        elif not mentioned and not (_LINK.search(text) and _BALANCE.search(text)):
            return None
        if re.search(r"\b(?:thu tuc|che do|bao lau|the nao|co duoc|so tien|tien luong|di muon|ky luat|"
                     r"o dau|mon gi|bao nhieu tien|nghi le|nghi sinh)\b", text):
            return None
    elif mentioned and not _LINK.search(text):
        previous = None
    ledger = previous or LeaveLedger(period=period)
    return replace(ledger, **mentioned)


def leave_balance(query: str, previous: LeaveLedger | None = None) -> tuple[LookupTopic | None, str] | None:
    text, separate_sickness = _ledger_wording(query)
    ledger = _read_ledger(text, previous)
    if ledger is None:
        return None
    total, used = ledger.total, ledger.used
    if total is None or used is None:
        fields = []
        if total is None:
            fields.append("tổng số ngày phép bạn được ghi nhận đến thời điểm cần tính")
        if used is None:
            fields.append("số ngày phép bạn đã dùng trong cùng kỳ")
        return None, "Để tính số ngày phép còn lại, bạn cho biết " + " và ".join(fields) + " được không?"
    if used > total:
        return None, "Số ngày đã dùng lớn hơn số ngày được ghi nhận. Hai con số bạn cung cấp có thuộc cùng một kỳ phép không?"

    def days(value: Decimal) -> str:
        return format(value.normalize(), "f").replace(".", ",")

    body = (f"Theo số liệu bạn cung cấp, bạn còn **{days(total - used)} ngày phép** trong kỳ này. "
            f"Bạn đã dùng {days(used)} ngày trong tổng số {days(total)} ngày được ghi nhận.")
    if separate_sickness:
        body += (" Những ngày nghỉ ốm bạn đã hưởng BHXH được tính riêng. Điểm d khoản 2 Điều 42 Luật Bảo hiểm "
                 "xã hội loại trừ hưởng chế độ ốm đau cho thời gian trùng với ngày nghỉ phép năm, nên bạn chỉ "
                 "trừ số ngày đã dùng từ quỹ phép.")
        return LookupTopic("annual_leave_balance", "", (), body, applicability_query=query, exact_chunk_ids=(
            f"{LABOR}#d113-k1", f"{LABOR}#d113-k2", f"{INSURANCE}#d42-k2-d")), ""
    return LookupTopic("annual_leave_balance", "", ((LABOR, 113, (1, 2)),), body), ""
