"""Narrow everyday questions whose wording identifies the applicable rule."""
from __future__ import annotations

import re
from decimal import Decimal

from rag.context_builder import ContextBuilder
from rag.conversational import fold_accents, fold_vietnamese
from rag.leave_ledger import leave_balance as leave_balance
from rag.query_processor import UNPAID_WAGE, asks_leave_payment, employee_initiates_exit
from rag.sickness_eligibility import SICKNESS_OVERLAP
from rag.statutory_lookup import (
    DECREE,
    INSURANCE,
    LABOR,
    LookupTopic,
    _has_separate_requests,
    complete_topic_context,
    material_liability_clause,
)

_PERSON = r"(?:toi|em|minh|nguoi lao dong)"
_QUESTION_PREFIX = re.compile(r"^(?:xin hoi|cho (?:toi|em|minh) hoi) ")
_OWNER = r"(?: (?:cua (?:toi|em|minh|nguoi lao dong)|toi|em|minh))?"
_CHILD = r"con(?: trai| gai)?(?: de| nuoi| ruot)?"
_PARENT = r"(?:cha|bo|me)(?: de| ruot| nuoi(?: hop phap)?)?"
_SIBLING = r"(?:anh(?: trai)?|chi(?: gai)?|em(?: trai| gai)?) ruot"
_WEDDING = r"(?:ket hon|cuoi|(?:lam|to chuc) dam cuoi|(?:di )?lay (?:vo|chong))"
_DEATH = r"(?:mat|qua doi|chet)"
_RELATIVE = rf"(?:{_PARENT}(?: (?:cua )?(?:vo|chong))?|{_CHILD}|vo|chong|{_SIBLING}|(?:ong|ba) (?:noi|ngoai))"
_KIN = r"(?:anh(?: trai)?|chi(?: gai)?|em(?: trai| gai)?)(?: ruot)?"
_OTHER_KIN = (
    (rf"(?:{_CHILD} (?:cua )?{_KIN}|chau (?:trai|gai)(?: ruot)?)", "cháu của bạn"),
    (rf"(?:vo|chong) (?:cua )?{_KIN}", "vợ hoặc chồng của anh, chị, em bạn"),
    (rf"{_KIN} (?:cua )?(?:vo|chong)", "anh, chị hoặc em bên vợ/chồng của bạn"),
    (r"anh re|em re|chi dau|em dau", "anh rể, chị dâu, em rể hoặc em dâu của bạn"),
    (rf"{_KIN} ho", "anh, chị, em họ của bạn"),
    (r"(?:co|di|chu|bac|cau) ruot", "cô, dì, chú, bác hoặc cậu của bạn"),
    (r"ban (?:than )?(?:cua )?(?:toi|minh|em)", "người bạn của bạn"),
)
_ALL_RELATIVES = "(?:" + "|".join(pattern for pattern, _ in _OTHER_KIN) + "|" + _RELATIVE + ")"
_NAMED_EVENT = re.compile(rf"\b(?P<event>dam cuoi|le cuoi|hon le|dam tang|le tang|nguoi ket hon la|nguoi mat la) "
                          rf"(?:cua )?(?P<person>{_ALL_RELATIVES}{_OWNER})(?! (?:cua|ho)\b)\b")
_SHARED_EVENT = re.compile(rf"\b(?P<relatives>{_RELATIVE}(?:(?: (?:va|hoac))? {_RELATIVE})+){_OWNER} "
                           rf"(?:vua |sap )?(?P<event>{_DEATH}|{_WEDDING})\b")
_PAID = r"(?:(?:duoc )?huong (?:nguyen )?luong|co luong)"
_LEAVE_QUESTION = (rf"(?:{_PERSON} )?(?:se |co )?(?:duoc |co the )?nghi(?: phep| viec rieng)? "
                   rf"(?:(?:may ngay|bao nhieu ngay|bao lau)(?: {_PAID}| va (?:co )?{_PAID} khong)?|{_PAID} khong)")
_FAMILY_QUESTIONS = (
    (rf"(?:{_PERSON} )?(?:sap )?{_WEDDING}", "k1-a", "Khi bạn kết hôn, bạn được nghỉ **03 ngày hưởng nguyên lương**."),
    (rf"{_CHILD}{_OWNER} (?:sap )?{_WEDDING}", "k1-b",
     "Khi con đẻ hoặc con nuôi của bạn kết hôn, bạn được nghỉ **01 ngày hưởng nguyên lương**."),
    (rf"(?:{_PARENT}(?: (?:cua )?(?:vo|chong))?|{_CHILD}|vo|chong){_OWNER} (?:vua )?{_DEATH}", "k1-c",
     "Bạn được nghỉ **03 ngày hưởng nguyên lương** nếu người mất là cha mẹ đẻ hoặc nuôi của bạn hay của vợ/chồng bạn, vợ hoặc chồng bạn, con đẻ hoặc con nuôi của bạn."),
    (rf"(?:{_SIBLING}|{_PARENT}){_OWNER} (?:sap )?{_WEDDING}", "k2",
     "Khi cha, mẹ hoặc anh chị em ruột của bạn kết hôn, bạn được nghỉ **01 ngày không hưởng lương**."),
    (rf"(?:{_SIBLING}|(?:ong|ba) (?:noi|ngoai)){_OWNER} (?:vua )?{_DEATH}", "k2",
     "Khi ông bà nội, ngoại hoặc anh chị em ruột của bạn mất, bạn được nghỉ **01 ngày không hưởng lương**."),
)


def family_leave_topic(text: str) -> LookupTopic | None:
    """Only match the family event and a request about time off, in either order."""
    pay_request = re.search(r"(?:phai |co )?tra (?:nguyen )?luong|huong (?:nguyen )?luong|khong luong|co luong|an luong", text)
    days_request = re.search(r"may ngay|bao nhieu ngay|bao lau", text)
    if "nghi" not in text and not pay_request and "che do do" not in text:
        return None
    if "che do do" in text:
        pay_request = pay_request or re.search(r"huong che do do", text)
    text = _QUESTION_PREFIX.sub("", text)
    text = re.sub(r"\s+(?:vay|nhi|nhe|nha|a)$", "", text)
    text = re.sub(r"\b(anh chi em|anh chi|anh em|chi em) ruot\b",
                  lambda m: " hoac ".join(f"{word} ruot" for word in m[1].split()), text)
    # Match the entire relationship before looking for a short subject such as "tôi" or "vợ".
    text = _NAMED_EVENT.sub(lambda m: m["person"] + (" mat" if m["event"] in {"dam tang", "le tang", "nguoi mat la"}
                                                     else " ket hon"), text)
    if ((pay_request or days_request or re.search(r"(?:duong nhien|mac nhien) duoc nghi|theo dien nghi viec rieng", text))
            and not re.search(r"sa thai|ky luat|tai nan|bao hiem|cham dut|tro cap|nghi phep nam|xin nghi them|"
                              r"xu phat|boi thuong|khoi kien|nghi bu|nuoc ngoai|bia dat|khong ket hon|"
                              r"nghi them|luong lam them|bao lau truoc|bao truoc|ho so|thu tuc|giay to", text)):
        events = []
        outside = []
        for pattern, label in _OTHER_KIN:
            for match in re.finditer(rf"\b(?:{pattern}){_OWNER} (?:vua |sap )?(?P<event>{_DEATH}|{_WEDDING})\b", text):
                event = "mất" if re.fullmatch(_DEATH, match["event"]) else "kết hôn"
                answer = (f"Khi {label} {event}, bạn **không đương nhiên được nghỉ việc riêng** theo khoản 1 hoặc "
                          "khoản 2 Điều 115 Bộ luật Lao động. Bạn có thể thỏa thuận với công ty để nghỉ không hưởng "
                          "lương theo khoản 3 Điều 115.")
                outside.append((match.start(), match.end(), ("k1", "k2", "k3"), answer))
        # Mask complete kinship phrases so that a cousin or a sibling's spouse
        # cannot be reinterpreted as the employee, their sibling, or their spouse.
        comparison = re.search(r"\b(?:giong nhu|giong|nhu) (?:khi )?(?=(?:con|anh|chi|em|cha|me|vo|chong)\b)", text)
        if outside and comparison and all(end <= comparison.start() for _, end, _, _ in outside):
            text = text[:comparison.start()]
        for start, end, _, _ in reversed(sorted(outside)):
            text = text[:start] + " " * (end - start) + text[end:]
        text = _SHARED_EVENT.sub(lambda m: " hoac ".join(f"{person[0]} {m['event']}" for person in
                                                         re.finditer(_RELATIVE, m["relatives"])), text)
        for index, (event, clause, answer) in enumerate(_FAMILY_QUESTIONS):
            # A bare "kết hôn" can belong to any member of the family.
            if index == 0:
                event = rf"(?:\b(?:ban than|toi|em|minh|nguoi lao dong) (?:sap )?{_WEDDING}|{_WEDDING} cua (?:chinh )?(?:ban than|toi|minh))"
            match = re.search(rf"\b(?:{event})\b", text)
            if match and re.search(r"\b(?:anh chi em|anh em|chi em|anh|chi|em|ban|chau|con) "
                                   r"(?:cua )?(?:(?:vo|chong) )?$", text[:match.start()]):
                # A relative's or friend's child is a different relationship to the employee.
                continue
            if match:
                events.append((match.start(), match.end(), (clause,), answer))
        # "Con tôi kết hôn" contains "tôi kết hôn". Only the longer family
        # relationship identifies whose wedding it is.
        events = [event for event in events if not any(
            other[0] < event[0] and other[1] >= event[1] for other in events)]
        if events or outside:
            events.extend(outside)
            events.sort()
            refs = tuple(dict.fromkeys(f"{LABOR}#d115-{clause}" for _, _, clauses, _ in events for clause in clauses))
            lines = [answer if len(events) == 1 else f"{i}. {answer}" for i, (_, _, _, answer) in enumerate(events, 1)]
            if len(events) > len(outside):
                lines.append("Bạn cần thông báo cho công ty khi nghỉ theo khoản 1 hoặc khoản 2 Điều 115.")
            key = "other_family_leave" if len(outside) == len(events) else "family_leave"
            return LookupTopic(key, "", (), "\n\n".join(lines), exact_chunk_ids=refs)
    for event, clause, answer in _FAMILY_QUESTIONS:
        if re.fullmatch(rf"(?:(?:neu|khi) )?{event} (?:thi )?{_LEAVE_QUESTION}|"
                        rf"{_LEAVE_QUESTION} (?:khi|neu|vi) {event}", text):
            return LookupTopic("family_leave", "", (), answer + " Bạn cần thông báo cho công ty về ngày nghỉ.",
                               exact_chunk_ids=(f"{LABOR}#d115-{clause}",))
    return None


_TRIAL = rf"(?:{_PERSON} )?(?:(?:dang|trong thoi gian|trong khi|khi dang) )?thu viec"
_QUIT = rf"(?:{_PERSON} )?(?:(?:muon|xin|tu) )?(?:nghi(?: viec| ngang| ngay)?|cham dut hop dong thu viec)"
_NOTICE_QUESTION = (rf"(?:{_PERSON} )?(?:co )?(?:(?:can|phai) )?bao truoc"
                    r"(?: (?:cho )?(?:cong ty|nguoi su dung lao dong))? (?:it nhat |toi thieu )?(?:khong|may ngay|bao nhieu ngay|bao lau)")
_TRIAL_EXIT = re.compile(
    rf"(?:{_TRIAL} (?:ma |neu )?{_QUIT}|{_QUIT} (?:khi|trong khi|trong thoi gian) {_TRIAL})"
    rf" (?:thi )?{_NOTICE_QUESTION}"
)
_CONTRACT = (rf"(?:{_PERSON} )?(?:(?:da |dang )?(?:ky|co|lam (?:viec )?theo) )?(?:hop dong(?: lao dong)?|hdld) "
             r"(?P<term>khong (?:xac dinh|co) thoi han|(?:xac dinh thoi han )?(?:co thoi han |thoi han )?"
             r"(?:(?P<under>duoi 12 thang)|(?P<middle>tu (?:du )?12(?: thang)? den (?:du )?36 thang)|"
             r"(?:dung )?(?P<count>\d{1,2}) (?P<unit>thang|nam)))")
_LEAVE_JOB = (rf"(?:{_PERSON} )?(?:(?:muon|xin|tu) )?(?:(?:don phuong|chu dong) )?(?:nghi viec|nghi han|nghi(?= theo quyen thong thuong)|cham dut(?: (?:hop dong(?: lao dong)?|hdld)|(?= theo quyen thong thuong)))"
              r"(?: (?:theo (?:quyen|quy dinh)|trong truong hop) thong thuong)?")
_RESIGNATION = re.compile(rf"{_CONTRACT} (?:(?:neu|khi) )?{_LEAVE_JOB} (?:thi )?{_NOTICE_QUESTION}")


# Article 7(1) defines particular roles, not entire industries. In particular,
# working for an airline or on a vessel alone does not establish eligibility.
_SPECIAL_NOTICE_ROLES = (
    (r"(?:thanh vien )?to lai tau bay|phi cong", "a", "thành viên tổ lái tàu bay"),
    (r"(?:nhan vien |ky thuat vien )?(?:ky thuat )?bao duong tau bay", "a", "nhân viên kỹ thuật bảo dưỡng tàu bay"),
    (r"(?:nhan vien )?sua chua chuyen nganh hang khong", "a", "nhân viên sửa chữa chuyên ngành hàng không"),
    (r"(?:nhan vien )?(?:dieu do(?: khai thac)?|khai thac) bay", "a", "nhân viên điều độ, khai thác bay"),
    (r"nguoi quan ly doanh nghiep(?: theo (?:quy dinh cua )?luat doanh nghiep)?", "b", "người quản lý doanh nghiệp theo luật"),
    (r"thuyen vien (?:thuoc thuyen bo )?(?:lam viec )?tren tau viet nam (?:dang )?hoat dong o nuoc ngoai|"
     r"thuyen vien (?:duoc |do )?doanh nghiep viet nam cho thue lai (?:lam viec )?tren tau bien nuoc ngoai",
     "c", "thuyền viên thuộc trường hợp quy định tại điểm c khoản 1 Điều 7"),
)
_SPECIAL_NOTICE_GROUP = r"\b(?:thuoc (?:nhom )?)?(?:nganh nghe|nganh|nghe|cong viec)(?: cong viec)? dac thu\b"


def notice_occupation(text: str) -> tuple[re.Match, str, str] | None:
    for pattern, point, label in _SPECIAL_NOTICE_ROLES:
        match = re.search(rf"\b(?:{pattern})\b", text)
        if match:
            return match, point, label
    group = re.search(_SPECIAL_NOTICE_GROUP, text)
    if group:
        return group, "", "người lao động làm công việc thuộc nhóm đặc thù"
    return None


def _employee_notice_case(text: str) -> tuple[re.Match, tuple[str, str] | None] | None:
    """Account for all substantive wording before selecting a contract and notice regime."""
    if "bao truoc" not in text:
        return None
    terms = list(re.finditer(_CONTRACT, text))
    if len(terms) != 1:
        return None
    term = terms[0]
    remainder = text[:term.start()] + " " + text[term.end():]
    occupation = notice_occupation(remainder)
    role = None
    if occupation:
        span, point, label = occupation
        role = point, label
        remainder = remainder[:span.start()] + " " + remainder[span.end():]
        remainder = re.sub(_SPECIAL_NOTICE_GROUP, " ", remainder)
    if not role and not re.search(r"\b(?:nguoi lao dong|nld|toi|em|minh|xin nghi viec)\b", text):
        return None
    notice = rf"(?:thoi han |thoi gian |so ngay )?(?:{_NOTICE_QUESTION}|bao truoc (?:it nhat |toi thieu )?la (?:bao lau|may ngay|bao nhieu ngay))"
    remainder, asked = re.subn(rf"\b{notice}\b", " ", remainder, count=1)
    remainder, resigned = re.subn(rf"\b{_LEAVE_JOB}\b", " ", remainder, count=1)
    remainder = re.sub(r"\b(?:(?:lam(?: viec)?|nhan vien) van phong|(?:vi|de) (?:muon )?doi viec|"
                       r"(?:binh|thong) thuong)\b", " ", remainder)
    if asked and resigned and re.fullmatch(r"(?:\s+|\b(?:de|voi|neu|khi|thi|toi|em|minh|la|ky|co|theo|nguoi lao dong|nld)\b)*", remainder):
        return term, role
    return None


_INFANT_CARE = re.compile(r"\b(?:nuoi (?:con|be)(?: nho)?|con (?:toi|em|minh)) "
                          r"(?:(?:duoi |chua (?:du |tron )?)(?:12 thang|mot tuoi|1 tuoi)|(?:0?[1-9]|10|11) thang)\b")


def womens_paid_break(query: str, text: str) -> LookupTopic | None:
    menstruation = bool(re.search(r"hanh kinh|den ky kinh|ky kinh nguyet", text))
    infant = bool(_INFANT_CARE.search(text))
    if menstruation == infant or not re.search(r"nghi|phut|cho con bu|vat sua", text):
        return None
    if re.search(r"lao dong nam|la bo|nguoi cha|mang thai|khong (?:con |phai )?nuoi|lam them|tang ca|"
                 r"nghi (?:viec|phep|hang nam|om dau|thai san)|ky luat|sa thai|khieu nai|boi thuong|xu phat|"
                 r"bhxh|bao hiem|noi an|phong va trang thiet bi|tang luong|tien thuong|"
                 r"nghi (?:ca ngay|may ngay)|toan bo ngay|vang mat", text):
        return None
    clause, minutes = (3, 30) if menstruation else (4, 60)
    law = f"{DECREE}#d80-k{clause}"
    ids = [f"{LABOR}#d137-k4", law + "-a"]
    guide = ("Trong thời gian hành kinh, lao động nữ được **nghỉ 30 phút mỗi ngày trong giờ làm việc "
             "và hưởng đủ tiền lương theo hợp đồng lao động**. Bạn và công ty thỏa thuận số ngày có giờ "
             "nghỉ phù hợp với nhu cầu thực tế, ít nhất **3 ngày làm việc mỗi tháng**. Bạn thông báo cho "
             "công ty thời điểm nghỉ cụ thể của tháng đó." if menstruation else
             "Lao động nữ đang nuôi con dưới 12 tháng tuổi được **nghỉ 60 phút mỗi ngày trong giờ làm việc "
             "và hưởng đủ tiền lương theo hợp đồng lao động**. Bạn có thể dùng thời gian này để cho con bú, "
             "vắt sữa, trữ sữa hoặc nghỉ ngơi.")
    works_in_break = re.search(r"khong (?:co nhu cau |muon |su dung |dung )?nghi|van lam viec|lam viec thay vi nghi|lam bu", text)
    overview = bool(re.search(r"quyen loi (?:nghi|trong)|che do nghi ngoi", text))
    if works_in_break or overview:
        alternative = (f"Nếu bạn không có nhu cầu nghỉ {minutes} phút và công ty đồng ý để bạn làm việc trong "
                 "thời gian đó, **bạn được trả thêm tiền lương theo công việc thực tế đã làm**, ngoài tiền "
                 "lương bạn vẫn được hưởng cho thời gian nghỉ theo luật.")
        if menstruation:
            alternative += " Thời gian làm việc này không tính vào thời giờ làm thêm."
        guide = f"{guide}\n\n{alternative}" if overview else alternative
        ids.append(law + "-c")
    elif re.search(r"linh hoat|gop (?:gio|phut)|doi (?:gio|lich) nghi", text):
        guide += " Nếu cần nghỉ linh hoạt hơn, bạn có thể thỏa thuận với công ty để bố trí giờ nghỉ phù hợp."
        ids.append(law + "-b")
    guide += f" Căn cứ là khoản 4 Điều 137 Bộ luật Lao động và khoản {clause} Điều 80 Nghị định 145/2020/NĐ-CP."
    return LookupTopic("womens_paid_break", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def nursing_child_scheduling(query: str, text: str) -> LookupTopic | None:
    if not _INFANT_CARE.search(text):
        return None
    if (_has_separate_requests(query) or re.search(
            r"mang thai|co thai|co bau|khong (?:con |phai )?nuoi|tien|luong|gioi han|bao nhieu|bao lau|may gio|toi da\b|nghi giua|"
            r"cho (?:con )?bu|phut|xu phat|ky luat|sa thai|cham dut|khieu nai|boi thuong|"
            r"tro cap|bhxh|thien tai|su co|quoc phong|khan cap", text)):
        return None
    activities = [activity for pattern, activity in (
        (r"lam them|tang ca", "làm thêm giờ"),
        (r"ban dem|ca dem|lam dem", "làm việc ban đêm"),
        (r"cong tac xa", "đi công tác xa"),
    ) if re.search(pattern, text)]
    if not activities:
        return None
    work = ", ".join(activities)
    return LookupTopic("nursing_child_scheduling", "", (),
                       f"**Khi bạn đang nuôi con dưới 12 tháng tuổi, công ty chỉ được bố trí bạn {work} "
                       "nếu bạn đồng ý.** Bạn có quyền từ chối yêu cầu đó theo điểm b khoản 1 Điều 137 "
                       "Bộ luật Lao động.", applicability_query=query,
                       exact_chunk_ids=(f"{LABOR}#d137-k1-b",))


def pregnancy_scheduling(text: str) -> LookupTopic | None:
    if not (re.search(r"mang thai|co thai|co bau", text) and
            re.search(r"ban dem|ca dem|lam dem|lam them|tang ca|cong tac xa", text)):
        return None
    if re.search(r"tien luong|tinh luong|muc luong|xu phat|boi thuong|nghi huu|thai san bao lau|"
                 r"tro cap|cham dut|sa thai|nuoc ngoai|bhxh|khieu nai|thoi hieu|thu tuc|giam gio|"
                 r"nghi giua|gioi han|theo tuan|sao thai|say thai|da sinh|khong (?:con |he )?(?:mang thai|co thai|co bau)", text):
        return None
    month = re.search(r"(?:mang thai|co thai|co bau)(?: o| sang| den| duoc)? (?:thang (?:thu )?([1-9])|([1-9]) thang)\b", text)
    advanced = month and int(month[1] or month[2]) >= 7 and not re.search(r"chua (?:den|du)|khoang|hoac|duoi", text[:month.end()])
    restriction = ("Với tháng thai kỳ bạn nêu, **công ty không được bố trí bạn làm ban đêm, làm thêm giờ "
                   "hoặc đi công tác xa**, kể cả khi bạn đồng ý."
                   if advanced else
                   "Công ty không được bố trí bạn làm ban đêm, làm thêm giờ hoặc đi công tác xa từ tháng thứ 7 "
                   "của thai kỳ, hoặc từ tháng thứ 6 nếu bạn làm việc ở vùng cao, vùng sâu, vùng xa, biên giới hoặc hải đảo.")
    restriction += (" Điểm a khoản 1 Điều 137 Bộ luật Lao động bảo vệ người đang mang thai. "
                    "Điểm b cho phép người đang nuôi con dưới 12 tháng tuổi đồng ý làm các công việc này, "
                    "nhưng sự đồng ý đó không làm mất quyền được bảo vệ khi thai kỳ đã đạt mốc tại điểm a.")
    provisions = [(LABOR, 137, (1,))]
    points = [f"{LABOR}#d137-k1-a", f"{LABOR}#d137-k1-b"]
    if re.search(r"ngoai le|bat ky ngay nao|truong hop khan cap|lenh dong vien|thien tai|khong duoc tu choi", text):
        from rag.overtime_rates import _CONSENT_EXCEPTIONS
        restriction = ("**Khi nào người lao động không được từ chối làm thêm?** Thông thường, công ty cần sự đồng ý của "
                       "người lao động theo điểm a khoản 2 Điều 107. " + _CONSENT_EXCEPTIONS +
                       "\n\n**Khi xếp lịch cho người mang thai hoặc nuôi con nhỏ.** " + restriction)
        points.extend((f"{LABOR}#d107-k2-a", f"{LABOR}#d108", f"{LABOR}#d108-k1", f"{LABOR}#d108-k2"))
    if "ky luat" in text:
        restriction = ("1. **Lịch làm việc.** " + restriction + "\n\n"
                       "2. **Kỷ luật lao động.** Trong thời gian bạn mang thai, công ty **không được xử lý kỷ luật lao động**. "
                       "Quy định này cũng áp dụng khi người lao động nghỉ thai sản hoặc nuôi con dưới 12 tháng tuổi "
                       "(điểm d khoản 4 Điều 122).")
        provisions.append((LABOR, 122, (4,)))
        points.append(f"{LABOR}#d122-k4-d")
    return LookupTopic("pregnancy_scheduling", "", tuple(provisions), restriction, exact_chunk_ids=tuple(points))


def notice_for_case(text: str) -> LookupTopic | None:
    if "bao truoc" not in text or not re.search(r"may ngay|bao nhieu ngay|bao lau", text):
        return None
    employer = bool(re.search(r"doanh nghiep|cong ty|nguoi su dung lao dong", text)
                    and re.search(r"thuong xuyen khong hoan thanh", text))
    employee = bool(re.search(r"(?:toi|em|minh).{0,30}(?:xin|muon|tu) (?:don )?nghi (?:viec|de (?:sang|chuyen sang) "
                              r"(?:cho|cong ty|noi lam) moi)|nop don (?:xin )?nghi viec", text))
    if employee == employer or re.search(r"thu viec|trai luat|sai luat|sa thai|nghi ngay|no luong|dieu chuyen|thai san|mang thai|"
                                         r"khong bao truoc|tien luong|tai nan|boi thuong|tro cap|phi dao tao|khieu nai|chot so|dac thu", text):
        return None
    contract = r"(?:hop dong(?: lao dong)?|hdld)(?: (?:cua (?:toi|em|minh)|toi da ky))? "
    term = re.search(contract + r"(?:(?:xac dinh thoi han|co thoi han|thoi han)(?: la)? )?(\d{1,2}) (thang|nam)\b", text)
    indefinite = bool(re.search(contract + r"(?:khong xac dinh|vo) thoi han", text))
    if term and indefinite:
        return None
    article = 36 if employer else 35
    clause = 2 if employer else 1
    refs = [(LABOR, article, (clause,)), (DECREE, 7, ())]
    reason = ""
    if employer:
        reason = (" Công ty phải đánh giá việc thường xuyên không hoàn thành công việc theo quy chế quy định tại "
                  "điểm a khoản 1 Điều 36. Nếu nơi làm việc có tổ chức đại diện người lao động tại cơ sở, công ty "
                  "phải tham khảo ý kiến tổ chức đó khi ban hành quy chế.")
    else:
        refs.append((LABOR, 35, (2,)))
        reason = " Nếu bạn có căn cứ nghỉ ngay theo khoản 2 Điều 35, bạn được nghỉ việc không cần báo trước."
    subject = "Công ty" if employer else "Bạn"
    if term or indefinite:
        months = int(term[1]) * (12 if term[2] == "nam" else 1) if term else 0
        if term and not 1 <= months <= 36:
            return None
        days = "45 ngày" if indefinite else "30 ngày" if months >= 12 else "3 ngày làm việc"
        lead = f"{subject} phải báo trước ít nhất **{days}** nếu công việc thuộc nhóm thông thường."
        ask = ""
    else:
        lead = (f"{subject} phải căn cứ vào loại hợp đồng để xác định thời hạn báo trước. Với công việc thông thường, "
                "thời hạn tối thiểu là **45 ngày** nếu hợp đồng không xác định thời hạn, **30 ngày** nếu hợp đồng "
                "từ đủ 12 đến 36 tháng, và **3 ngày làm việc** nếu hợp đồng dưới 12 tháng.")
        ask = "Hợp đồng không xác định thời hạn hay có thời hạn bao nhiêu tháng, và người lao động làm công việc gì?"
    return LookupTopic("notice_case", "", tuple(refs), lead + reason +
                       " Một số ngành, nghề đặc thù áp dụng thời hạn riêng theo Điều 7 Nghị định 145/2020/NĐ-CP.",
                       exact_chunk_ids=(f"{LABOR}#d36-k1-a",) if employer else (), clarification=ask)


def immediate_resignation_topic(text: str) -> LookupTopic | None:
    """Select the right to leave only for a question about resignation and notice."""
    if not re.search(r"\b(?:nghi (?:viec|ngay|luon|lap tuc|(?:ma )?khong (?:can )?bao truoc)|"
                     r"moi (?:duoc )?nghi|don phuong cham dut)\b", text):
        return None
    approval = re.search(r"(?:duyet|ky|chap nhan) don|phe duyet|(?:sep|giam doc|cong ty).{0,20}(?:chap thuan|dong y cho nghi)", text)
    if (approval and re.search(r"don phuong|(?:toi|em|minh|nguoi lao dong).{0,30}(?:xin|muon|quyen) nghi viec", text)
            and not re.search(r"thu viec|nghi phep|tam hoan|thai san|boi thuong|sa thai|thoa thuan cham dut|hop dong dao tao|nuoc ngoai", text)):
        guide = ("**Bạn có quyền đơn phương chấm dứt hợp đồng lao động.** Khi thực hiện theo khoản 1 Điều 35 "
                 "Bộ luật Lao động, bạn không cần nêu lý do hay chờ giám đốc duyệt đơn. Bạn phải thông báo cho "
                 "người sử dụng lao động đúng thời hạn.")
        refs = [f"{LABOR}#d35-k1", f"{LABOR}#d35-k1-d", f"{LABOR}#d35-k2"]
        if re.search(r"khong xac dinh thoi han|vo thoi han", text):
            guide += " Với hợp đồng không xác định thời hạn và công việc thông thường, bạn phải báo trước **ít nhất 45 ngày**."
            refs.append(f"{LABOR}#d35-k1-a")
        else:
            guide += (" Với công việc thông thường, thời hạn tối thiểu là 45 ngày cho hợp đồng không xác định thời hạn, "
                      "30 ngày cho hợp đồng từ đủ 12 đến 36 tháng và 3 ngày làm việc cho hợp đồng dưới 12 tháng.")
            refs.extend(f"{LABOR}#d35-k1-{p}" for p in "abc")
        guide += ("\n\nMột số ngành, nghề đặc thù có thời hạn báo trước riêng. Nếu bạn thuộc một trong các trường hợp "
                  "tại khoản 2 Điều 35, bạn được nghỉ ngay mà không cần báo trước.")
        return LookupTopic("resignation_approval", "", (), guide, exact_chunk_ids=tuple(refs))
    if (re.search(r"\b(?:nguoi lao dong|nld|toi|em|minh)\b", text)
            and re.search(r"(?:chung minh|neu|dua ra|phai co|can co) (?:mot trong cac |mot )?ly do", text)
            and re.search(r"khoan 2 dieu 35|ly do (?:dac biet|de nghi viec)|khong can (?:neu )?ly do", text)
            and not re.search(r"chu doanh nghiep|nguoi su dung lao dong|nguoc dai|cham luong|sa thai|"
                              r"boi thuong|tranh chap|trong don|duoc phep|\d+ thang", text)):
        return LookupTopic("ordinary_resignation_right", "", (),
                           "**Bạn có quyền chủ động nghỉ việc mà không phải chứng minh một lý do đặc biệt.** "
                           "Khi dùng quyền này theo khoản 1 Điều 35 Bộ luật Lao động, bạn phải báo trước cho "
                           "công ty đủ thời gian áp dụng cho loại hợp đồng và công việc của mình.\n\n"
                           "Khoản 2 Điều 35 áp dụng khi bạn muốn **nghỉ ngay, không cần báo trước**. "
                           "Khi đó, việc nghỉ phải thuộc một trong những trường hợp được khoản này quy định.",
                           exact_chunk_ids=(f"{LABOR}#d35-k1", f"{LABOR}#d35-k2"))
    if re.search(r"boi thuong|thu tuc|xu phat|xu ly|muc phat|to cao|to giac|khieu nai|hinh su|"
                 r"bang chung|chung cu|tro cap|tien luong|ky luat|sa thai|(?:khong|chua) (?:he )?bi", text):
        return None
    employer = r"(?:nguoi su dung lao dong|nsdld|chu (?:doanh nghiep|xuong)|cong ty)"
    asks_notice = re.search(r"bao truoc|nghi ngay|nghi lap tuc|cham dut (?:(?:hdld|hop dong(?: lao dong)?) )?(?:ngay|lap tuc)", text)
    if ("mang thai" in text and re.search(r"dieu 138|thai nhi", text)
            and (employee_initiates_exit(text) or asks_notice)
            and not re.search(r"chua mang thai|khong (?:con )?mang thai|tam hoan|thai san|"
                              rf"{employer} (?:muon |co quyen |duoc )?(?:cho nghi|(?:don phuong )?cham dut)", text)):
        return LookupTopic("pregnancy_resignation", "", (),
                           "Lao động nữ mang thai **có quyền đơn phương chấm dứt hợp đồng** nếu cơ sở khám bệnh, chữa bệnh "
                           "có thẩm quyền xác nhận việc tiếp tục làm việc sẽ ảnh hưởng xấu tới thai nhi (khoản 1 Điều 138). "
                           "Người lao động vẫn phải **thông báo cho công ty và gửi kèm xác nhận đó**, nhưng không phải "
                           "chờ hết thời hạn báo trước thông thường (điểm đ khoản 2 Điều 35).",
                           exact_chunk_ids=(f"{LABOR}#d35-k2-đ", f"{LABOR}#d138-k1"))
    if not asks_notice:
        return None
    if (re.search(r"\bdu tuoi (?:nghi|ve) huu\b", text) and re.search(r"\b(?:nguoi lao dong|nld|toi|em|minh)\b", text)
            and not re.search(r"chua du|sap du|chua den|nghi som|dong bhxh|dieu kien huong|bao nhieu tuoi|"
                              rf"{employer} (?:muon |co quyen |duoc )?(?:don phuong |cho )?(?:nghi|cham dut)", text)):
        return LookupTopic("retirement_resignation", "", (),
                           "Khi đã đủ tuổi nghỉ hưu theo Điều 169, **bạn được đơn phương chấm dứt hợp đồng lao động "
                           "mà không cần báo trước**, trừ trường hợp bạn và công ty có thỏa thuận khác. "
                           "Vì vậy, bạn cần đối chiếu thỏa thuận với công ty khi thực hiện quyền này theo điểm e "
                           "khoản 2 Điều 35 Bộ luật Lao động.", exact_chunk_ids=(f"{LABOR}#d35-k2-e",))
    if re.search(rf"{employer} (?:da )?(?:cung cap|dua ra) thong tin (?:khong trung thuc|gian doi|sai su that)", text):
        return LookupTopic("misleading_recruitment_resignation", "", (),
                           "**Bạn có quyền nghỉ việc mà không cần báo trước** nếu công ty cung cấp thông tin không "
                           "trung thực về nội dung phải thông báo khi giao kết hợp đồng và việc đó ảnh hưởng đến việc "
                           "thực hiện hợp đồng của bạn (điểm g khoản 2 Điều 35 Bộ luật Lao động). Chẳng hạn, thông tin "
                           "về công việc, địa điểm làm việc và tiền lương đều thuộc phạm vi khoản 1 Điều 16.",
                           exact_chunk_ids=(f"{LABOR}#d35-k2-g", f"{LABOR}#d16-k1"))
    abuse = r"(?:nguoc dai|danh (?:dap|toi|em|minh|nguoi lao dong)|nhuc ma|cuong buc lao dong)"
    abuse_by_employer = re.search(rf"\b{employer} (?:da |dang |thuong xuyen |co (?:loi noi|hanh vi) )*{abuse}\b", text)
    if re.search(r"\bbi cuong buc lao dong\b", text) and not abuse_by_employer:
        return LookupTopic("forced_labor_resignation", "", (),
                           "**Bạn có quyền chấm dứt hợp đồng ngay mà không cần báo trước.** "
                           "Việc bạn bị cưỡng bức lao động là căn cứ nghỉ việc theo điểm c khoản 2 Điều 35 Bộ luật "
                           "Lao động. Bạn không phải tiếp tục làm việc thêm để chờ hết thời hạn báo trước thông thường.",
                           exact_chunk_ids=(f"{LABOR}#d35-k2-c",))
    if abuse_by_employer:
        return LookupTopic("mistreatment_resignation", "", (),
                           "**Bạn có thể nghỉ việc ngay, không cần chờ hết thời hạn báo trước.** Theo điểm c khoản 2 "
                           "Điều 35 Bộ luật Lao động, bạn có quyền này khi bị người sử dụng lao động ngược đãi, đánh đập, "
                           "nhục mạ, có hành vi ảnh hưởng đến sức khỏe, nhân phẩm, danh dự của bạn hoặc khi bạn bị cưỡng bức lao động.",
                           exact_chunk_ids=(f"{LABOR}#d35-k2-c",))
    if re.search(r"\bbi (?:(?:quan ly|nguoi quan ly|cap tren|dong nghiep|giam doc|sep)(?: truc tiep)? )?"
                 r"quay roi tinh duc (?:tai|o) (?:noi lam viec|cho lam)\b", text):
        if re.search(UNPAID_WAGE, text):
            return LookupTopic("harassment_and_wage_resignation", "", (),
                "**Bạn có quyền nghỉ việc ngay, không cần báo trước.** Mỗi sự việc bạn nêu có căn cứ riêng.\n\n"
                "1. Nếu bạn bị quấy rối tình dục tại nơi làm việc, riêng việc này đã cho bạn quyền nghỉ ngay "
                "theo điểm d khoản 2 Điều 35 Bộ luật Lao động.\n\n"
                "2. Công ty trả thiếu lương hoặc trả lương trễ hạn cũng là căn cứ theo điểm b khoản 2 Điều 35. "
                "Riêng việc trả chậm do bất khả kháng có ngoại lệ tại khoản 4 Điều 97 nếu công ty đã tìm mọi "
                "biện pháp khắc phục mà vẫn không thể trả đúng hạn. Ngoại lệ này không làm mất quyền nghỉ "
                "do bị quấy rối.",
                exact_chunk_ids=(f"{LABOR}#d35-k2-d", f"{LABOR}#d35-k2-b", f"{LABOR}#d97-k4"))
        return LookupTopic("harassment_resignation", "", (),
                           "**Bạn có quyền nghỉ việc ngay, không cần báo trước** nếu bị quấy rối tình dục tại nơi làm việc. "
                           "Điểm d khoản 2 Điều 35 Bộ luật Lao động cho phép người lao động đơn phương chấm dứt hợp đồng "
                           "trong trường hợp này.", exact_chunk_ids=(f"{LABOR}#d35-k2-d",))
    return None


def _notice_term_details(match: re.Match) -> tuple[str, str, str, int | None] | None:
    if match["under"]:
        return "hợp đồng có thời hạn dưới 12 tháng", "03 ngày làm việc", "c", None
    if match["middle"]:
        return "hợp đồng có thời hạn từ đủ 12 đến 36 tháng", "30 ngày", "b", None
    if match["count"] is None:
        return "hợp đồng không xác định thời hạn", "45 ngày", "a", None
    months = int(match["count"]) * (12 if match["unit"] == "nam" else 1)
    if not 1 <= months <= 36:
        return None
    days, point = ("30 ngày", "b") if months >= 12 else ("03 ngày làm việc", "c")
    return f"hợp đồng {months} tháng", days, point, months


def notice_contract(text: str) -> tuple[str, str, str, int | None] | None:
    terms = list(re.finditer(_CONTRACT, text))
    return _notice_term_details(terms[0]) if len(terms) == 1 else None


def ordinary_notice_point(text: str) -> str | None:
    """A stated contract term selects one of three mutually exclusive general notice periods."""
    if "bao truoc" not in text or not re.search(r"theo (?:quyen|quy dinh) thong thuong|trong truong hop thong thuong|"
                                               r"(?:lam(?: viec)?|nhan vien) van phong", text):
        return None
    if (not re.search(_LEAVE_JOB, text) or notice_occupation(text) or re.search(r"nganh nghe|dac thu|sa thai|cong ty (?:muon|cho)|"
            r"nguoi su dung lao dong (?:muon|don phuong)|boi thuong|thu viec|khong can bao truoc|so sanh", text)):
        return None
    details = notice_contract(text)
    return details[2] if details else None


def reported_notice_period(text: str) -> LookupTopic | None:
    calendar_question = bool(re.search(r"ngay (?:theo )?lich|ngay nghi (?:hang tuan|cuoi tuan)|deu la ngay nghi", text)
                             and re.search(r"duoc khong|hay khong|co the|co tinh|co du", text))
    if not ("bao truoc" in text and (calendar_question or re.search(r"dung (?:phap )?luat|hop le|hop phap|da du|dung quy dinh|du chua", text))
            and re.search(r"\b(?:toi|em|minh|nguoi lao dong|nld)\b", text) and re.search(r"nghi viec|don phuong cham dut", text)):
        return None
    ordinary = re.sub(r"\bkhong (?:lam|thuoc) (?:nhom )?(?:nganh nghe|nghe|cong viec)(?: cong viec)? dac thu\b", "", text)
    if re.search(r"dac thu|tau bay|phi cong|thuyen vien|quan ly doanh nghiep|thu viec|cham luong|nghi ngay|"
                 r"boi thuong|tro cap|khau tru|nghi phep|khong (?:can )?bao truoc|chua (?:he )?bao truoc|"
                 r"cong ty (?:da |muon |don phuong )?(?:cho nghi|cham dut)|nguoi su dung lao dong (?:da |don phuong )?cham dut", ordinary):
        return None
    periods = re.findall(r"\bbao truoc (?:cho cong ty )?(?:du |chi |duoc )?(\d{1,3}) ngay( lam viec)?\b", text)
    if len(periods) != 1:
        return None
    details = notice_contract(text)
    if not details:
        return None
    contract, days, point, _ = details
    number, working = periods[0]
    count, minimum = int(number), int(days.split()[0])
    basis = f"Với {contract} và công việc thông thường, điểm {point} khoản 1 Điều 35 yêu cầu báo trước ít nhất {days}."
    if point == "c" and not working and count >= minimum:
        if re.search(r"(?:ca (?:ba|\d+) ngay )?deu la ngay nghi", text):
            answer = ("**Không.** Nếu toàn bộ thời gian bạn định báo trước đều là ngày nghỉ theo lịch làm việc "
                      "thì bạn chưa có đủ 03 ngày làm việc để báo trước. " + basis)
        else:
            answer = "Cần kiểm tra trong khoảng báo trước có đủ 03 ngày làm việc hay không. " + basis
    elif point != "c" and working and count < minimum:
        answer = basis + " Để đối chiếu thời hạn tính bằng ngày theo lịch, cần biết ngày báo trước và ngày nghỉ."
    else:
        sufficient = "đủ" if count >= minimum else "chưa đủ"
        unit = "ngày làm việc" if working else "ngày"
        answer = f"Xét riêng thời hạn báo trước, **{count} {unit} là {sufficient}**. " + basis
    return LookupTopic("reported_notice_period", "", (), answer, exact_chunk_ids=(f"{LABOR}#d35-k1-{point}",))


def unlawful_exit_consequences(text: str) -> LookupTopic | None:
    funded_training = (r"duoc (?:cong ty|doanh nghiep|nguoi su dung lao dong) (?:chi (?:tra )?(?:chi )?phi|"
                       r"chi tra|tai tro|cu di) (?:dao tao|hoc)(?: theo hop dong dao tao(?: nghe)?)? (?:roi|sau do) ")
    if not re.search(rf"\b(?:nguoi lao dong|nld|toi|em|minh) (?:{funded_training})?(?:da |tu )?(?:don phuong cham dut|nghi viec)"
                     r"(?: (?:hdld|hop dong(?: lao dong)?))? trai (?:phap )?luat\b", text):
        return None
    if re.search(r"nghi phep|khieu nai|khoi kien|lai suat|thoi hieu|muc phat|xu phat|thu tuc|"
                 r"bao hiem that nghiep|mat viec|khau tru|\d+ (?:trieu|dong|nghin|ngay)", text):
        return None
    general = bool(re.search(r"hau qua|(?:nghia vu|trach nhiem) (?:gi|nao)|phai thuc hien nhung gi", text))
    requested = []
    known_severance = re.search(r"\bngoai (?:viec |khoan )?(?:khong (?:duoc )?(?:huong )?|mat )?tro cap thoi viec\b", text)
    if (general or "tro cap thoi viec" in text) and not known_severance:
        requested.append(("Trợ cấp thôi việc", "Theo khoản 1 Điều 40, khi người lao động đơn phương chấm dứt hợp đồng "
                          "trái pháp luật, **người lao động không được hưởng trợ cấp thôi việc**.", (f"{LABOR}#d40-k1",)))
    if general or re.search(r"boi thuong|den bu|nua thang (?:tien )?luong", text):
        requested.append(("Tiền bồi thường", "Theo khoản 2 Điều 40, khoản bồi thường cơ bản cho công ty là "
                          "**nửa tháng tiền lương theo hợp đồng lao động**. Nếu người lao động báo trước thiếu ngày, "
                          "người lao động còn phải bồi thường khoản tiền bằng **tiền lương theo hợp đồng của những "
                          "ngày thiếu báo trước**.", (f"{LABOR}#d40-k2",)))
    if general or re.search(r"chi phi dao tao|tien dao tao|hoan (?:tra|lai) hoc phi", text):
        requested.append(("Chi phí đào tạo", "Theo khoản 3 Điều 40, người lao động phải hoàn trả chi phí đào tạo "
                          "thuộc Điều 62 cho công ty nếu có phát sinh. Để xác định số tiền, cần đối chiếu thỏa thuận "
                          "về chi phí và trách nhiệm hoàn trả trong hợp đồng đào tạo với các khoản chi thực tế có "
                          "chứng từ hợp lệ theo khoản 3 Điều 62.", (f"{LABOR}#d40-k3", f"{LABOR}#d62-k2-d", f"{LABOR}#d62-k3")))
    if not requested:
        return None
    body = requested[0][1] if len(requested) == 1 else "\n\n".join(
        f"{i}. **{title}.** {answer}" for i, (title, answer, _) in enumerate(requested, 1))
    return LookupTopic("unlawful_exit_consequences", "", (), body,
                       exact_chunk_ids=tuple(cid for _, _, cids in requested for cid in cids))


def paid_annual_leave(query: str, text: str) -> LookupTopic | None:
    leave = r"(?:nghi (?:phep nam|hang nam)|ngay phep(?: nam| thuong nien)?|phep (?:nam|thuong nien|ton))"
    if not re.search(rf"\b{leave}\b", text) or _has_separate_requests(query):
        return None
    if (re.search(r"nghi gop|gop (?:so )?(?:ngay )?(?:nghi (?:hang nam|phep)|phep)|"
                  r"nghi (?:thanh|lam|chia (?:thanh|lam)) nhieu (?:lan|dot)", text)
            and not re.search(r"tien|thoi viec|mat viec|cham dut|doi (?:sang|ra)|khieu nai|xu phat|thai san|bao hiem", text)):
        return LookupTopic("annual_leave_scheduling", "", (),
                           "Bạn và công ty có thể thỏa thuận chia phép năm thành nhiều đợt hoặc **nghỉ gộp tối đa "
                           "3 năm một lần**, theo khoản 4 Điều 113 Bộ luật Lao động. Ví dụ, nếu muốn dùng phép của "
                           "hai năm trong một đợt, bạn có thể đề nghị công ty thống nhất thời điểm nghỉ. Công ty có "
                           "trách nhiệm tham khảo ý kiến người lao động khi lập lịch nghỉ và thông báo trước cho họ.",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d113-k4",))
    if (re.search(r"lam them(?: gio)?|tang ca", text)
            and re.search(r"cong (?:don|them|vao)|quy doi|doi (?:ra|thanh)|tich luy|tang (?:so )?ngay phep|"
                          r"tinh (?:them|vao)|(?:duoc|co) them (?:(?:mot|\d+) )?(?:ngay )?phep", text)
            and not re.search(r"nghi bu|thanh toan|tien|luong|thoa uoc|cam ket|chinh sach|thoa thuan|"
                              r"con lai|da nghi|con bao nhieu|nghi om|bao hiem", text)):
        return LookupTopic("overtime_and_annual_leave", "", (),
                           "**Giờ làm thêm không tự làm tăng số ngày phép năm của bạn.** Ví dụ, làm thêm đủ "
                           "8 giờ không mặc nhiên cho bạn thêm 1 ngày phép. Theo Điều 113 và Điều 114 Bộ luật "
                           "Lao động, số ngày phép phụ thuộc vào công việc, đối tượng lao động và thâm niên. "
                           "Nếu bạn làm chưa đủ 12 tháng, khoản 1 Điều 66 Nghị định 145/2020/NĐ-CP tính phép "
                           "theo số tháng làm việc thực tế trong năm. Công thức này không cộng riêng từng giờ tăng ca.",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d113-k1", f"{LABOR}#d113-k2",
                                                                      f"{LABOR}#d114", f"{DECREE}#d66-k1"))
    exit_terms = r"(?:thoi viec|mat viec(?: lam)?|nghi viec(?! (?:huong che do|do om|rieng|khong (?:huong )?luong))|cham dut (?:hop dong|hdld))"
    negated_exit = rf"\b(?:chua|khong) (?:bi )?{exit_terms}\b"
    affirmative = re.sub(negated_exit, "", text)
    leaving = re.search(rf"\b{exit_terms}\b", affirmative)
    unused = re.search(r"\b(?:chua (?:nghi(?! viec)|dung|su dung)|con (?:du |lai )?(?:\d+(?: \d+)? ngay|phep)|"
                       r"(?:phep(?: nam)?|ngay nghi) (?:con|du|ton))\b", text)
    staying = re.search(negated_exit + r"|"
                        r"van (?:dang )?(?:lam viec|lam o|lam tai)|dang (?:lam tai|lam o) cong ty", text)
    future_exit = re.search(r"(?:khi|neu|sap|se|truoc khi) (?:toi |em |minh )?(?:nghi viec|thoi viec|mat viec|cham dut)", text)
    if (staying and unused and not future_exit and asks_leave_payment(text)
            and not re.search(r"da (?:thoi viec|nghi viec|cham dut)|bi mat viec|tro cap|bao hiem|khieu nai|"
                              r"thoa uoc|cam ket|thoa thuan (?:se |phai )?(?:tra|thanh toan)", affirmative)):
        return LookupTopic("unused_leave_during_employment", "", (),
                           "**Khi bạn vẫn làm việc ở công ty, công ty không bắt buộc phải đổi những ngày phép năm "
                           "còn lại thành tiền.** Khoản 3 Điều 113 Bộ luật Lao động yêu cầu thanh toán tiền lương "
                           "cho ngày phép chưa nghỉ khi người lao động thôi việc hoặc mất việc làm.\n\n"
                           "Bạn có thể đề nghị công ty bố trí cho nghỉ những ngày phép còn lại. Theo khoản 4 Điều 113, "
                           "hai bên có thể thỏa thuận nghỉ thành nhiều đợt hoặc nghỉ gộp tối đa 3 năm một lần.",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d113-k3", f"{LABOR}#d113-k4"))
    asks_pay = asks_leave_payment(text) or "luong" in text
    asks_outcome = re.search(r"giai quyet|xu ly|quyen loi|nhan (?:duoc )?gi|(?:thi|tinh) (?:sao|the nao)|"
                             r"(?:co |se )?(?:bi )?(?:mat|huy) (?:so )?(?:ngay )?phep|co (?:bi )?mat (?:khong|di)", text)
    if (leaving and (not staying or future_exit) and unused and (asks_pay or asks_outcome)
            and not re.search(r"khieu nai|khoi kien|xu phat|thoi han|cham tra|bao lau|tro cap|nghi huu|"
                              r"ky luat|bao hiem|trai (?:phap )?luat|\d+ (?:trieu|nghin|dong)", text)):
        if not asks_pay:
            guide = ("**Khi bạn thôi việc hoặc mất việc làm, công ty phải trả tiền lương cho những ngày phép năm "
                     "bạn chưa nghỉ.** Quyền này áp dụng cả khi bạn chưa dùng ngày phép nào và khi bạn mới nghỉ "
                     "một phần, theo khoản 3 Điều 113 Bộ luật Lao động.")
            remaining = re.search(r"\bcon (?:lai |du )?(\d+(?:[.,]\d+)?) ngay (?:nghi )?phep\b", fold_accents(query))
            if remaining:
                guide += f" Nếu bạn còn {remaining[1]} ngày phép, công ty phải trả tiền lương tương ứng với {remaining[1]} ngày đó."
            return LookupTopic("unused_annual_leave_entitlement", "", (), guide, applicability_query=query,
                               exact_chunk_ids=(f"{LABOR}#d113-k3",))
        guide = ("**Công ty phải trả tiền cho những ngày phép năm bạn chưa nghỉ khi thôi việc hoặc mất việc làm.** "
                 "Căn cứ là **tiền lương theo hợp đồng của tháng liền trước tháng bạn thôi việc hoặc mất việc**, "
                 "theo khoản 3 Điều 113 Bộ luật Lao động và khoản 3 Điều 67 Nghị định 145/2020/NĐ-CP.\n\n"
                 "Nếu hợp đồng quy định lương tháng, hãy lấy tiền lương hợp đồng của tháng liền trước chia cho "
                 "số ngày làm việc bình thường của tháng đó theo lịch công ty áp dụng, rồi nhân với số ngày phép "
                 "chưa nghỉ. Điểm a3 khoản 1 Điều 54 của nghị định quy định cách quy đổi lương tháng ra lương ngày.")
        return LookupTopic("unused_annual_leave_pay", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d113-k3", f"{DECREE}#d67-k3", f"{DECREE}#d54-k1-a3"))
    if (re.search(r"tam ung|ung (?:truoc )?(?:tien )?luong|nhan (?:tien )?luong truoc", text)
            and not re.search(r"nghi viec|thoi viec|cham dut|thai san|nghi om|khong luong|nghia vu|"
                              r"boi thuong|xu phat|khieu nai|tien lai|lai suat|\d+ (?:trieu|dong)", text)):
        guide = ("Khi bạn nghỉ phép năm mà chưa đến kỳ trả lương, **bạn có quyền được tạm ứng lương** theo khoản 5 "
                 "Điều 113 Bộ luật Lao động. Theo khoản 3 Điều 101, số tiền tạm ứng **ít nhất bằng tiền lương của "
                 "những ngày bạn nghỉ phép**.")
        days = re.search(r"\bnghi (?:phep(?: nam)? |hang nam )?(\d{1,2}) ngay\b", text)
        if days and int(days[1]) > 0:
            guide += f" Với {int(days[1])} ngày nghỉ phép, bạn được tạm ứng ít nhất bằng tiền lương của {int(days[1])} ngày đó."
        return LookupTopic("annual_leave_wage_advance", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d113-k5", f"{LABOR}#d101-k3"))
    if re.search(r"nghi viec|thoi viec|cham dut|chua (?:nghi|su dung|dung)|con (?:lai|du|thua)\b|phep ton|"
                 r"tru (?:vao |ngay )?phep|ep (?:nghi|dung)|(?:doi|huy|chuyen) (?:lich|ngay|phep)|"
                 r"muc dong|mien dong|bao nhieu (?:tien|ngay)|nghi khong (?:huong )?luong|"
                 r"thai san|tai nan|benh nghe nghiep|om truoc|ho so|thu tuc|xu phat|khieu nai", text):
        return None
    pay_ids = (f"{LABOR}#d113-k1", f"{LABOR}#d94-k1", f"{DECREE}#d67-k2")
    pay = ("Công ty trả nguyên lương cho những ngày bạn nghỉ phép năm. Mức lương dùng để trả là tiền lương theo "
           "hợp đồng lao động tại thời điểm bạn nghỉ (khoản 1 Điều 94, khoản 1 Điều 113 Bộ luật Lao động và khoản 2 Điều 67 "
           "Nghị định 145/2020/NĐ-CP).")
    sick = r"(?:bi om|om dau|nghi om|bi benh)"
    if re.search(sick, text):
        overlap = (re.search(rf"{sick}.{{0,28}}(?:trung|trong|khi dang|dung (?:vao )?).{{0,38}}{leave}", text)
                   or re.search(rf"(?:dang|trong (?:ky|dot|thoi gian)|nhung ngay) {leave}.{{0,44}}{sick}", text)
                   or re.search(rf"{leave}.{{0,30}}trung.{{0,35}}{sick}", text))
        if not overlap or re.search(r"(?:khong|chua) trung|trung nhung da huy", text):
            return None
        if not re.search(r"che do om dau|tro cap om dau|bhxh|bao hiem xa hoi", text):
            return None
        guide = ("**Bạn không được hưởng thêm chế độ ốm đau cho những ngày trùng với ngày nghỉ phép năm.** "
                 "Theo điểm d khoản 2 Điều 42 Luật Bảo hiểm xã hội, " + SICKNESS_OVERLAP + "\n\n" + pay)
        ids = (f"{INSURANCE}#d42-k2", f"{INSURANCE}#d42-k2-d", *pay_ids)
    else:
        payer = re.search(r"\b(?:ai|ben nao) (?:phai |se )?(?:chi tra|tra (?:luong|tien))|"
                          r"(?:bhxh|bao hiem xa hoi|cong ty).{0,30}(?:chi tra|tra (?:luong|tien))|"
                          r"(?:tien|luong).{0,32}(?:do ai|ai tra|ben nao tra)", text)
        if not payer:
            return None
        guide = pay
        ids = pay_ids
    return LookupTopic("paid_annual_leave", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def utility_outage_wages(query: str, text: str) -> LookupTopic | None:
    if ("ngung viec" not in text or "luong" not in text
            or not re.search(r"su co (?:ve )?(?:dien|nuoc)|mat (?:dien|nuoc)|cup (?:dien|nuoc)", text)
            or _has_separate_requests(query) or re.search(r"phat|boi thuong|khau tru|bao hiem|dinh cong|"
                                                          r"luong toi thieu vung|\d+ (?:dong|trieu)", text)):
        return None
    employer = r"(?:cong ty|doanh nghiep|nguoi su dung lao dong|nsdld)"
    worker = r"(?:toi|em|minh|nguoi lao dong|nld|cong nhan|nhan vien)"
    fault = r"(?:do )?loi (?:cua )?"
    positive = re.sub(rf"\bkhong (?:phai )?(?:la )?{fault}(?:{employer}|{worker})\b", "", text)
    employer_fault = bool(re.search(rf"\b{fault}{employer}\b", positive))
    worker_fault = bool(re.search(rf"\b{fault}{worker}\b", positive))
    if employer_fault and worker_fault:
        return None
    if employer_fault:
        return LookupTopic("outage_employer_fault", "", (),
                           "Nếu sự cố điện, nước khiến bạn phải ngừng việc **do lỗi của công ty**, công ty phải "
                           "trả đủ tiền lương theo hợp đồng lao động cho thời gian ngừng việc "
                           "(khoản 1 Điều 99 Bộ luật Lao động).", applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d99-k1",))
    if worker_fault:
        return LookupTopic("outage_employee_fault", "", (),
                           "Theo khoản 2 Điều 99 Bộ luật Lao động, **người lao động có lỗi gây ra sự cố** "
                           "không được trả lương cho thời gian phải ngừng việc. Những người lao động khác trong "
                           "cùng đơn vị phải ngừng việc vì sự cố đó được trả lương theo mức hai bên thỏa thuận, "
                           "ít nhất bằng mức lương tối thiểu.", applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d99-k2",))
    short = ("Nếu sự cố điện, nước không do lỗi của người sử dụng lao động và bạn phải ngừng việc **từ 14 ngày "
             "làm việc trở xuống**, công ty và bạn thỏa thuận tiền lương ngừng việc. Mức hai bên thỏa thuận **không "
             "được thấp hơn mức lương tối thiểu** (điểm a khoản 3 Điều 99 Bộ luật Lao động).")
    long = ("Nếu thời gian ngừng việc do sự cố này **trên 14 ngày làm việc**, hai bên thỏa thuận tiền lương "
            "ngừng việc. Trong **14 ngày đầu tiên**, mức trả phải ít nhất bằng mức lương tối thiểu "
            "(điểm b khoản 3 Điều 99 Bộ luật Lao động).")
    bound = re.search(r"(?:tu )?14 ngay(?: lam viec)? tro xuong|khong qua 14 ngay", text)
    duration = re.search(r"ngung viec (?:trong |keo dai )?(\d+) ngay lam viec\b", text)
    ids = (f"{LABOR}#d99-k3",)
    if bound or duration and int(duration[1]) <= 14:
        guide, points = short, ("a",)
    elif re.search(r"(?:tren|hon|qua) 14 ngay lam viec", text) or duration:
        guide, points = long.replace("do sự cố này", "do sự cố điện, nước không do lỗi của người sử dụng lao động"), ("b",)
    else:
        guide, points = f"1. {short}\n\n2. {long}", ("a", "b")
    return LookupTopic("utility_outage_wages", "", (), guide, applicability_query=query,
                       exact_chunk_ids=(*ids, *(f"{ids[0]}-{point}" for point in points)))


def employee_question(query: str) -> LookupTopic | None:
    text = _QUESTION_PREFIX.sub("", fold_vietnamese(query))
    outage = utility_outage_wages(query, text)
    if outage:
        return outage
    leave_pay = paid_annual_leave(query, text)
    if leave_pay:
        return leave_pay
    if (re.search(r"don phuong cham dut|nghi viec", text) and re.search(r"\bnguoi lao dong\b|\bnld\b", text)
            and re.search(r"khi nao|truong hop nao|the nao (?:la|thi)", text) and "trai phap luat" in text
            and not re.search(r"nguoi su dung lao dong|cong ty|boi thuong|hau qua|tro cap|chi phi|"
                              r"da bao truoc|khieu nai|khoi kien|\d+ (?:ngay|thang|nam)", text)):
        return LookupTopic("unlawful_employee_resignation", "", (),
                           "**Người lao động đơn phương chấm dứt hợp đồng trái pháp luật khi nghỉ việc trái với "
                           "Điều 35 Bộ luật Lao động.** Điều 39 xác định tính hợp pháp dựa trên việc bên chấm dứt "
                           "có thực hiện đúng quyền đơn phương của mình hay không.\n\n"
                           "1. Khi nghỉ theo quyền thông thường, người lao động phải báo trước đủ thời hạn áp dụng "
                           "cho loại hợp đồng và công việc của mình theo khoản 1 Điều 35. Nếu nghỉ sớm hơn và không "
                           "có căn cứ miễn báo trước, việc chấm dứt là trái pháp luật.\n"
                           "2. Khi thuộc trường hợp quy định tại khoản 2 Điều 35, người lao động được nghỉ ngay. "
                           "Ví dụ, người bị quấy rối tình dục tại nơi làm việc có quyền nghỉ mà không phải chờ hết "
                           "thời hạn báo trước thông thường.", exact_chunk_ids=(f"{LABOR}#d39", f"{LABOR}#d35-k1", f"{LABOR}#d35-k2"))
    if (re.search(r"(?:rut (?:lai )?|thu hoi )(?:don|thong bao)|huy bo (?:thong bao|viec don phuong cham dut)|"
                  r"thong bao.{0,75}\brut lai\b", text)
            and re.search(r"nghi viec|thoi viec|don phuong cham dut", text)
            and not re.search(r"sau khi (?:da )?(?:het|cham dut)|da het thoi han bao truoc|"
                              r"boi thuong|tro cap|doi lai|tranh chap|khoi kien|nghi phep|thu viec", text)):
        employer = re.search(r"\b(?:nguoi su dung lao dong|nsdld|cong ty|doanh nghiep) "
                             r"(?:da |muon |dinh )?(?:gui thong bao|thong bao|don phuong|rut|thu hoi|huy bo)", text)
        application = ("Nếu công ty đã báo chấm dứt, công ty phải gửi văn bản cho người lao động. Khi người lao động "
                       "không đồng ý, việc công ty đổi ý không tự làm mất hiệu lực của thông báo ban đầu." if employer else
                       "Nếu bạn đã báo nghỉ và muốn ở lại làm việc, bạn cần gửi văn bản cho công ty và có sự đồng ý của công ty.")
        return LookupTopic("withdraw_termination_notice", "", (), "Trước khi hết thời hạn báo trước, bên đã thông báo "
                           "đơn phương chấm dứt hợp đồng có thể rút lại nếu **thông báo bằng văn bản và được bên kia "
                           "đồng ý** (Điều 38 Bộ luật Lao động). " + application, exact_chunk_ids=(f"{LABOR}#d38",))
    protected_leave = (family_leave_topic(text) or pregnancy_scheduling(text) or womens_paid_break(query, text) or nursing_child_scheduling(query, text)
                       or immediate_resignation_topic(text)
                       or unlawful_exit_consequences(text) or reported_notice_period(text))
    if protected_leave:
        return protected_leave
    if (re.search(r"(?:doi|thay) (?:doi )?(?:giam doc|nguoi dai dien)", text)
            and re.search(r"cong ty.{0,22}(?:van|tiep tuc) hoat dong", text)
            and "hop dong" in text and re.search(r"cham dut|con hieu luc", text)
            and not re.search(r"pha san|giai the|chia tach|sap nhap|chuyen nhuong|het han|"
                              r"sa thai|nghi huu|bo viec|thoa thuan cham dut|doi chu", text)):
        return LookupTopic("change_of_employer_representative", "", (),
                           "**Hợp đồng lao động vẫn có hiệu lực** nếu công ty chỉ thay người đại diện và vẫn hoạt động. "
                           "Người sử dụng lao động ở đây là công ty. Khoản 7 Điều 34 Bộ luật Lao động quy định căn cứ "
                           "chấm dứt khi tổ chức sử dụng lao động chấm dứt hoạt động hoặc khi có thông báo của cơ quan "
                           "đăng ký kinh doanh rằng tổ chức không có người đại diện theo pháp luật hoặc người được ủy quyền. "
                           "Việc thay giám đốc tự nó không thuộc các trường hợp đó.", exact_chunk_ids=(f"{LABOR}#d34-k7",))
    if (re.search(r"khau tru|tru luong", text) and re.search(r"dung cu|thiet bi|tai san", text)
            and ("boi thuong" in text or material_liability_clause(query))
            and re.search(r"luong thuc (?:tra|nhan)|(?:hang|moi) thang|toi da (?:bao nhieu|may) phan tram", text)
            and not re.search(r"phat|khoi kien|khieu nai|mat viec|nghi viec|truy thu|hu hong tu nhien|"
                              r"ai (?:phai|chiu)|muc boi thuong|co phai boi thuong", text)):
        rates = re.findall(r"(?<![\d.,-])(\d+(?:[.,]\d+)?)(?![\d.,])\s*(?:%|phần trăm)", query.lower())
        above_cap = len(rates) == 1 and Decimal(rates[0].replace(",", ".")) > 30
        if len(rates) == 1 or (not rates and re.search(r"toi da (?:bao nhieu|may) phan tram", text)):
            intro = (f"**Không.** Dù bạn có trách nhiệm bồi thường, công ty cũng không được khấu trừ "
                     f"{rates[0]}% tiền lương thực trả trong một tháng. " if above_cap else "")
            if rates and not above_cap:
                intro = (f"Xét riêng tỷ lệ, {rates[0]}% nằm trong giới hạn khấu trừ hằng tháng. "
                         "Công ty còn phải có căn cứ khấu trừ theo khoản 1 Điều 102 và cho bạn biết lý do theo khoản 2. ")
            ids = (f"{LABOR}#d102-k3",) if above_cap or not rates else tuple(f"{LABOR}#d102-k{n}" for n in (1, 2, 3))
            return LookupTopic("damage_monthly_wage_deduction", "", (),
                               intro + "Mức khấu trừ hằng tháng tối đa là **30% tiền lương thực trả** sau khi trích nộp "
                               "BHXH bắt buộc, BHYT, bảo hiểm thất nghiệp và thuế thu nhập cá nhân "
                               "(khoản 3 Điều 102 Bộ luật Lao động).", exact_chunk_ids=ids)
    pension = re.search(r"\b(?:dang|van) (?:huong|nhan|linh) (?:tien )?luong huu\b", text)
    contract_pay = re.search(r"tien luong|luong theo hop dong|nhan (?:ca|dong thoi).{0,35}luong", text)
    if (pension and contract_pay and re.search(r"hop dong|hdld", text)
            and re.search(r"di lam lai|ky (?:them )?hop dong|giao ket", text)
            and not re.search(r"khong (?:phai |con )?dang|chua|truy thu|tam dung|dong bhxh|luong toi thieu|"
                              r"bao nhieu|nghi (?:om|phep)|tai nan|nang nhoc|nuoc ngoai|het han|cham dut", text)):
        return LookupTopic("pension_and_contract_wage", "", (),
                           "**Có.** Khi người đang hưởng lương hưu làm việc theo hợp đồng lao động mới, họ tiếp tục "
                           "hưởng quyền lợi hưu trí và được nhận tiền lương cùng các quyền lợi theo hợp đồng và pháp luật. "
                           "Căn cứ là khoản 2 Điều 149 Bộ luật Lao động.", exact_chunk_ids=(f"{LABOR}#d149-k2",))
    in_trial = re.search(r"(?:dang|trong thoi gian|trong luc|khi) thu viec", text)
    employer_cancels = re.search(r"(?:nguoi su dung lao dong|doanh nghiep|cong ty) "
                                 r"(?:(?:muon|co the|duoc|tu y|quyet dinh) )*(?:cham dut|huy bo|dung) "
                                 r"(?:hop dong |viec )?thu viec", text)
    if (in_trial and employer_cancels and re.search(r"boi thuong|bao truoc", text)
            and not re.search(r"ket thuc thoi gian|sau khi|het han|da het|qua han|luong|dao tao|tai san|thiet hai|"
                              r"lam hong|mat dung cu|phan biet|mang thai|khieu nai|khoi kien|phat|ky luat", text)):
        return LookupTopic("employer_cancels_probation", "", (),
                           "Nếu công ty hủy hợp đồng **trong thời gian thử việc**, công ty không cần báo trước "
                           "và không phải bồi thường cho người lao động chỉ vì quyết định hủy đó. Khoản 2 Điều 27 "
                           "Bộ luật Lao động cho cả hai bên quyền này, dù hai bên ký hợp đồng thử việc riêng hay "
                           "đã ghi nội dung thử việc trong hợp đồng lao động.", exact_chunk_ids=(f"{LABOR}#d27-k2",))
    trial_notice = (in_trial and not employer_cancels
                    and re.search(r"muon (?:nghi|dung)|xin nghi|(?:cham dut|dung) thu viec|huy bo", text)
                    and re.search(r"bao truoc|boi thuong", text)
                    and not re.search(r"het thu viec|sau khi|qua han|dao tao|tai san|thiet hai|lam hong|tra luong|khieu nai|phat tien|ky luat", text))
    if _TRIAL_EXIT.fullmatch(text) or trial_notice:
        return LookupTopic("probation_resignation", "", (),
                           "Trong thời gian thử việc, **bạn có thể nghỉ ngay mà không cần báo trước**. "
                           "Dù bạn ký hợp đồng thử việc riêng hay thỏa thuận thử việc trong hợp đồng lao động, "
                           "bạn cũng không phải bồi thường cho công ty vì quyết định nghỉ này (khoản 2 Điều 27 Bộ luật Lao động).",
                           exact_chunk_ids=(f"{LABOR}#d27-k2",))
    # Personal names can replace an employee pronoun; preserve every word
    # qualifying their job, contract or the reason for leaving.
    subject = re.sub(r"^(?:anh|chi|ong|ba) [a-z]+ (?=(?:co|ky|da ky|dang lam theo) (?:hdld|hop dong)\b)", "", text)
    match = _RESIGNATION.fullmatch(subject)
    role = None
    if not match:
        case = _employee_notice_case(text)
        if not case:
            return None if _has_separate_requests(query) else notice_for_case(text)
        match, role = case
    details = _notice_term_details(match)
    if not details:
        return None
    contract, days, point, months = details
    if ordinary_notice_point(text) == point and not role:
        return LookupTopic("ordinary_employee_notice", "", (),
                           f"Với {contract}, người lao động phải báo trước **ít nhất {days}** cho người sử dụng "
                           f"lao động khi nghỉ theo quyền thông thường (điểm {point} khoản 1 Điều 35 Bộ luật Lao động).",
                           exact_chunk_ids=(f"{LABOR}#d35-k1-{point}",))
    special_notice = "120 ngày" if point in {"a", "b"} else "một phần tư thời hạn hợp đồng"
    if role:
        occupation_point, occupation = role
        short = point == "c"
        period = f"{DECREE}#d7-k2-{'b' if short else 'a'}"
        detail = ""
        if short and months is not None and months % 4 == 0:
            detail = f" Với hợp đồng {months} tháng, một phần tư thời hạn hợp đồng là {months // 4} tháng."
        basis = f"{DECREE}#d7-k1" + (f"-{occupation_point}" if occupation_point else "")
        return LookupTopic("special_resignation_notice", "", (),
                           f"Với {contract}, bạn là {occupation} nên khi chủ động nghỉ việc, "
                           f"**bạn phải báo trước ít nhất {special_notice}** theo khoản 2 Điều 7 Nghị định "
                           f"145/2020/NĐ-CP.{detail} Nếu thuộc một trong các trường hợp tại khoản 2 Điều 35 "
                           "Bộ luật Lao động, bạn có quyền nghỉ việc ngay, chẳng hạn khi bị quấy rối tình dục tại nơi làm việc.",
                           exact_chunk_ids=(basis, period, f"{LABOR}#d35-k1-d", f"{LABOR}#d35-k2"))
    return LookupTopic("employee_resignation_notice", "", (),
                       f"Với {contract}, thông thường **bạn phải báo trước ít nhất {days}** cho công ty khi "
                       "chủ động nghỉ việc.\n\nBạn có thể nghỉ ngay trong những trường hợp nêu tại khoản 2 Điều 35, "
                       "chẳng hạn nếu bạn bị quấy rối tình dục tại nơi làm việc. Nếu bạn làm công việc đặc thù theo "
                       "Điều 7 Nghị định 145/2020/NĐ-CP, chẳng hạn là thành viên tổ lái tàu bay, thời hạn báo "
                       f"trước áp dụng cho loại hợp đồng của bạn là ít nhất {special_notice}.",
                       exact_chunk_ids=(f"{LABOR}#d35-k1-{point}", f"{LABOR}#d35-k1-d", f"{LABOR}#d35-k2",
                                        f"{DECREE}#d7-k1", f"{DECREE}#d7-k2"))


def employee_followup(query: str, previous_query: str) -> LookupTopic | None:
    """Carry over only the specific question the user is asking again with one changed fact."""
    current = fold_vietnamese(query)
    if re.fullmatch(r"(?:toi (?:ky |lam theo )?)?(?:hop dong(?: lao dong)?|hdld) (?:[a-z0-9]+ ){0,8}(?:thang|nam|thoi han)(?: (?:cong viec )?(?:binh thuong|van phong))?", current):
        prior = fold_vietnamese(previous_query)
        waiting = notice_for_case(prior)
        if waiting and waiting.clarification:
            return notice_for_case(prior + " " + current)
    changed = re.fullmatch(r"(?:con (?:neu )?|neu )(.+?) (?:thi sao|thi the nao)", current)
    if not changed:
        return None
    previous = employee_question(previous_query)
    if not previous:
        return None
    if previous.key == "family_leave":
        subject = changed[1]
        inverted = re.fullmatch(rf"nguoi (?P<event>{_WEDDING}|{_DEATH}) la (?P<relative>{_RELATIVE}{_OWNER})", subject)
        if inverted:
            subject = f"{inverted['relative']} {inverted['event']}"
        return family_leave_topic(f"{subject} toi duoc nghi may ngay")
    if previous.key == "employee_resignation_notice" and re.fullmatch(_CONTRACT, changed[1]):
        return employee_question(f"{changed[1]} toi nghi viec thi phai bao truoc bao lau")
    if previous.key == "special_resignation_notice" and re.fullmatch(_CONTRACT, changed[1]):
        return employee_question(re.sub(_CONTRACT, changed[1], fold_vietnamese(previous_query), count=1))
    return None


_INTEREST = r"(?:(?:duoc |doi |yeu cau )?(?:den bu |tra them )?(?:tien )?lai)"
_IMMEDIATE_EXIT = r"(?:(?:duoc |co quyen )?nghi (?:viec )?(?:ngay|khong (?:can )?bao truoc))"
_LATE_PAY_CASE = re.compile(
    r"(?:(?:cong ty|hai ben) (?:da )?(?:hen|thoa thuan) tra luong (?:vao )?ngay (?:[1-9]|[12]\d|3[01]) )?"
    r"(?:thang nay )?(?:(?:toi|em|minh) (?:nhan (?:tien )?luong (?:tre|cham|muon)|bi cham tra luong)|"
    r"(?:cong ty|doanh nghiep) (?:da )?(?:tra luong (?:cham|tre|muon)|cham tra luong)) (?P<days>\d{1,3}) ngay"
    r"(?: (?:(?:ke toan|cong ty) (?:noi|bao|giai thich) (?:la )?|vi |do )?"
    r"(?P<client>khach(?: hang)? chua (?:thanh toan|tra tien)))? "
    rf"(?:(?:toi|em|minh) )?(?:co )?(?:the )?(?P<first>{_INTEREST}|{_IMMEDIATE_EXIT}) va "
    rf"(?P<second>{_IMMEDIATE_EXIT}|{_INTEREST})(?: vi (?:cong ty )?tra (?:luong )?(?:tre|cham|muon))?(?: khong)?"
)


def late_pay_questions(query: str, builder: ContextBuilder) -> list[LookupTopic]:
    """Apply the interest threshold and the no-notice exception to the same reported delay."""
    case = _LATE_PAY_CASE.fullmatch(fold_vietnamese(query))
    if not case or bool(re.fullmatch(_INTEREST, case["first"])) == bool(re.fullmatch(_INTEREST, case["second"])):
        return []
    days = int(case["days"])
    if days < 1:
        return []
    rule_id = f"{LABOR}#d97-k4"
    rule = LookupTopic("wage_delay", "", (), "", exact_chunk_ids=(rule_id,))
    context = complete_topic_context(builder, rule, query)
    if not context:
        return []
    source = fold_vietnamese(context.evidence_blocks[0].content)
    limits = re.search(r"khong duoc cham qua (\d+) ngay neu tra luong cham tu (\d+) ngay tro len", source)
    rate = re.search(r"lai suat huy dong tien gui co ky han (\d+) thang", source)
    if not limits or not rate:
        return []
    cap, floor = map(int, limits.groups())
    if days >= floor:
        interest = (f"Với {days} ngày trả chậm, công ty **phải đền bù tiền lãi cho bạn** vì đã chạm mốc {floor} ngày. "
                    f"Mức đền bù tối thiểu là tiền lãi trên số lương trả chậm, tính theo lãi suất tiền gửi kỳ hạn "
                    f"{int(rate[1])} tháng của ngân hàng nơi công ty mở tài khoản trả lương, tại thời điểm công ty trả.")
    else:
        interest = (f"Công ty trả lương chậm {days} ngày. Khoảng thời gian này **chưa tới mốc {floor} ngày** "
                    "để bạn được đền bù tiền lãi theo khoản 4 Điều 97.")
    if days > cap:
        notice = (f"Bạn có quyền nghỉ việc **không cần báo trước** vì công ty trả lương trễ {days} ngày. "
                  f"Thời gian này đã vượt cả giới hạn {cap} ngày mà luật cho phép trong trường hợp bất khả kháng.")
    else:
        notice = ("Bạn có quyền nghỉ việc **không cần báo trước** nếu công ty trả lương trễ và không thuộc "
                  "trường hợp bất khả kháng tại khoản 4 Điều 97. Để áp dụng ngoại lệ này, công ty phải đã tìm "
                  f"mọi biện pháp khắc phục mà vẫn không thể trả đúng hạn và chỉ được trả chậm tối đa {cap} ngày.")
        if case["client"]:
            notice += " Riêng việc khách hàng chưa thanh toán chưa đủ để kết luận công ty thuộc ngoại lệ này."
    pay = LookupTopic("Tiền lãi do trả lương chậm", "", (), interest, exact_chunk_ids=(rule_id,))
    quit_job = LookupTopic("Quyền nghỉ việc không báo trước", "", (), notice,
                           exact_chunk_ids=(f"{LABOR}#d35-k2-b", rule_id))
    return [pay, quit_job] if re.fullmatch(_INTEREST, case["first"]) else [quit_job, pay]
