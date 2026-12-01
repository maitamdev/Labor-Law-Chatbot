# -*- coding: utf-8 -*-
"""
VietLabor AI - Safe Query Normalization
Provides deterministic, non-destructive normalization for Vietnamese user queries.
Applies Unicode NFC normalization, collapses redundant whitespace, and cleans
trailing punctuation while preserving legal syntax (slashes, hyphens, percent signs).
Strictly NO LLM rewriting and NO hard-coded query-to-law mapping.
"""
from __future__ import annotations

import re
import unicodedata

from rag.conversational import fold_accents, fold_vietnamese


def without_temporary_leave_as_exit(text: str) -> str:
    """Keep medical absence in a case without treating 'nghỉ việc để điều trị' as termination."""
    return re.sub(r"\bnghỉ (?:việc|làm)\s+(?=(?:(?:để|do|vì)\s+)?(?:điều trị|phục hồi|đi khám|"
                  r"chăm (?:sóc )?con|hưởng (?:chế độ|trợ cấp)|hiến|ghép|khám thai|dưỡng thai)\b)",
                  "tạm nghỉ ", text, flags=re.I)


UNPAID_WAGE = (r"no luong|khong (?:duoc )?tra (?:du )?luong|cham (?:tra )?luong|"
               r"tra thieu luong|tra luong (?:tre|cham|khong dung han)")


def asks_termination_entitlements(query: str) -> bool:
    """Recognize a general request for the worker's entitlements when employment ends."""
    text = fold_vietnamese(query)
    worker = r"(?:nguoi lao dong|nld|nhan vien|toi|em|minh)"
    contract = r"(?:hop dong(?: lao dong)?|hdld)"
    text = re.sub(r"^(?:cho (?:toi|em|minh) hoi|(?:toi|em|minh) (?:muon |xin )?hoi|xin hoi) ", "", text)
    ending = re.search(
        rf"\b(?:(?:sau )?khi |sau |luc |neu )?(?:{worker} )?(?:(?:da|sap|se|xin|muon|bi) )?"
        rf"(?:(?:cham dut|ket thuc|het han) {contract}|{contract}(?: cua {worker})? (?:da )?"
        rf"(?:cham dut|ket thuc|het han)|(?:nghi|thoi) viec)\b", text,
    )
    if ending is None:
        return False
    # Keep every substantive word outside the event. A notice period, dismissal,
    # pregnancy, another party or a second request needs its own provisions.
    request = text[:ending.start()] + " " + text[ending.end():]
    request = re.sub(rf"\b(?:(?:(?:cho|cua) )?{worker}|thi|hien nay)\b", " ", request)
    request = " ".join(request.split()).removesuffix(" a")
    rights = r"(?:quyen loi|quyen va loi ich|che do|khoan(?: tien)?)"
    return bool(re.fullmatch(
        rf"(?:(?:se )?(?:duoc |co )?(?:(?:huong|nhan|tra|chi tra|thanh toan)(?: duoc)? )?(?:(?:cac|nhung) )?{rights}"
        rf"(?: duoc (?:huong|nhan))?(?: (?:gi|nao|la gi|gom nhung gi|nhu the nao))?|"
        r"(?:se )?(?:duoc (?:(?:huong|nhan) )?|(?:huong|nhan) (?:duoc )?)(?:nhung )?gi|"
        r"(?:cong ty|doanh nghiep) (?:(?:phai|can) )?(?:tra|thanh toan|chi tra) "
        r"(?:(?:cac |nhung )?khoan(?: tien)? (?:nao|gi)|nhung gi))",
        request,
    ))


def notice_concerns_termination(query: str) -> bool:
    """Require evidence of ending employment before asking for the worker's contract term."""
    text = fold_vietnamese(without_temporary_leave_as_exit(query))
    text = re.sub(r"nghi viec rieng|xin nghi (?:cuoi|tang|phep)", "", text)
    if employee_initiates_exit(query) or re.search(r"cham dut|thoi viec|nghi viec|xin thoi|sa thai|het (?:han )?(?:hop dong|hdld)|"
                 r"cho (?:toi |em )?nghi viec|don phuong", text):
        return True
    if re.search(r"dinh cong|doi thoai|thuong luong|lay y kien|dieu chuyen|tam chuyen|cong viec khac|"
                 r"doi ca|chuyen ca|lich lam|lich nghi|nghi phep|ngung viec|sua doi|bo sung|phu luc|"
                 r"gia han|cap lai|tam (?:hoan|dinh chi)|cuoc hop|quan trac|kham suc khoe", text):
        return False
    if (re.search(r"\bnghi (?:(?:luon|ngay|han|ma) )*khong (?:he )?bao truoc\b|"
                  r"\b(?:toi|em|minh) (?:da )?nghi (?:han )?tu ngay \d+\b", text)
            and not re.search(r"nghi (?:om|cuoi|tang|thai san)|den (?:het )?ngay|tro lai lam|nghi tam", text)):
        return True
    return bool(re.search(r"\b(?:hop dong|hdld) (?:lao dong )?(?:(?:khong )?xac dinh|vo thoi han|"
                          r"(?:co thoi han |thoi han )?\d+ (?:thang|nam))\b", text))


def asks_sickness_eligibility(query: str) -> bool:
    q = fold_vietnamese(query)
    return bool(re.search(r"\b(?:om dau|nghi om|cham con om)\b", q)
                and re.search(r"dieu kien (?:de |duoc )?huong|(?:ai|truong hop nao) (?:duoc|khong duoc) huong|"
                              r"co (?:thuoc|duoc|tinh|the huong)|co huong|duoc huong.{0,60}khong\b|"
                              r"(?:truong hop|thoi gian).{0,40}bi loai tru", q))


def mentions_time_off(query: str) -> bool:
    """Distinguish nghỉ from nghị, nghĩ and longer words even in unaccented input."""
    unambiguous = re.sub(r"\b(?:nghị|nghĩ)\b", " ", unicodedata.normalize("NFC", query), flags=re.I)
    text = re.sub(r"\b(?:de nghi|kien nghi|hoi nghi|nghi dinh|nghi quyet|nghi ngo|suy nghi|"
                  r"(?:toi|em|minh) nghi rang)\b", " ", fold_vietnamese(unambiguous))
    return bool(re.search(r"\bnghi\b", text))


def without_administrative_preamble(query: str) -> str:
    """Strip only a complete, fact-free introduction; never drop a clause naming an event, date or amount."""
    parts = re.split(r"[.:][ \t\r\n]+", query.strip(), maxsplit=1)
    if len(parts) != 2 or not parts[1].strip():
        return query
    first, rest = parts
    if re.fullmatch(
        r"(?:nguoi lao dong va doanh nghiep|hai ben|cac ben|bo phan nhan su|cong ty|(?:mot )?doanh nghiep)"
        r" (?:dang |can )?(?:xac dinh quyen nghia vu cua moi ben|kiem tra cach ap dung quy dinh lao dong|"
        r"xu ly ho so lao dong cua nhan vien|tim hieu quy dinh (?:cua phap luat )?lao dong|"
        r"ra soat (?:chinh sach|quy dinh) lao dong noi bo|giai quyet quyen loi cho (?:mot )?nhan vien)"
        r"|(?:trong )?ho so do (?:[a-z]+ ){1,5}phu trach (?:phat sinh |co )?(?:tinh huong|cau hoi) "
        r"(?:doc lap|sau day|nhu sau)"
        r"|(?:mot )?nguoi lao dong (?:can|muon|de nghi (?:cong ty|bo phan nhan su)) "
        r"(?:giai thich|tim hieu|xac dinh) quyen loi(?: lao dong| bao hiem)? cua minh",
        fold_vietnamese(first),
    ):
        return rest.strip()
    # These introductions describe an administrative setting. Drop one only
    # when the question independently names its legal subject. Otherwise the
    # introduction can be the only way to resolve "hồ sơ này" or "thiết bị đó".
    topic_prefaces = (
        (r"(?:co quan bao hiem tiep nhan ho so cua (?:mot )?nguoi lao dong|"
         r"(?:mot )?nguoi lao dong dang lam thu tuc huong che do bao hiem)",
         r"bhxh|bhtn|bao hiem|che do (?:om dau|thai san|huu tri|tu tuat)|luong huu|tro cap (?:that nghiep|tuat)|dang ky lao dong|dich vu viec lam"),
        (r"(?:(?:mot )?co so san xuat dang ra soat dieu kien an toan lao dong|"
         r"trong luc kiem tra an toan tai xuong doanh nghiep phat hien mot van de can xu ly|"
         r"bo phan an toan lao dong dang huong dan cong nhan thuc hien dung quy dinh)",
         r"tai nan|benh nghe nghiep|an toan|kiem dinh|huan luyen|phuong tien bao ve|kham suc khoe|yeu to co hai"),
        (r"(?:bo phan nhan su dang hoan thien ho so cho (?:mot )?nguoi lao dong nuoc ngoai|"
         r"(?:mot )?doanh nghiep dang lam thu tuc cho chuyen gia nuoc ngoai|"
         r"cong ty chuan bi tiep nhan (?:mot )?lao dong nuoc ngoai vao lam viec)",
         r"giay phep lao dong|mien giay phep|nguoi nuoc ngoai|lao dong nuoc ngoai|nghi dinh (?:so )?219"),
    )
    preface, question = fold_vietnamese(first), fold_vietnamese(rest)
    if any(re.fullmatch(prefix, preface) and re.search(r"\b(?:" + subject + r")\b", question)
           for prefix, subject in topic_prefaces):
        return rest.strip()
    return query


def asks_leave_payment(text: str) -> bool:
    """Recognise a request for cash, including a stated balance between the verb and 'tiền'."""
    return bool(re.search(r"\b(?:thanh toan|tra tien|tien phep|quy doi|"
                          r"(?:doi|quy)(?: \w+){0,8} (?:ra|sang|thanh) tien)\b", text))


def asks_family_leave(query: str) -> bool:
    """A wedding or bereavement can be a background fact in a different legal question."""
    text = fold_vietnamese(query)
    if re.search(r"giay phep lao dong|work permit|sa thai|ky luat|cham dut|don phuong|duoi viec|"
                 r"cho nghi viec|bao truoc khi nghi viec", text):
        return False
    return bool(re.search(r"\b(?:nghi|phep cuoi|phep tang|huong nguyen luong|"
                          r"(?:duoc|tinh) (?:may|bao nhieu|\d+) ngay)\b", text))


def employer_secondment(query: str) -> bool:
    q = fold_vietnamese(query)
    sender = r"(?:doanh nghiep|cong ty|co quan|nguoi su dung lao dong|nsdld)"
    duty = r"(?:hoc(?: tap)?|thuc tap|cong tac|dao tao)"
    return bool(re.search(rf"\b(?:{sender} (?:da )?cu|(?:nguoi lao dong|nhan vien) duoc (?:{sender} )?cu) "
                          rf"(?:di |sang )?{duty}\b", q))


def contrasting_job_assignments(query: str) -> bool:
    """A specified contractual job contrasted with a job actually assigned by the employer."""
    text = fold_accents(query)
    roles = re.search(
        r"\b(?:hop dong(?: lao dong)?|hdld|hd) (?:ghi|quy dinh|thoa thuan) "
        r"(?:(?:toi|em|minh) )?(?:lam|o vi tri|giu chuc danh) (?:vi tri |cong viec )?"
        r"(?P<promised>[\w -]{1,54}?)\s*[,.;]?\s*(?:nhung|tuy nhien|thuc te)\b[^.;!?]{0,40}?\b"
        r"(?:xuong|cong ty|cty|sep|quan doc|quan ly|ho) (?:lai |chi |da )*"
        r"(?:cho|bat|buoc|ep|giao|phan cong|xep) (?:(?:toi|em|minh) )?"
        r"(?:lam |sang |viec |cong viec )*(?P<actual>[\w -]{1,64})", text)
    if not roles:
        return False
    actual = roles["actual"].strip()
    promised = roles["promised"].strip()
    return not (re.match(r"(?:tra |nhan )?(?:luong|thuong|phu cap)|nghi\b|thoi viec", actual)
                or actual == promised or actual.startswith(promised + " "))


def employer_ends_employment(query: str) -> bool:
    text = fold_accents(query)
    return bool(re.search(r"\b(?:sa thai|duoi viec|(?:cho|buoc) thoi viec|bi (?:cho|buoc) nghi viec)\b|"
                          r"\b(?:cong ty|cty|xuong|doanh nghiep|nguoi su dung lao dong|nsdld|sep) "
                          r"(?:(?:cua )?(?:toi|em|minh) )?(?:(?:da|muon|dinh|duoc|phep|co|quyen|tu y) )*"
                          r"(?:cho (?:toi |em |minh |nhan vien )?(?:nghi(?! phep| om| giua| buoi| ca)|thoi viec)|don phuong|cham dut)", text))


def employee_initiates_exit(query: str) -> bool:
    """Identify an explicit employee resignation, leaving mixed or passive actions to the caller."""
    text = fold_accents(query)
    employer = r"(?:cong ty|cty|xuong|doanh nghiep|nguoi su dung lao dong|nsdld|sep)"
    worker = r"(?:toi|em|minh|nguoi lao dong|nld|lao dong nu|nhan vien)"
    if employer_ends_employment(query):
        return False
    if (re.search(rf"\b{worker} (?:da |muon |dinh |tu )*(?:nghi (?:luon|han|ngang)|bo viec)\b", text)
            and re.search(r"bao truoc|cham dut (?:hop dong|hdld)|thoi viec", text)
            and not re.search(r"nghi (?:luon|han) (?:ca|buoi|tuan|hom|ngay|den|de |vi om)|tro lai lam|nghi tam", text)):
        return True
    # A medical condition or another subordinate clause may separate the
    # employee from the question about their right to end the contract.
    return bool(re.search(
        rf"\b{worker}\b(?:(?!\b(?:{employer}|bi buoc|bi ep)\b)[^.!?;]){{0,180}}?\b"
        r"(?:tu y nghi viec|xin (?:nghi viec|thoi viec)|(?:muon|dinh) (?:nghi viec|thoi viec)|"
        r"(?:co (?:duoc )?(?:quyen |phep )?|duoc (?:quyen |phep )?|muon |tu |da )?don phuong cham dut)\b",
        text))

def asks_if_conditions_change(text: str) -> bool:
    return bool(re.fullmatch(
        r"(?:con )?neu .{3,200}? thi (?:(?:dieu kien|quyen loi|ket qua|muc huong|thoi han)"
        r"(?: nay| do)? )?(?:co )?(?:thay doi|khac)(?: (?:khong|the nao|ra sao))?",
        fold_vietnamese(text)))


QUESTION_END = re.compile(r"\b(?:bao lau|may ngay|bao nhieu(?: (?:ngay|gio|tien|phan tram|loai))?|"
                          r"(?:the|ra) sao|the nao|o dau|gi|khi nao|loai nao|khong)\b$")


def numbered_questions(text: str) -> list[str]:
    """Recognize an entire numbered list, without treating dates or article numbers as items."""
    markers = list(re.finditer(r"(?<!\S)([1-9]\d?)[.)]\s+(?=\S)", text))
    if len(markers) < 2 or text[:markers[0].start()].strip():
        return []
    if [int(m[1]) for m in markers] != list(range(1, len(markers) + 1)):
        return []
    ends = [m.start() for m in markers[1:]] + [len(text)]
    return [text[m.end():end].strip() for m, end in zip(markers, ends, strict=True)]


def normalize_query(query: str) -> str:
    """Normalizes query text safely and deterministically.
    
    Operations:
    1. Unicode NFC normalization (standard Vietnamese representation).
    2. Whitespace collapse: tabs, newlines, and multiple spaces -> single space.
    3. Trimming leading/trailing whitespace and non-syntactic edge punctuation (?, !, ., ;).
    4. Preserves legal syntax: e.g. '145/2020/NĐ-CP', 'Điều 25', '150%'.
    
    Args:
        query: Raw user query string.
        
    Returns:
        Cleaned, normalized query string.
    """
    if not query or not isinstance(query, str):
        return ""

    # 1. Unicode NFC normalization
    norm = unicodedata.normalize("NFC", query)

    # 2. Collapse internal whitespace (tabs, consecutive spaces, carriage returns)
    norm = re.sub(r"[\s\u200b\u200e\u200f\ufeff]+", " ", norm).strip()

    # 3. Strip trailing conversational punctuation while preserving legal syntax
    # e.g. "Công ty quỵt lương???" -> "Công ty quỵt lương"
    # But leave "145/2020/NĐ-CP" intact.
    norm = re.sub(r"[\s?!.,;:\'\"`~]+$", "", norm)
    norm = re.sub(r"^[\s?!.,;:\'\"`~]+", "", norm)

    return norm.strip()


def normalize_colloquial_vietnamese(query: str) -> str:
    """Standardizes colloquial Vietnamese abbreviations and expressions for RAG intent parsing.
    
    Preserves meaning while standardizing slang, shortcuts, and informal jargon.
    Does NOT modify legal article numbers or official codes.
    """
    text = normalize_query(query)
    if not text:
        return ""

    # Specific phrase replacements (order matters)
    phrase_map = [
        (r"\bnhận (?:tiền )?lương (?:trễ|muộn|chậm)(?=\s+(?:\d+ ngày|so với (?:hạn|ngày trả)))",
         "bị chậm trả lương"),
        (r"\bđuổi ngang\b", "đơn phương chấm dứt hợp đồng lao động không báo trước"),
        (r"\bcho nghỉ ngang\b", "đơn phương chấm dứt hợp đồng lao động không báo trước"),
        (r"\bnghỉ ngang\b", "nghỉ việc không báo trước"),
        (r"\b(ko|không)\s+có\s+lương\b", "không được trả tiền lương"),
        (r"\blương\s+0\s*đồng\b", "không được trả tiền lương"),
        (r"\b(ko|không)\s+có\s+đồng\s+nào\b", "không được trả tiền lương"),
        (r"\blàm\s+8\s*tiếng\b", "làm việc 8 giờ một ngày"),
        (r"\blàm\s+8h\b", "làm việc 8 giờ một ngày"),
        (r"\b8h/ngày\b", "8 giờ một ngày"),
        (r"\blàm\s+thử\s+không\s+lương\b", "làm việc không được trả lương"),
    ]
    for pattern, replacement in phrase_map:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Word-boundary abbreviations
    word_map = [
        (r"\bko\b", "không"),
        (r"\bk0\b", "không"),
        (r"\bkhg\b", "không"),
        (r"\bcty\b", "công ty"),
        (r"\bct\b", "công ty"),
        (r"\bnld\b", "người lao động"),
        (r"\bnlđ\b", "người lao động"),
        (r"\bnsdld\b", "người sử dụng lao động"),
        (r"\bnsdlđ\b", "người sử dụng lao động"),
        (r"\bhđlđ\b", "hợp đồng lao động"),
        (r"\bhdld\b", "hợp đồng lao động"),
        (r"\bhđ\b", "hợp đồng"),
        (r"\bhd\b", "hợp đồng"),
        (r"\br\b", "rồi"),
        (r"\brùi\b", "rồi"),
        (r"\bdc\b", "được"),
        (r"\bđc\b", "được"),
        (r"\bbhxh\b", "bảo hiểm xã hội"),
        (r"\bbhtn\b", "bảo hiểm thất nghiệp"),
        (r"\bctv\b", "cộng tác viên"),
    ]
    for pattern, replacement in word_map:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Clean double spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_scenario_or_legal_consultation(query: str, raw_query: str = "") -> bool:
    """Determines whether a query is a real-world scenario, case study, or legal consultation.

    Real-world scenarios / consultations contain factual narratives, named personas,
    workplace descriptions, chronological events, or multi-question consultations.
    Such queries MUST NEVER be interrupted by premature premise clarification gates;
    instead, the system must provide comprehensive consultation covering applicable legal branches.

    Returns True if the query represents a scenario/consultation, False if it is a brief ambiguous query.
    """
    if not query and not raw_query:
        return False

    raw_text = raw_query.strip() if raw_query else query.strip()
    norm = unicodedata.normalize("NFC", raw_text)
    words = norm.split()
    word_count = len(words)
    char_count = len(norm)

    # 1. Clear length criteria: Queries with >= 25 words & >= 130 chars (or >= 160 chars) are detailed factual inquiries
    if (word_count >= 25 and char_count >= 130) or char_count >= 160:
        return True

    # 2. Structural inquiry markers (e.g. "Hỏi:", "Câu hỏi:", "Vấn đề 1", "1. ... 2. ...")
    if re.search(r"(?i)\b(hỏi\s*:|câu\s*hỏi\s*:|vấn\s*đề\s*\d+|thứ\s*nhất|thứ\s*hai)", norm):
        return True

    # 3. Multi-question criteria: Multiple question marks or multiple interrogative clauses
    if norm.count("?") >= 2:
        return True

    interrogative_matches = len(re.findall(
        r"(?i)\b(như\s*thế\s*nào|như\s*nào|có\s*đúng\s*không|có\s*được\s*không|xử\s*lý\s*như\s*thế\s*nào|xử\s*lý\s*ra\s*sao|có\s*quyền|trách\s*nhiệm\s*như\s*nào|phải\s*làm\s*gì)\b",
        norm,
    ))
    if interrogative_matches >= 2:
        return True

    # 4. Named personas or demographic profiles with specific narrative names (case-sensitive)
    persona_match = re.search(r"\b(?:[Aa]nh|[Cc]hị|[Ôô]ng|[Bb]à|[Cc]ô|[Cc]hú|[Bb]ác)\s+([A-ZÀ-Ỹ][a-zà-ỹ]+(?:\s+[A-ZÀ-Ỹ][a-zà-ỹ]+)*)", raw_text)
    if persona_match:
        name_first_word = persona_match.group(1).split()[0].lower()
        if name_first_word not in ["cho", "em", "ơi", "nào", "gì", "chị", "tôi", "bắt", "muốn", "nghĩ"]:
            return True

    if re.search(
        r"(?i)\b(người\s+dân\s+tộc|công\s+nhân\s+(?:vận\s+hành|bốc\s+xếp|may|xây\s+dựng)|lao\s+động\s+nữ\s+(?:mang\s+thai|nuôi\s+con))\b",
        norm,
    ):
        return True

    # 5. Narrative workplace incident keywords in context (e.g. "trong quá trình làm việc", "nguy cơ sạt lở", "bị trượt ngã")
    incident_patterns = [
        r"(?i)\btrong\s+quá\s+trình\s+làm\s+việc\b",
        r"(?i)\bkhi\s+đang\s+làm\s+việc\b",
        r"(?i)\bnguy\s+cơ\s+(?:sạt\s+lở|tai\s+nạn|nguy\s+hiểm)\b",
        r"(?i)\btừ\s+chối\s+(?:tiếp\s+tục\s+)?làm\s+việc\b",
        r"(?i)\b(trượt\s+ngã|gãy\s+chân|gãy\s+tay)\b",
        r"(?i)\b(chậm\s+trả\s+lương|nợ\s+lương)\s+(?:từ\s+)?\d+",
        r"(?i)\bkhông\s+thông\s+báo\s+rõ\s+lý\s+do\b",
    ]
    for pat in incident_patterns:
        if re.search(pat, norm):
            return True

    return False


