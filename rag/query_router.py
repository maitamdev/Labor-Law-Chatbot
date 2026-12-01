# -*- coding: utf-8 -*-
"""
VietLabor AI - Deterministic Query Router
Routes user queries to the optimal retrieval strategy based on statutory query patterns:
1. Exact legal reference (Điều, Khoản, Điểm, document numbers like 145/2020/NĐ-CP, 18/VBHN-VPQH)
   -> BM25 lexical search + optional metadata filtering.
2. Natural language & colloquial questions
   -> Hybrid RRF search (BM25 + Dense BGE-M3, k=60).

Strictly deterministic rule-based analysis. Zero LLM agent execution.
Router selects RETRIEVAL STRATEGY, NEVER hard-codes statutory answers.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rag.birth_leave_intent import is_birth_leave_question
from rag.calculation_inputs import has_regional_minimum_wage_phrase
from rag.conversational import detect_smalltalk, fold_vietnamese
from rag.legal_time import DATE_REPLY
from rag.probation_facts import is_contract_under_one_month, probation_job_tier
from rag.query_processor import asks_termination_entitlements, employee_initiates_exit, notice_concerns_termination
from rag.retirement_context import affirmative_retirement_text, pensioner_contribution_question
from rag.workplace_lockout import workplace_lockout_request

# Diacritic-folded stems that indicate a query is related to labor, employment,
# workplace relations, social/unemployment/health insurance, occupational safety,
# trade unions, or Vietnamese statutory provisions.
LABOR_LEGAL_FOLDED_SIGNALS = (
    "nghi giua ca", "ca lam viec", "ngay phep", "quy phep",
    "lao dong", "lam viec", "di lam", "viec lam", "cong viec", "nghe nghiep", "hoc nghe", "tap nghe",
    "cong ty", "cty", "doanh nghiep", "co quan", "don vi", "to chuc", "xuong", "nha may", "xi nghiep", "chi nhanh",
    "nguoi su dung", "nsdld", "nld", "sep", "giam doc", "quan ly", "chu su dung", "ong chu", "ba chu",
    "nhan vien", "cong nhan", "nguoi lam", "ung vien", "tuyen dung", "thuc tap", "hoc viec", "thu viec", "fresher", "fesher",
    "hop dong", "hdld", "phu luc", "thoa thuan", "giao ket", "cham dut", "don phuong", "huy bo", "tam hoan",
    "luong", "tien cong", "thu nhap", "thuong", "phu cap", "tro cap", "boi thuong", "khau tru", "tam ung", "no luong", "cham luong", "quyt luong",
    "nghi viec", "thoi viec", "sa thai", "duoi viec", "mat viec", "bo viec", "nghi ngang", "bao truoc", "ban giao", "duoi ngang",
    "ky luat", "khien trach", "keo dai thoi han", "cach chuc", "noi quy", "bien ban", "vi pham", "xu phat", "bi phat", "phat tien", "muc phat",
    "thoi gio", "gio lam", "lam them", "tang ca", "ca dem", "ban dem", "nghi phep", "phep nam", "nghi le", "nghi tet", "nghi tuan", "nghi hang tuan", "nghi hang nam", "nghi giua gio", "nghi chuyen ca", "nghi bu", "nghi om", "nghi viec rieng", "khong huong luong",
    "bao hiem", "bhxh", "bhtn", "bhyt", "thai san", "sinh con", "mang thai", "nuoi con", "om dau", "duong suc", "huu tri", "nghi huu", "tuoi huu", "luong huu", "tu tuat", "mai tang", "so bhxh", "chot so", "rut mot lan",
    "that nghiep", "dich vu viec lam", "bao luu",
    "an toan", "ve sinh", "atvsld", "tai nan", "tnld", "benh nghe nghiep", "bnn", "bao ho", "kham suc khoe", "suy giam kha nang", "giam dinh", "nang nhoc", "doc hai", "nguy hiem", "sat lo", "kiem dinh", "nghiem ngat",
    "cong doan", "dinh cong", "thuong luong", "thoa uoc", "doi thoai", "tranh chap", "hoa giai", "khieu nai", "to cao", "khoi kien", "toa an", "thanh tra", "trieu tap", "vang mat",
    "nuoc ngoai", "work permit", "giay phep", "gpld", "chuyen gia",
    "chua thanh nien", "khuyet tat", "giup viec", "cho thue lai", "nguoi cao tuoi",
    "dat coc", "the chap", "giu bang", "van bang", "chung chi", "giay to", "can cuoc", "cccd", "cmnd", "ho chieu", "bi mat kinh doanh", "bi mat cong nghe",
    "dieu ", "khoan ", "diem ", "bo luat", "luat ", "nghi dinh", "thong tu", "quyet dinh", "phap luat", "quy dinh", "vbhn", "nd-cp", "nd cp", "quyen loi", "nghia vu", "che do",
    "vung i", "vung ii", "vung iii", "vung iv", "vung 1", "vung 2", "vung 3", "vung 4", "toi thieu vung",
    "di tre", "ve som", "nghi khong phep", "cham cong", "van tay", "dong phuc",
    "chuyen cong tac", "dieu chuyen", "bo tri", "giam bien che", "cat giam", "co cau", "dong cua", "pha san", "giai the", "sap nhap",
    "to lai", "tau bay", "phi cong", "tiep vien", "thuyen vien", "tau bien",
    "dai hoc", "cao dang", "trung cap", "ky su", "cu nhan", "pho thong", "bao ve", "tap vu", "phu kho", "van phong",
    "dao tao", "hoc phi", "cam ket", "hoan tra chi phi",
    "quay roi", "nguoc dai", "danh dap", "hanh hung", "cuong buc", "phan biet doi xu",
    "kpi", "doanh so", "hoa hong", "tien an", "xang xe", "chuyen can", "tham nien",
)

# Diacritic-folded markers indicating a short follow-up turn or clarification reply
# when conversation history already exists.
FOLLOWUP_CONTEXT_FOLDED_SIGNALS = (
    "con ", "the con", "vay ", "neu vay", "nhu vay", "the thi", "the neu", "con neu", "ngoai ra",
    "thi sao", "truong hop do", "truong hop nay", "truong hop tren", "nhu tren", "cai do", "cai nay",
    "khi do", "luc do", "vua roi", "o tren", "dieu do", "dieu nay", "van de do", "van de nay",
    "muc do", "khoan do", "so tien do", "ben do", "gio do", "muc luong do", "cung ",
    "muc tinh", "cach tinh", "tinh the nao", "tinh nhu the nao", "tinh ra sao", "tinh sao",
    "doi lai", "ap dung", "hieu luc", "ho so", "thu tuc", "nop o dau", "bao cho ai",
    "khong ro", "toi khong ro", "dong y", "khong dong y",
    "co duoc khong", "duoc khong", "dung khong", "hop phap khong", "trai luat khong",
    "bao lau", "bao nhieu ngay", "bao nhieu thang", "may ngay", "may thang", "bao nhieu phan tram",
    "neu co", "neu khong", "co phai", "vung ", "loai ", "cap ", "bac ",
)

EXPLICIT_OFF_TOPIC_SIGNALS = (
    "con chó", "con mèo", "con heo", "con lợn", "con gà", "con vịt", "con khỉ", "thú cưng",
    "nấu ăn", "công thức nấu", "cách nấu", "hôm nay ăn gì", "phở bò", "bún bò",
    "thời tiết", "dự báo thời tiết", "nhiệt độ hôm nay",
    "bóng đá", "world cup", "ngoại hạng anh", "việt vị", "cá cược", "đánh bài", "xổ số", "vietlott", "lô đề",
    "ca sĩ", "diễn viên", "sơn tùng", "showbiz", "hát một bài", "kể chuyện cười",
    "giá vàng", "chứng khoán", "bitcoin", "tiền ảo", "forex",
    "machine learning", "deep learning", "viết code", "lập trình python", "giải phương trình", "đạo hàm", "tích phân",
    "đăng kiểm xe", "đăng kiểm ô tô", "sang tên xe",
    "visa du lịch", "xin cấp visa", "du lịch tự túc",
    "cài đặt hệ điều hành", "windows 11", "usb boot", "sốt xuất huyết", "điều trị bệnh tại nhà",
)

# Accept each correctly accented word or its unaccented spelling, but do not
# collapse different Vietnamese words into one veto ("lở đe" != "lô đề",
# "còn chờ" != "con chó"). Word boundaries also keep "ca sinh" out of "ca sĩ".
_OFF_TOPIC_PATTERNS = tuple(
    re.compile(
        r"(?<!\w)"
        + r"\s+".join(
            "(?:" + "|".join(re.escape(alias) for alias in dict.fromkeys((word, fold_vietnamese(word)))) + ")"
            for word in signal.split()
        )
        + r"(?!\w)"
    )
    for signal in EXPLICIT_OFF_TOPIC_SIGNALS
)


def _has_explicit_off_topic_signal(query: str) -> bool:
    normalized = unicodedata.normalize("NFC", query or "").lower()
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    for pattern in _OFF_TOPIC_PATTERNS:
        for match in pattern.finditer(normalized):
            # With no accents, "lo de doa" is "lở đe dọa". Gambling followed
            # by a threat would be "lo de de doa", which still matches.
            if match.group() == "lo de" and re.match(r"\s+doa(?:\s|$)", normalized[match.end():]):
                continue
            return True
    return False


_MATH_TRIVIA_RE = re.compile(r"\b\d+\s*(?:[\+\-\*\/x]|cong|tru|nhan|chia)\s*\d+\b")
_EMPLOYMENT_CONSEQUENCE_RE = re.compile(
    r"\b(?:hdld|hop dong lao dong)\b.*\b(?:xu ly|cham dut|tam hoan)\b"
    r"|\b(?:cham dut|tam hoan)\b.*\b(?:hdld|hop dong lao dong)\b"
    r"|\b(?:sa thai|ky luat lao dong|hinh thuc ky luat|xu ly ky luat)\b"
)
_CRIMINAL_CONTEXT_SIGNALS = {"trộm cắp", "phạt tù", "hình sự"}
_NUMERIC_SLOT_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_SHORT_CONFIRMATIONS = {"co", "khong", "dung", "dung roi", "chua", "chua co", "roi", "co giay", "khong co"}


def asks_unspecified_days_off(query: str) -> bool:
    return bool(re.fullmatch(
        r"(?:(?:cho (?:(?:toi|em|minh) )?hoi|xin hoi) )?(?:(?:nguoi lao dong|nhan vien|toi|em|minh) )?"
        r"(?:(?:co|duoc) )?(?:(?:may|bao nhieu) ngay nghi|nghi (?:may|bao nhieu) ngay|"
        r"(?:so )?ngay nghi(?: (?:la )?(?:may|bao nhieu)(?: ngay)?)?)(?: (?:vay|nhi|nhe|a))?",
        fold_vietnamese(query),
    ))


def has_labor_or_legal_signal(query: str) -> bool:
    """Returns True if the query contains any Vietnamese labor, workplace, insurance, or statutory signal."""
    folded = fold_vietnamese(query or "")
    if not folded:
        return False
    padded = f" {folded} "
    weekly_rest = (re.search(r"\b(?:moi|hang) tuan\b", padded) and re.search(
        r"\b(?:duoc|quyen|gio|ngay) nghi(?: ngoi)?\b", padded) and re.search(r"\b(?:it nhat|toi thieu|lien tuc|may (?:gio|ngay)|bao nhieu (?:gio|ngay))\b", padded))
    if (any(sig in padded for sig in LABOR_LEGAL_FOLDED_SIGNALS) or weekly_rest or is_birth_leave_question(query)
            or asks_unspecified_days_off(query)):
        return True
    if "truong ban trong tai" in folded:
        from rag.labor_disputes import mentions_labor_arbitration_panel
        if mentions_labor_arbitration_panel(folded):
            return True
    if re.search(r"\b(?:lam (?:theo )?ca (?:\d|ngay\b|dem\b|xoay\b)|giua ca.{0,32}\bnghi|"
                 r"(?:khoang nghi|nghi) giua (?:hai|2) ca|(?:truoc khi|nghi) (?:chuyen|doi) ca)\b", folded):
        return True
    from rag.employee_questions import family_leave_topic
    return family_leave_topic(folded) is not None


def _is_math_trivia(query: str) -> bool:
    # Operators must be checked before punctuation is folded away. Dates,
    # hour ranges and amounts inside labor questions are not math trivia.
    return not DATE_REPLY.fullmatch(query.strip()) and not has_labor_or_legal_signal(query) and bool(
        _MATH_TRIVIA_RE.search(query.lower())
        or _MATH_TRIVIA_RE.search(fold_vietnamese(query))
    )


def is_contextual_followup(query: str, has_history: bool = False) -> bool:
    """Returns True when an active conversation turn is a valid follow-up or clarification answer."""
    if not has_history:
        return False
    folded = fold_vietnamese(query or "")
    if not folded:
        return False
    padded = f" {folded} "
    if _has_explicit_off_topic_signal(query):
        return False
    if _is_math_trivia(query):
        return False
    if folded in _SHORT_CONFIRMATIONS:
        return True
    if any(sig in padded for sig in FOLLOWUP_CONTEXT_FOLDED_SIGNALS):
        return True
    if _NUMERIC_SLOT_RE.search(folded) and len(folded.split()) <= 10:
        return True
    return False


def is_out_of_scope_query(query: str, has_history: bool = False) -> bool:
    """Fast deterministic check for whether a query is outside Vietnam labor law scope."""
    if not query or not isinstance(query, str) or not query.strip():
        return False
    norm_query = unicodedata.normalize("NFC", query).strip().lower()
    if detect_smalltalk(norm_query, has_history=has_history) is not None:
        return False

    from rag.cantho_official_grounding import queries_cantho_official_match
    if queries_cantho_official_match(query):
        return False

    folded = fold_vietnamese(norm_query)
    # Residential rent/deposit disputes do not become employment matters merely
    # because they contain 'hợp đồng' or 'đặt cọc'. Employer housing is separate.
    # Without a word boundary, "chủ nhà" also matches every "Chủ nhật" shift.
    residential = re.search(r"\b(?:chu nha|thue (?:nha|phong)|hop dong thue|tien (?:thue|coc) phong)\b", folded)
    employment_context = re.search(r"nguoi su dung lao dong|nguoi lao dong|nhan vien|cong nhan|hdld|hop dong lao dong|luong|nghi viec|sa thai", folded)
    domestic_employment = (re.search(r"nguoi giup viec|giup viec (?:gia dinh|nha)", folded)
                           and not re.search(r"hop dong thue|nguoi thue (?:phong|nha)|tien coc (?:phong|nha)", folded))
    if residential and not (employment_context or domestic_employment):
        return True
    # A request to apply foreign law is distinct from applying Vietnamese law
    # to a foreign worker. Do not generate a domestic-law answer for it.
    if re.search(r"\btheo (?:phap )?luat (?:lien bang |cua )?(?:hoa ky|my|vuong quoc anh|cong hoa phap|nhat ban|han quoc)\b", folded):
        return True
    # Legal vocabulary alone does not put tax/property/criminal advice in scope.
    # Preserve employment questions that merely mention these as background.
    unrelated = re.search(
        r"141\s*/\s*2026|thue (?:ho kinh doanh|thu nhap doanh nghiep|gia tri gia tang)|"
        r"(?:tinh|nop|ke khai|quyet toan|mien|giam) thue|tranh chap dat|"
        r"thua ke|ly hon|chia tai san|phat nguoi|giao thong|cau thanh toi|chiem doat tai san|"
        r"chuyen nhuong co phan|xet tuyen dai hoc|nghia vu quan su|goi nhap ngu|"
        r"khai bao tam tru|tam tru tai|hop dong tang cho|an toan thuc pham|giay phep xay dung|"
        r"khoan vay|phi tra no|tieng on.*khu dan cu|khu dan cu.*tieng on|"
        r"goi thau|chi dinh thau|boi nho danh du|nho rang|phi luu (?:kho|container)|tien luu container", folded)
    employment_question = re.search(
        r"(?:luong|bhxh|bao hiem xa hoi|hdld|hop dong lao dong|sa thai|nghi viec|"
        r"ky luat|quyen loi lao dong|tro cap thoi viec|that nghiep|thu viec|tai nan lao dong|"
        r"benh nghe nghiep|an toan lao dong|gio lam viec|bao ho lao dong|bao hiem y te|bhyt)", folded)
    # Stripping accents turns both “hồ sơ do” and “sơ đồ” into a match for “sổ đỏ”.
    land_certificate = re.search(r"\bsổ đỏ\b|(?<!hồ )(?<!ho )\bso do\b", norm_query)
    if (unrelated or land_certificate) and not employment_question:
        return True
    is_foreign_labor = any(k in norm_query for k in ["giấy phép lao động", "work permit", "làm việc", "lao động", "gplđ"])
    # A criminal event can be the premise of a labor-law question about an
    # employment contract or discipline, rather than a request for criminal law.
    asks_employment_consequence = bool(_EMPLOYMENT_CONSEQUENCE_RE.search(folded))
    has_explicit_oos = (
        any(
            k in norm_query
            for k in QueryRouter.OUT_OF_SCOPE_SIGNALS
            if not (k in _CRIMINAL_CONTEXT_SIGNALS and asks_employment_consequence)
        )
        or _has_explicit_off_topic_signal(norm_query)
        or _is_math_trivia(norm_query)
    )
    if has_explicit_oos and not (("người nước ngoài" in norm_query or "kết hôn với người nước ngoài" in norm_query) and is_foreign_labor):
        return True

    from rag.shift_rest import mentions_shift_rest
    if has_labor_or_legal_signal(norm_query) or mentions_shift_rest(folded):
        return False

    if is_contextual_followup(norm_query, has_history=has_history):
        return False

    return True


@dataclass
class RouteDecision:
    """Encapsulates the deterministic routing decision for a query."""
    strategy: str  # "exact_reference" | "hybrid" | "out_of_scope" | "smalltalk"
    reason: str
    detected_article: Optional[int] = None
    detected_clause: Optional[int] = None
    detected_doc_no: Optional[str] = None
    metadata_filter: Dict[str, Any] = field(default_factory=dict)
    # Phase 5B statutory semantic flags:
    intent: Optional[str] = None  # "termination_notice" | "probation" | "wage" | "overtime" | "general"
    is_special_occupation: bool = False
    needs_clarification: bool = False
    clarification_reason: Optional[str] = None
    # Phase 5D actor & intent flags:
    actor: str = "UNKNOWN"  # "EMPLOYEE" | "EMPLOYER" | "BOTH" | "UNKNOWN"
    legal_intent: str = "SUBSTANTIVE_RULE"  # "SUBSTANTIVE_RULE" | "SANCTION" | "BOTH"
    augmented_query: Optional[str] = None
    # Phase 5G Domain & Status-Aware flags:
    domain: str = "CORE_LABOR"  # Includes specialized labor domains such as COLLECTIVE_LABOR.
    target_domains: List[str] = field(default_factory=lambda: ["CORE_LABOR"])
    scope_tier: str = "core"  # "core" | "extended"
    target_status: str = "CURRENT"  # "CURRENT" | "PARTIALLY_EFFECTIVE" | "ANY"

    def is_exact_reference(self) -> bool:
        return self.strategy == "exact_reference"

    @property
    def is_out_of_scope(self) -> bool:
        return self.strategy == "out_of_scope"


class QueryRouter:
    """Deterministic statutory query analyzer and retrieval router."""

    # Regex patterns for explicit legal references (case-insensitive)
    ARTICLE_PATTERN = re.compile(r"\bđiều\s+(\d+)\b", re.IGNORECASE)
    CLAUSE_PATTERN = re.compile(r"\bkhoản\s+(\d+)\b", re.IGNORECASE)
    POINT_PATTERN = re.compile(r"\bđiểm\s+([a-zđ])\b", re.IGNORECASE)

    # Official document numbers in Vietnam legal system
    DOC_NO_PATTERN = re.compile(
        r"\b(\d+/(?:20\d\d/)?(?:nđ-cp|vbhn-vpqh|tt-blđtbxh|qđ-ttg|qh\d+|vbhn))\b",
        re.IGNORECASE
    )

    # Document abbreviations
    DOC_ALIAS_PATTERNS = {
        "bộ luật lao động": "18/VBHN-VPQH",
        "bllđ": "18/VBHN-VPQH",
        "nghị định 145": "145/2020/NĐ-CP",
        "nd 145": "145/2020/NĐ-CP",
        "nghị định 293": "293/2025/NĐ-CP",
        "lương tối thiểu 2025": "293/2025/NĐ-CP",
        "nghị định 12": "12/2022/NĐ-CP",
        "nghị định 283": "283/2026/NĐ-CP",
        "xử phạt lao động": "283/2026/NĐ-CP",
        "nghị định 337": "337/2025/NĐ-CP",
        "hợp đồng điện tử": "337/2025/NĐ-CP",
        "thông tư 08": "08/2026/TT-BNV",
        # Phase 5G Extended Document Aliases:
        "nghị định 135": "135/2020/NĐ-CP",
        "nd 135": "135/2020/NĐ-CP",
        "tuổi nghỉ hưu": "135/2020/NĐ-CP",
        "luật việc làm": "74/2025/QH15",
        "luật việc làm 2025": "74/2025/QH15",
        "nghị định 374": "374/2025/NĐ-CP",
        "nd 374": "374/2025/NĐ-CP",
        "nghị định 219": "219/2025/NĐ-CP",
        "nd 219": "219/2025/NĐ-CP",
        "lao động nước ngoài": "219/2025/NĐ-CP",
        "giấy phép lao động": "219/2025/NĐ-CP",
        # Phase 5H Wave 2 Document Aliases:
        "58/vbhn": "58/VBHN-VPQH",
        "58/vbhn-vpqh": "58/VBHN-VPQH",
        "luật bảo hiểm xã hội": "58/VBHN-VPQH",
        "luật bhxh": "58/VBHN-VPQH",
        "nghị định 158": "158/2025/NĐ-CP",
        "nd 158": "158/2025/NĐ-CP",
        "nghị định 159": "159/2025/NĐ-CP",
        "nd 159": "159/2025/NĐ-CP",
        "thông tư 12": "12/2025/TT-BNV",
        "tt 12": "12/2025/TT-BNV",
        "nghị định 176": "176/2025/NĐ-CP",
        "nd 176": "176/2025/NĐ-CP",
        "luật 84": "84/2015/QH13",
        "luật an toàn vệ sinh lao động": "84/2015/QH13",
        "luật atvslđ": "84/2015/QH13",
        "nghị định 39": "39/2016/NĐ-CP",
        "nd 39": "39/2016/NĐ-CP",
        "04/vbhn": "04/VBHN-BNV",
        "04/vbhn-bnv": "04/VBHN-BNV",
        "05/vbhn": "05/VBHN-BNV",
        "05/vbhn-bnv": "05/VBHN-BNV",
        "06/vbhn": "06/VBHN-BNV",
        "06/vbhn-bnv": "06/VBHN-BNV",
    }

    # Phase 5G Domain Signal Groups
    RETIREMENT_SIGNALS = [
        "nghỉ hưu", "tuổi nghỉ hưu", "tuổi hưu", "bao giờ được nghỉ hưu",
        "khi nào được nghỉ hưu", "bao giờ nghỉ hưu", "khi nào nghỉ hưu", "nghỉ hưu sớm",
        "lộ trình nghỉ hưu", "lộ trình tăng tuổi hưu", "nghề nặng nhọc nghỉ hưu",
        "suy giảm khả năng lao động nghỉ hưu", "thời điểm nghỉ hưu",
        "135/2020", "nghị định 135", "nd 135",
    ]

    UNEMPLOYMENT_SIGNALS = [
        "thất nghiệp", "trợ cấp thất nghiệp", "bảo hiểm thất nghiệp", "bhtn",
        "hưởng thất nghiệp", "nộp hồ sơ thất nghiệp", "trung tâm dịch vụ việc làm",
        "thời gian hưởng trợ cấp thất nghiệp", "mức hưởng trợ cấp thất nghiệp",
        "điều kiện hưởng trợ cấp thất nghiệp", "chấm dứt hưởng trợ cấp thất nghiệp",
        "bảo lưu thời gian đóng bảo hiểm thất nghiệp", "bảo lưu thời gian đóng bhtn",
        "thông báo tìm kiếm việc làm", "luật việc làm", "nghị định 374", "74/2025", "374/2025",
    ]

    FOREIGN_WORKER_SIGNALS = [
        "người nước ngoài", "lao động nước ngoài", "người lao động nước ngoài",
        "quốc tịch nước ngoài", "work permit", "giấy phép lao động", "gplđ",
        "miễn giấy phép lao động", "không thuộc diện cấp giấy phép lao động",
        "chuyên gia nước ngoài", "lao động kỹ thuật nước ngoài", "giám đốc điều hành nước ngoài",
        "thời hạn giấy phép lao động", "gia hạn giấy phép lao động", "cấp lại giấy phép lao động",
        "thu hồi giấy phép lao động", "người hàn quốc", "người trung quốc", "người nhật", "người mỹ",
        "người nước ngoài làm việc tại việt nam", "nghị định 219", "nd 219", "219/2025",
    ]

    # Phase 5H Wave 2 Domain Signal Groups
    SOCIAL_INSURANCE_SIGNALS = [
        "bảo hiểm xã hội", "bhxh", "bhxh bắt buộc", "bhxh tự nguyện", "rút bhxh",
        "bhxh một lần", "rút một lần", "rút bảo hiểm một lần", "thai sản", "nghỉ thai sản",
        "sinh con", "ốm đau", "chế độ ốm đau", "nghỉ ốm", "tiền ốm đau", "lương hưu",
        "tỷ lệ lương hưu", "điều kiện hưởng lương hưu", "tử tuất", "mai táng phí",
        "tuất hàng tháng", "tuất một lần", "sổ bhxh", "mức đóng bhxh", "đóng bhxh",
        "58/vbhn", "nghị định 158", "nghị định 159", "thông tư 12", "158/2025",
        "159/2025", "12/2025", "nghị định 176", "176/2025", "hưu trí xã hội",
        "trợ cấp hưu trí xã hội",
    ]

    COLLECTIVE_LABOR_SIGNALS = [
        "đình công", "tranh chấp tập thể", "tranh chấp lao động tập thể",
        "thương lượng tập thể", "thỏa ước lao động tập thể",
    ]

    OCCUPATIONAL_SAFETY_SIGNALS = [
        "an toàn lao động", "vệ sinh lao động", "an toàn, vệ sinh lao động", "atvslđ",
        "trang thiết bị bảo hộ", "phương tiện bảo vệ cá nhân", "huấn luyện an toàn",
        "huấn luyện an toàn vệ sinh lao động", "khám sức khỏe định kỳ", "điều kiện an toàn",
        "nghĩa vụ an toàn", "quyền an toàn", "luật 84", "84/2015", "nghị định 39", "39/2016",
        "từ chối làm việc", "từ chối tiếp tục làm việc", "nguy cơ đe dọa tính mạng", "đe dọa trực tiếp đến tính mạng",
        "nguy cơ sạt lở", "sạt lở", "rời khỏi nơi làm việc", "rời khỏi khu vực", "nguy cơ tai nạn",
    ]

    OCCUPATIONAL_ACCIDENT_SIGNALS = [
        "tai nạn lao động", "tnlđ", "tnld", "bệnh nghề nghiệp", "bnn", "tnlđ-bnn",
        "bị tai nạn tại", "tai nạn khi đang làm", "tai nạn trên đường", "máy ép vào tay",
        "ngã giàn giáo", "điều trị tai nạn", "bồi thường tai nạn", "trợ cấp tai nạn",
        "suy giảm khả năng lao động", "giám định y khoa", "chi phí y tế tai nạn",
        "quỹ bảo hiểm tai nạn", "mức đóng quỹ tai nạn", "04/vbhn", "05/vbhn", "06/vbhn",
        "04/vbhn-bnv", "05/vbhn-bnv", "06/vbhn-bnv",
    ]

    # Semantic keyword groups for labor law intent analysis
    SPECIAL_OCCUPATION_SIGNALS = [
        "tổ lái", "tàu bay", "phi công", "tiếp viên hàng không", "hàng không",
        "bảo dưỡng tàu bay", "sửa chữa tàu bay", "điều độ bay", "thuyền viên",
        "tàu biển", "quản lý doanh nghiệp", "đặc thù",
    ]

    TERMINATION_NOTICE_SIGNALS = [
        "nghỉ việc", "thôi việc", "báo trước", "đơn phương chấm dứt",
        "công ty đơn phương", "doanh nghiệp đơn phương",
        "người sử dụng lao động đơn phương", "nsdlđ đơn phương",
        "tôi đơn phương", "người lao động đơn phương",
        "thời hạn báo trước", "hết hạn hợp đồng",
    ]

    PROBATION_SIGNALS = [
        "thử việc", "thời gian thử việc", "hợp đồng thử việc",
    ]

    JOB_TIER_SIGNALS = [
        "quản lý", "giám đốc", "tổng giám đốc", "hội đồng quản trị",
        "cao đẳng", "đại học", "kỹ sư", "cử nhân", "chuyên môn",
        "trung cấp", "công nhân kỹ thuật", "nhân viên nghiệp vụ",
        "lao động phổ thông", "bảo vệ", "tạp vụ", "phụ kho", "văn phòng",
        "công việc khác",
    ]

    AMBIGUOUS_DURATION_PATTERNS = [
        "thử việc 1 tháng", "thử việc 2 tháng", "thử việc 3 tháng", "thử việc 6 tháng",
        "thử việc 30 ngày", "thử việc 60 ngày", "thử việc 180 ngày",
        "bao lâu", "mấy tháng", "bao nhiêu tháng", "mấy ngày", "bao nhiêu ngày",
        "đúng không", "hợp pháp không", "được không", "đúng chưa", "quy định thế nào",
    ]

    CONTRACT_SPEC_SIGNALS = [
        "không xác định thời hạn", "kxdth", "vô thời hạn",
        "xác định thời hạn", "xdth",
        "dưới 12 tháng", "12 đến 36 tháng", "12-36 tháng", "từ 12",
        "1 năm", "2 năm", "3 năm", "01 năm", "02 năm", "03 năm",
        "dưới 1 năm", "trên 1 năm", "trên 3 năm",
        "tổ lái", "tàu bay", "phi công", "tiếp viên",
        "ngành nghề đặc thù", "công việc đặc thù",
        "giúp việc gia đình", "người giúp việc",
    ]

    CONTRACT_DURATION_PATTERN = re.compile(
        r"(?:hợp\s+đồng|hđlđ|hđ)(?:\s+(?:lao\s+động|làm\s+việc|xác\s+định\s+thời\s+hạn|có\s+thời\s+hạn|thời\s+hạn|của\s+tôi|của\s+em|của\s+mình|mới|cũ))*"
        r"\s*(?:là\s+|có\s+thời\s+hạn\s+|thời\s+hạn\s+|kéo\s+dài\s+|trong\s+)?\d+\s*(?:tháng|năm|ngày)\b"
        r"|\bthời\s+hạn(?:\s+hợp\s+đồng)?(?:\s+là)?\s+\d+\s*(?:tháng|năm|ngày)\b"
        r"|\b(?:ký|giao\s+kết|loại)\s+(?:mới\s+|lại\s+)?\d+\s*(?:tháng|năm)\b",
        re.IGNORECASE,
    )

    @classmethod
    def has_contract_specification(cls, norm_query: str) -> bool:
        """Returns True if the query specifies contract type, explicit duration, or special regime."""
        if any(k in norm_query for k in cls.CONTRACT_SPEC_SIGNALS):
            return True
        return bool(cls.CONTRACT_DURATION_PATTERN.search(norm_query))

    OUT_OF_SCOPE_SIGNALS = [
        "ly hôn", "đăng ký kết hôn", "thủ tục kết hôn", "kết hôn với người nước ngoài", "chia tài sản", "hôn nhân gia đình",
        "sổ đỏ", "đất nông nghiệp", "sang tên sổ", "quyền sử dụng đất",
        "mua bán nhà", "nhà đất", "thừa kế", "di chúc",
        "trộm cắp", "phạt tù", "hình sự",
        "thuế thu nhập doanh nghiệp", "trốn thuế", "thuế nhập khẩu", "thuế xuất nhập khẩu", "hải quan",
        "vượt đèn đỏ", "xe máy", "bằng lái xe", "giấy phép lái xe", "nồng độ cồn",
        "khởi kiện tranh chấp hợp đồng mua bán", "tranh chấp hợp đồng mua bán", "mua bán hàng hóa", "kiện đòi nợ", "vay tiền", "giấy viết tay",
        "thành lập công ty", "thành lập doanh nghiệp",
        "sở hữu trí tuệ", "nhãn hiệu độc quyền", "bản quyền",
    ]

    AMBIGUOUS_LABOR_PATTERNS = [
        (["nghỉ ngang", "nghi ngang", "nghỉ việc không báo trước", "nghỉ không báo trước"],
         "Bạn muốn nghỉ việc không báo trước vì lý do gì? (Ví dụ: công ty chậm lương, ngược đãi, hay bạn có lý do cá nhân muốn nghỉ sớm mà không báo trước?)"),
        (["trợ cấp thôi việc", "tiền trợ cấp thôi việc"],
         "Để được hưởng trợ cấp thôi việc theo Điều 46 BLLĐ, bạn cần đáp ứng điều kiện làm việc từ đủ 12 tháng trở lên và lý do chấm dứt hợp đồng hợp pháp. Bạn đã làm việc tại doanh nghiệp được bao lâu và lý do nghỉ việc là gì?"),
        (["làm thêm giờ tháng này có bị quá giờ", "quá giờ quy định không", "vượt quá giờ làm thêm"],
         "Để xác định có vượt quá trần làm thêm giờ hay không (tối đa không quá 40 giờ/tháng theo Điều 107 BLLĐ), bạn vui lòng cho biết cụ thể trong tháng này bạn đã làm thêm tổng cộng bao nhiêu giờ?"),
        (["sa thải tôi như vậy có đúng", "sa thải tôi vậy đúng", "sa thai toi vay dung", "bị sa thải như vậy", "công ty sa thải tôi có đúng"],
         "Công ty đưa ra lý do, hành vi vi phạm gì khi sa thải bạn và đã tổ chức cuộc họp xử lý kỷ luật lao động có sự tham gia của bạn chưa?"),
        (["đi làm ngày chủ nhật", "làm việc ngày chủ nhật", "làm ngày chủ nhật thì được tính lương"],
         "Tiền lương làm vào ngày Chủ nhật phụ thuộc vào việc ngày Chủ nhật có phải là ngày nghỉ hằng tuần theo nội quy/hợp đồng của bạn hay là ngày làm việc bình thường. Trong hợp đồng/nội quy công ty, ngày nghỉ hằng tuần của bạn là ngày nào?"),
        (["chuyển tôi sang làm công việc khác", "chuyển tôi sang làm việc khác", "chuyển sang làm việc khác trong công ty", "điều chuyển công việc khác"],
         "Theo Điều 29 BLLĐ, công ty chỉ được tạm thời chuyển bạn làm việc khác tối đa 60 ngày làm việc cộng dồn trong năm do nhu cầu đột xuất, thiên tai, dịch bệnh. Công ty nêu lý do gì và thời gian điều chuyển dự kiến là bao lâu?"),
        (["làm việc 1 năm thì được bao nhiêu ngày nghỉ phép", "làm việc 1 năm thì được bao nhiêu ngày phép"],
         "Số ngày nghỉ hằng năm khi làm đủ 12 tháng phụ thuộc vào điều kiện làm việc (Điều 113 BLLĐ): 12 ngày (điều kiện bình thường), 14 ngày (nghề nặng nhọc, độc hại hoặc lao động chưa thành niên, khuyết tật), 16 ngày (đặc biệt nặng nhọc, độc hại). Công việc của bạn thuộc điều kiện nào?"),
        (["bắt tôi đóng tiền phạt vì vi phạm nội quy", "phạt tiền vì vi phạm nội quy", "phạt tiền trừ lương", "nộp tiền phạt vì vi phạm nội quy"],
         "Theo Điều 127 BLLĐ, công ty bị nghiêm cấm phạt tiền hoặc trừ lương thay cho xử lý kỷ luật lao động. Tuy nhiên, nếu bạn gây hư hỏng tài sản thì công ty có quyền yêu cầu bồi thường theo Điều 129. Vi phạm của bạn là vi phạm nội quy thông thường hay có gây thiệt hại tài sản cho công ty?"),
        (["trừ 50% tiền lương", "trừ lương như vậy có đúng", "tru luong nhu vay co dung", "khấu trừ 50% lương"],
         "Theo Điều 102 Khoản 3 BLLĐ, mức khấu trừ tiền lương hằng tháng không được quá 30% tiền lương thực lĩnh của người lao động. Công ty trừ lương của bạn vì lý do gì (ví dụ: bồi thường thiệt hại tài sản hay lý do nào khác)?"),
        (["hợp đồng thử việc của tôi hết hạn công ty không nói gì", "hết hạn thử việc công ty không nói gì", "hết thời gian thử việc mà công ty im lặng"],
         "Hai bên ký hợp đồng thử việc riêng hay thỏa thuận nội dung thử việc trong hợp đồng lao động? Sau khi hết hạn thử việc, bạn có tiếp tục đến làm việc bình thường tại công ty không?"),
        (["chậm đóng bảo hiểm xã hội", "nợ bảo hiểm xã hội", "không đóng bảo hiểm xã hội"],
         "Công ty đã chậm đóng bảo hiểm xã hội cho bạn trong bao lâu, và bạn đang muốn khiếu nại đến cơ quan chức năng hay muốn căn cứ vào đó để đơn phương chấm dứt hợp đồng lao động (theo Điều 35 Khoản 2 Điểm đ BLLĐ)?"),
        (["làm ca đêm có được trả thêm tiền phụ cấp", "tôi làm ca đêm được trả thêm bao nhiêu", "phụ cấp ca đêm"],
         "Theo Điều 98 BLLĐ, người lao động làm việc vào ban đêm (từ 22h đến 6h) được trả thêm ít nhất 30% lương. Ca làm việc của bạn là ca bình thường vào ban đêm hay bạn làm thêm giờ vào ban đêm?"),
        (["chuyển ngày nghỉ phép năm của tôi sang năm sau", "chuyển ngày nghỉ phép năm sang năm sau", "gộp ngày nghỉ phép năm sang năm sau"],
         "Theo Điều 113 Khoản 4 BLLĐ, người lao động có thể thỏa thuận với người sử dụng lao động để nghỉ phép năm gộp tối đa 03 năm một lần. Việc chuyển phép năm này là do công ty tự ý quyết định hay hai bên đã có thỏa thuận từ trước?"),
        (["mất việc do dịch bệnh", "mất việc vì dịch bệnh", "nghỉ việc do dịch bệnh"],
         "Công ty cho bạn thôi việc theo diện đơn phương chấm dứt hợp đồng (Điều 36) hay cho thôi việc do thay đổi cơ cấu công nghệ hoặc vì lý do kinh tế (Điều 42, được nhận trợ cấp mất việc làm theo Điều 47 BLLĐ)?"),
        (["tạm hoãn hợp đồng của tôi có đúng", "tạm hoãn hợp đồng có đúng"],
         "Lý do công ty đưa ra để tạm hoãn hợp đồng là gì (ví dụ: thỏa thuận hai bên, nghĩa vụ quân sự, tạm giam, tạm giữ theo Điều 30 BLLĐ)?"),
        (["làm thêm như vậy được bao nhiêu", "lam them nhu vay duoc bao nhieu"],
         "Bạn làm thêm vào thời điểm nào (ngày thường, ngày nghỉ hằng tuần, hay ngày lễ/tết; vào ban ngày hay ban đêm từ 22h-6h)?"),
        (["cho tôi nghỉ có đúng", "cho toi nghi co dung", "đuổi việc tôi có đúng", "đơn phương chấm dứt hợp đồng với tôi vậy đúng"],
         "Công ty đưa ra lý do gì để cho bạn thôi việc và đã thông báo trước cho bạn bao nhiêu ngày?"),
        (["hợp đồng thử việc của tôi có được trả lương"],
         "Mức lương thỏa thuận cho vị trí chính thức của bạn là bao nhiêu? (Theo Điều 26 BLLĐ, lương thử việc ít nhất bằng 85% mức lương của công việc đó)."),
        (["công ty bắt tôi làm thêm giờ có được", "ep lam them gio", "bắt làm thêm giờ"],
         "Trường hợp làm thêm giờ của bạn là đột xuất do thiên tai, hỏa hoạn (Điều 108 BLLĐ) hay công việc sản xuất kinh doanh thông thường mà bạn chưa đồng ý (Điều 107 BLLĐ)?"),
        (["nghỉ ốm đau thì được hưởng chế độ gì"],
         "Bạn đã tham gia bảo hiểm xã hội bắt buộc chưa và đã có giấy chứng nhận nghỉ việc hưởng BHXH của cơ sở y tế chưa?"),
        (["thời gian thử việc của tôi là bao lâu"],
         "Bạn đang làm việc ở vị trí nào hoặc công việc yêu cầu trình độ chuyên môn gì (người quản lý doanh nghiệp, cao đẳng trở lên, trung cấp/kỹ thuật, hay công việc khác)?"),
        (["đơn phương chấm dứt hợp đồng có phải bồi thường"],
         "Bạn chấm dứt hợp đồng có tuân thủ đúng thời hạn báo trước và lý do theo quy định tại Điều 35 BLLĐ không?"),
        (["nghỉ thai sản xong đi làm lại có được bố trí việc cũ"],
         "Công việc cũ của bạn hiện có còn tồn tại không hay doanh nghiệp đã thay đổi cơ cấu sản xuất?"),
        (["làm việc vào ngày nghỉ hằng tuần được tính lương"],
         "Bạn làm thêm vào ban ngày hay ban đêm của ngày nghỉ hằng tuần?"),
        (["bị tai nạn lao động công ty bồi thường bao nhiêu"],
         "Tai nạn xảy ra do lỗi của ai và bạn đã được giám định tỷ lệ suy giảm khả năng lao động là bao nhiêu %?"),
    ]

    def route(self, query: str, has_history: bool = False) -> RouteDecision:
        """Analyzes query text and determines the optimal retrieval route.
        
        Args:
            query: Normalized user query.
            has_history: Whether prior conversation turns exist in the active session.
            
        Returns:
            RouteDecision indicating strategy ('exact_reference' or 'hybrid' or 'out_of_scope')
            and extracted statutory metadata filters and semantic flags.
        """
        if not query or not isinstance(query, str):
            return RouteDecision(strategy="hybrid", reason="Empty query")

        norm_query = unicodedata.normalize("NFC", query).strip().lower()

        # -1. Conversational small talk (greeting / thanks / identity) never
        # needs statutory retrieval.
        smalltalk = detect_smalltalk(norm_query, has_history=has_history)
        if smalltalk is not None:
            return RouteDecision(
                strategy="smalltalk",
                reason=f"Conversational: {smalltalk.intent}",
                intent=smalltalk.intent,
                domain="CONVERSATION",
                target_domains=["CONVERSATION"],
            )

        # 0. Out-of-scope check (with exemption for foreign marriage labor rights & contextual followups)
        if is_out_of_scope_query(query, has_history=has_history):
            return RouteDecision(
                strategy="out_of_scope",
                reason="Câu hỏi nằm ngoài phạm vi pháp luật lao động Việt Nam",
                needs_clarification=False,
                domain="UNKNOWN",
                target_domains=["UNKNOWN"],
                scope_tier="core",
            )

        # 0B. Domain & Status-Aware Classification (Phase 5G & Phase 5H)
        has_accident = any(k in norm_query for k in self.OCCUPATIONAL_ACCIDENT_SIGNALS) or any(k in norm_query for k in [
            "tai nạn", "bị tai nạn", "tnlđ", "tnld", "bệnh nghề nghiệp", "suy giảm khả năng lao động", "knlđ", "suy giảm knlđ", "quy chuẩn an toàn"
        ])
        has_safety = (any(k in norm_query for k in self.OCCUPATIONAL_SAFETY_SIGNALS) or "an toàn vệ sinh" in norm_query) and not has_accident
        has_social_ins = any(k in norm_query for k in self.SOCIAL_INSURANCE_SIGNALS) or any(k in norm_query for k in [
            "bảo hiểm xã hội", "bhxh", "thai sản", "nghỉ sinh", "ốm đau", "hưu trí xã hội", "rút một lần", "mai táng"
        ])
        has_unemployment = any(k in norm_query for k in self.UNEMPLOYMENT_SIGNALS)
        has_retirement = (any(k in norm_query for k in self.RETIREMENT_SIGNALS) or "135/2020" in norm_query) and not ("đóng bhxh" in norm_query or "năm đóng" in norm_query)
        has_foreign = any(k in norm_query for k in self.FOREIGN_WORKER_SIGNALS)
        has_collective_labor = (
            any(k in norm_query for k in self.COLLECTIVE_LABOR_SIGNALS)
            or workplace_lockout_request(norm_query)
        )
        has_core_labor = any(k in norm_query for k in [
            "chấm dứt hợp đồng", "chấm dứt hđlđ", "hết hạn hợp đồng", "hết hạn hđlđ",
            "sa thải", "bồi thường hợp đồng", "đơn phương", "thôi việc", "mất việc",
            "trợ cấp thôi việc", "trợ cấp mất việc", "hợp đồng lao động", "hợp đồng lao động mới",
            "thử việc", "ca đêm", "nghỉ không hưởng lương", "công ty trả lương",
            "công ty có phải trả lương", "thuế thu nhập cá nhân", "thuế tncn"
        ])

        # Distinguish retirement age/timing (ND 135) from pension eligibility/contributions (BHXH)
        # and from elderly worker re-employment (BLLĐ Điều 148-149).
        is_retirement_timing = any(k in norm_query for k in [
            "tuổi nghỉ hưu", "tuổi hưu", "lộ trình nghỉ hưu", "lộ trình tăng tuổi hưu",
            "thời điểm nghỉ hưu", "thời điểm hưởng lương hưu", "135/2020", "nghị định 135", "nd 135", "nghỉ hưu sớm"
        ])
        pension_facts = affirmative_retirement_text(norm_query)
        is_elderly_reemployment = (
            any(k in pension_facts for k in ["người lao động cao tuổi", "lao động cao tuổi"])
            or (
                any(k in pension_facts for k in ["đã nghỉ hưu", "đang hưởng lương hưu", "sau khi nghỉ hưu", "người cao tuổi"])
                and any(k in norm_query for k in [
                    "đi làm", "xin đi làm", "làm lại", "tiếp tục làm", "ký hợp đồng",
                    "ký kết hợp đồng", "giao kết", "sử dụng", "làm bảo vệ",
                ])
            )
        ) and not pensioner_contribution_question(norm_query) and not is_retirement_timing and not any(
            k in norm_query for k in ["tỷ lệ lương hưu", "mức lương hưu", "điều kiện hưởng lương hưu", "mới đóng", "chưa đủ"]
        )
        if is_elderly_reemployment:
            has_retirement = False
            has_core_labor = True
            if not any(k in norm_query for k in ["bhxh", "bảo hiểm", "mức đóng", "đóng thêm", "chế độ ốm đau", "thai sản"]):
                has_social_ins = False
        elif is_retirement_timing and not any(k in norm_query for k in ["đóng bhxh", "mức đóng", "năm đóng", "bhxh tự nguyện", "rút một lần", "thai sản", "ốm đau"]):
            has_social_ins = False
            has_retirement = True

        # Dual-intent / Cross-domain conditions:
        is_cross_domain = False
        target_domains = []

        # 1. Unemployment + (Social Insurance or Core Labor or Foreign)
        if has_unemployment and (has_social_ins or has_core_labor or has_foreign):
            is_cross_domain = True
            target_domains = ["UNEMPLOYMENT_INSURANCE"]
            if has_social_ins:
                target_domains.append("SOCIAL_INSURANCE")
            if has_core_labor:
                target_domains.append("CORE_LABOR")
            if has_foreign:
                target_domains.append("FOREIGN_WORKER")

        # 2. Accident + (Core Labor or distinct Social Insurance)
        elif has_accident and (
            "công ty trả gì và bhxh" in norm_query
            or "công ty phải trả gì và bhxh" in norm_query
            or ("công ty" in norm_query and "bhxh giải quyết" in norm_query)
            or ("công ty" in norm_query and "bảo hiểm giải quyết" in norm_query)
            or "qua đời do tai nạn" in norm_query
            or "chết do tai nạn" in norm_query
            or "tai nạn giao thông" in norm_query
            or "ca đêm" in norm_query
            or "hết hạn hợp đồng" in norm_query
        ):
            is_cross_domain = True
            target_domains = ["OCCUPATIONAL_ACCIDENT_DISEASE", "CORE_LABOR"]
            if has_social_ins:
                target_domains.append("SOCIAL_INSURANCE")

        # 3. Social Insurance + Core Labor
        elif has_social_ins and (
            "công ty trả lương hay bhxh" in norm_query
            or "công ty trả hay bhxh" in norm_query
            or "công ty có phải trả lương" in norm_query
            or "công ty trả tiền trợ cấp thôi việc" in norm_query
            or "hợp đồng lao động mới" in norm_query
            or is_elderly_reemployment
            or "chăm sóc vợ sinh mổ" in norm_query
            or "thuế thu nhập cá nhân" in norm_query
            or "thuế tncn" in norm_query
            or "nghỉ không hưởng lương" in norm_query
            or ("thử việc" in norm_query and ("bhxh" in norm_query or "bảo hiểm" in norm_query))
            or (("chấm dứt" in norm_query or "sa thải" in norm_query) and ("thai sản" in norm_query or "mang thai" in norm_query or "ốm đau" in norm_query or "bhxh" in norm_query or "hưu" in norm_query or "135" in norm_query))
        ):
            is_cross_domain = True
            target_domains = ["SOCIAL_INSURANCE", "CORE_LABOR"]

        # 4. Retirement Age + BHXH
        elif has_retirement and ("đóng bhxh" in norm_query or "chấm dứt hợp đồng" in norm_query or "hợp đồng" in norm_query):
            is_cross_domain = True
            target_domains = ["RETIREMENT", "SOCIAL_INSURANCE", "CORE_LABOR"]

        # 5. Occupational Safety Refusal / Hazard + Core Labor Discipline / Rights
        elif (has_safety or any(k in norm_query for k in ["từ chối làm việc", "đe dọa tính mạng", "sạt lở", "nguy cơ tai nạn"])) and (
            has_core_labor or any(k in norm_query for k in ["kỷ luật", "khiển trách", "cắt thưởng", "xét thưởng", "phạt tiền", "cắt lương", "quyền của người lao động", "quyền người lao động"])
        ):
            is_cross_domain = True
            target_domains = ["OCCUPATIONAL_SAFETY", "CORE_LABOR"]

        if is_cross_domain:
            detected_domain = "CROSS_DOMAIN"
            scope_tier = "extended_wave2"
            target_status = "CURRENT"
        elif has_accident:
            detected_domain = "OCCUPATIONAL_ACCIDENT_DISEASE"
            target_domains = ["OCCUPATIONAL_ACCIDENT_DISEASE"]
            scope_tier = "extended_wave2"
            target_status = "CURRENT"
        elif has_safety:
            detected_domain = "OCCUPATIONAL_SAFETY"
            target_domains = ["OCCUPATIONAL_SAFETY"]
            scope_tier = "extended_wave2"
            target_status = "PARTIALLY_EFFECTIVE"
        elif has_social_ins:
            detected_domain = "SOCIAL_INSURANCE"
            target_domains = ["SOCIAL_INSURANCE"]
            scope_tier = "extended_wave2"
            target_status = "CURRENT"
        elif has_retirement:
            detected_domain = "RETIREMENT"
            target_domains = ["RETIREMENT"]
            scope_tier = "extended"
            target_status = "PARTIALLY_EFFECTIVE"
        elif has_unemployment:
            detected_domain = "UNEMPLOYMENT_INSURANCE"
            target_domains = ["UNEMPLOYMENT_INSURANCE"]
            scope_tier = "extended"
            target_status = "CURRENT"
        elif has_foreign:
            detected_domain = "FOREIGN_WORKER"
            target_domains = ["FOREIGN_WORKER"]
            scope_tier = "extended"
            target_status = "CURRENT"
        elif has_collective_labor:
            detected_domain = "COLLECTIVE_LABOR"
            target_domains = ["COLLECTIVE_LABOR"]
            scope_tier = "extended"
            target_status = "CURRENT"
        else:
            detected_domain = "CORE_LABOR"
            target_domains = ["CORE_LABOR"]
            scope_tier = "core"
            target_status = "CURRENT"

        # 1. Detect explicit Article number
        article_match = self.ARTICLE_PATTERN.search(norm_query)
        detected_article: Optional[int] = int(article_match.group(1)) if article_match else None

        # 2. Detect explicit Clause number
        clause_match = self.CLAUSE_PATTERN.search(norm_query)
        detected_clause: Optional[int] = int(clause_match.group(1)) if clause_match else None

        # 3. Detect explicit document number (e.g. 145/2020/NĐ-CP)
        doc_match = self.DOC_NO_PATTERN.search(norm_query)
        detected_doc_no: Optional[str] = doc_match.group(1).upper() if doc_match else None

        # 4. Detect document aliases if exact article is also mentioned
        if not detected_doc_no and detected_article is not None:
            for alias, canonical_no in self.DOC_ALIAS_PATTERNS.items():
                if alias in norm_query:
                    detected_doc_no = canonical_no
                    break

        # 5. Semantic intent analysis
        is_special = any(k in norm_query for k in self.SPECIAL_OCCUPATION_SIGNALS)
        is_probation = any(k in norm_query for k in self.PROBATION_SIGNALS)

        # Exclusions for termination notice: annual leave cashout, salary advance, severance pay, social insurance / medical leave
        is_leave_cashout = any(k in norm_query for k in ["phép", "ngày nghỉ", "chưa nghỉ", "nghỉ hàng năm", "nghỉ hằng năm"])
        is_wage_advance = any(k in norm_query for k in ["tạm ứng", "nghĩa vụ công dân"])
        is_severance = any(k in norm_query for k in ["trợ cấp thôi việc", "trợ cấp mất việc"])
        has_explicit_unilateral_or_notice = any(k in norm_query for k in [
            "đơn phương", "báo trước", "chấm dứt hợp đồng", "chấm dứt hđlđ", "sa thải",
        ])
        is_benefit_leave = (
            any(k in norm_query for k in [
                "thai sản", "sinh con", "ốm đau", "con ốm", "tai nạn", "hưởng chế độ", "dưỡng sức", "chế độ bhxh", "chế độ bảo hiểm"
            ])
            and not has_explicit_unilateral_or_notice
        )

        is_termination = (
            any(k in norm_query.replace("nghỉ việc riêng", "") for k in self.TERMINATION_NOTICE_SIGNALS)
            and ("báo trước" not in norm_query or notice_concerns_termination(query))
            and not is_leave_cashout
            and not is_wage_advance
            and not is_severance
            and not is_benefit_leave
        )

        intent = None
        if asks_termination_entitlements(query):
            intent = "termination_entitlements"
        elif is_termination:
            intent = "termination_notice"
        elif is_probation:
            intent = "probation"

        # 5B. Actor Classification
        employer_initiating_signals = [
            "công ty đơn phương", "doanh nghiệp đơn phương",
            "người sử dụng lao động đơn phương", "nsdlđ đơn phương", "sếp đơn phương",
            "sếp cho nghỉ", "sếp cho tôi nghỉ", "công ty cho tôi nghỉ", "công ty cho nghỉ",
            "công ty cho thôi việc", "doanh nghiệp cho nghỉ", "doanh nghiệp cho thôi việc",
            "người sử dụng lao động cho nghỉ", "công ty đuổi", "sếp đuổi",
            "công ty sa thải", "doanh nghiệp sa thải", "công ty chấm dứt", "doanh nghiệp chấm dứt",
            "công ty muốn", "người sử dụng lao động muốn", "doanh nghiệp muốn",
        ]
        employee_initiating_signals = [
            "tôi muốn nghỉ", "em muốn nghỉ", "mình muốn nghỉ", "muốn nghỉ", "xin nghỉ",
            "tôi xin thôi việc", "em xin thôi việc", "tôi đơn phương", "em đơn phương", "mình đơn phương",
            "người lao động đơn phương", "nlđ đơn phương", "muốn đơn phương nghỉ",
            "nghỉ việc do", "nghỉ việc khi", "nghỉ việc nếu",
        ]
        is_employer_acting = any(k in norm_query for k in employer_initiating_signals + [
            "người sử dụng lao động", "nsdlđ", "công ty bắt tôi",
            "công ty tuyển dụng", "người sử dụng lao động cho", "công ty cho nhân viên",
        ])
        is_employee_acting = any(k in norm_query for k in employee_initiating_signals + [
            "người lao động", "nlđ", "muốn nghỉ việc", "nghỉ ngang",
            "tôi muốn", "tôi ký hợp đồng", "tôi làm", "tôi là", "hợp đồng của tôi",
            "nghỉ việc thì", "muốn xin nghỉ",
        ])

        # Priority: who is initiating the action? Employer unilateral termination
        # ("công ty đơn phương", "sếp cho nghỉ"...) overrides background clauses ("tôi ký hợp đồng").
        if any(k in norm_query for k in employer_initiating_signals):
            actor = "EMPLOYER"
        elif any(k in norm_query for k in employee_initiating_signals) or employee_initiates_exit(norm_query):
            actor = "EMPLOYEE"
        elif is_employer_acting and not is_employee_acting:
            actor = "EMPLOYER"
        elif is_employee_acting and not is_employer_acting:
            actor = "EMPLOYEE"
        elif is_employer_acting and is_employee_acting:
            actor = "BOTH"
        else:
            actor = "UNKNOWN"

        # 5C. Legal Intent Classification
        is_sanction = any(k in norm_query for k in [
            "bị phạt bao nhiêu", "mức phạt", "phạt bao nhiêu tiền", "xử phạt thế nào",
            "xử phạt hành chính", "nghị định 12", "bị phạt thế nào"
        ])
        is_substantive = any(k in norm_query for k in [
            "có đúng không", "có được không", "đúng luật không", "hợp pháp không",
            "quy định thế nào", "quyền của", "sai những gì", "vi phạm quy định nào"
        ])

        if is_sanction and not is_substantive:
            legal_intent = "SANCTION"
        elif is_substantive and not is_sanction:
            legal_intent = "SUBSTANTIVE_RULE"
        elif is_sanction and is_substantive:
            legal_intent = "BOTH"
        else:
            legal_intent = "SUBSTANTIVE_RULE"

        # 5D. Augmented query formulation
        is_domestic_worker = any(k in norm_query for k in ["giúp việc gia đình", "người giúp việc", "lao động giúp việc"])
        is_minimum_wage = (
            has_regional_minimum_wage_phrase(norm_query)
            or any(k in norm_query for k in ["293/2025", "nghị định 293"])
            or ("lương" in norm_query and bool(re.search(r"\bvùng\s*(?:iv|iii|ii|i|1|2|3|4)(?!\w)", norm_query)))
        )
        q_no_child = re.sub(
            r"(?:nuôi\s+con|chăm\s+sóc\s+con|chăm\s+con|con\s+nhỏ|con\s+đẻ|con\s+nuôi|con\s+dưới|con\s+chưa\s+đủ|con\s+bị|bé)\s*(?:\d+\s*(?:tuổi|tháng(?:\s*tuổi)?))?",
            " ",
            norm_query,
        )
        is_minor_worker = (
            any(k in q_no_child for k in ["lao động chưa thành niên", "người chưa thành niên", "chưa thành niên", "lao động trẻ em"])
            or bool(re.search(r"(?:<\s*18|<\s*15|<=?\s*14|<=?\s*17|dưới\s+1[58]|chưa\s+đến\s+1[58]|chưa\s+đủ\s+1[58]|từ\s+(?:đủ\s+)?1[35]\s*(?:tuổi\s*)?đến\s+(?:chưa\s+đủ|dưới)\s+1[58])\s*tuổi", q_no_child))
            or bool(re.search(r"(?:thuê|nhận|sử\s+dụng|tuyển)(?:\s+các)?(?:\s+cháu|\s+em)?\s+học\s+sinh\b", q_no_child))
        )

        augmented_query = query
        if is_domestic_worker:
            augmented_query = (
                f"{query} lao động là người giúp việc gia đình hợp đồng lao động báo trước ít nhất 15 ngày "
                "giữ tiền lương Điều 161 Điều 162 Điều 163 Điều 164 Điều 165 Bộ luật Lao động Điều 89 Nghị định 145/2020/NĐ-CP"
            )
        elif intent == "termination_notice":
            if actor == "EMPLOYER":
                if any(k in norm_query for k in ["điều trị", "ốm đau", "tai nạn", "bệnh"]):
                    augmented_query = (
                        f"{query} người sử dụng lao động đơn phương chấm dứt hợp đồng lao động người lao động bị ốm đau tai nạn đã điều trị "
                        "thời hạn báo trước ít nhất 03 ngày làm việc Điểm b Khoản 1 Điểm c Khoản 2 Điều 36 Bộ luật Lao động"
                    )
                else:
                    augmented_query = f"{query} người sử dụng lao động đơn phương chấm dứt hợp đồng lao động thời hạn báo trước Điều 36 Bộ luật Lao động"
            elif actor == "EMPLOYEE" and not is_special:
                if any(k in norm_query for k in ["không trả đủ lương", "không trả lương", "chậm lương", "nợ lương", "ngược đãi", "đánh đập", "quấy rối"]):
                    augmented_query = f"{query} người lao động đơn phương chấm dứt hợp đồng lao động không cần báo trước Điều 35 Bộ luật Lao động"
                else:
                    augmented_query = f"{query} người lao động đơn phương chấm dứt hợp đồng lao động thời hạn báo trước Điều 35 Bộ luật Lao động"
        elif legal_intent == "SUBSTANTIVE_RULE" and any(k in norm_query for k in ["đặt cọc", "thế chấp", "giữ bằng", "giấy tờ tùy thân", "căn cước"]):
            augmented_query = f"{query} hành vi người sử dụng lao động không được làm Điều 17 Bộ luật Lao động"

        if is_minimum_wage and "293/2025" not in augmented_query:
            augmented_query = f"{augmented_query} Điều 91 Bộ luật Lao động Điều 3 Nghị định 293/2025/NĐ-CP mức lương tối thiểu tháng giờ"
        if is_minor_worker and "Điều 145" not in augmented_query:
            augmented_query = f"{augmented_query} lao động chưa thành niên người chưa đủ 15 tuổi Điều 143 Điều 144 Điều 145 Điều 146 Điều 147 Bộ luật Lao động"
        if is_elderly_reemployment and "Điều 149" not in augmented_query:
            augmented_query = f"{augmented_query} người lao động cao tuổi giao kết nhiều lần hợp đồng lao động xác định thời hạn Điều 148 Điều 149 Bộ luật Lao động"

        # 6. Check clarification for ambiguous queries
        needs_clarification = False
        clarification_reason = None

        # A. Ambiguous probation query missing job tier
        if is_probation and "áp dụng thử việc" not in norm_query and not is_contract_under_one_month(query):
            has_duration_query = any(k in norm_query for k in self.AMBIGUOUS_DURATION_PATTERNS)
            has_job_tier = probation_job_tier(query) is not None
            if has_duration_query and not has_job_tier:
                needs_clarification = True
                clarification_reason = (
                    "Bạn đang thử việc ở vị trí/công việc nào? Nếu biết, hãy cho tôi biết vị trí đó "
                    "yêu cầu trình độ chuyên môn ở mức nào (ví dụ: người quản lý doanh nghiệp, trình độ "
                    "cao đẳng trở lên, trung cấp/kỹ thuật, hay công việc khác)?"
                )

        # B. Ambiguous termination notice missing contract type
        if not needs_clarification and is_termination:
            is_asking_notice = any(k in norm_query for k in [
                "báo trước bao lâu", "báo trước bao nhiêu", "thời hạn báo trước",
                "báo trước mấy ngày", "báo trước thế nào", "báo trước quy định thế nào",
            ])
            has_contract_spec = self.has_contract_specification(norm_query)
            if is_asking_notice and not has_contract_spec and "không cần báo trước" not in norm_query:
                needs_clarification = True
                clarification_reason = (
                    "Thời hạn báo trước khi chấm dứt hợp đồng lao động phụ thuộc vào loại hợp đồng lao động "
                    "và ngành nghề. Hợp đồng của bạn thuộc loại nào (không xác định thời hạn, xác định thời hạn "
                    "từ 12-36 tháng, dưới 12 tháng, hay ngành nghề đặc thù như tổ lái tàu bay)?"
                )

        # C. Other ambiguous labor queries missing factual premises
        if not needs_clarification:
            for patterns, reason in self.AMBIGUOUS_LABOR_PATTERNS:
                if any(p in norm_query for p in patterns):
                    # If this is social insurance and query specifically concerns probation, do not trigger general delay clarification
                    if any(p in patterns for p in ["không đóng bảo hiểm xã hội", "chậm đóng bảo hiểm xã hội", "nợ bảo hiểm xã hội"]) and "thử việc" in norm_query:
                        continue
                    needs_clarification = True
                    clarification_reason = reason
                    break

        # Decision logic:
        # If query explicitly targets an Article or a legal document number, route to exact_reference (BM25)
        if detected_article is not None or detected_doc_no is not None:
            reasons = []
            metadata_filter: Dict[str, Any] = {}

            if detected_article is not None:
                reasons.append(f"Điều {detected_article}")
                metadata_filter["article_number"] = detected_article

            if detected_clause is not None:
                reasons.append(f"Khoản {detected_clause}")
                metadata_filter["clause_number"] = detected_clause

            if detected_doc_no is not None:
                reasons.append(f"Văn bản {detected_doc_no}")
                metadata_filter["document_no"] = detected_doc_no

            reason_str = f"Explicit legal reference detected ({', '.join(reasons)}) -> BM25 priority"
            return RouteDecision(
                strategy="exact_reference",
                reason=reason_str,
                detected_article=detected_article,
                detected_clause=detected_clause,
                detected_doc_no=detected_doc_no,
                metadata_filter=metadata_filter,
                intent=intent,
                is_special_occupation=is_special,
                needs_clarification=needs_clarification,
                clarification_reason=clarification_reason,
                actor=actor,
                legal_intent=legal_intent,
                augmented_query=augmented_query,
                domain=detected_domain,
                target_domains=target_domains,
                scope_tier=scope_tier,
                target_status=target_status,
            )

        # Otherwise: standard natural language query -> Hybrid RRF
        return RouteDecision(
            strategy="hybrid",
            reason="Natural language question -> Hybrid RRF (BM25 + BGE-M3) priority",
            intent=intent,
            is_special_occupation=is_special,
            needs_clarification=needs_clarification,
            clarification_reason=clarification_reason,
            actor=actor,
            legal_intent=legal_intent,
            augmented_query=augmented_query,
            domain=detected_domain,
            target_domains=target_domains,
            scope_tier=scope_tier,
            target_status=target_status,
        )
