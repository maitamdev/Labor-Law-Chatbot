# -*- coding: utf-8 -*-
"""
VietLabor AI - Issue Decomposer
Detects multi-issue compound legal queries and splits them into distinct sub-issues
to enable independent per-issue retrieval and prevent context omission.
"""
import re
import unicodedata
from dataclasses import dataclass, field
from itertools import pairwise
from typing import List, Optional, Tuple

from rag.benefit_evidence import asks_remaining_benefit_cases, continues_payment_question, insurance_schemes
from rag.birth_leave_intent import maternity_return_timing
from rag.conversational import fold_vietnamese
from rag.legal_issue_parser import (
    _CHILD_CARE_CONTEXT_RE,
    LegalIssueParser,
    _detect_minor_worker_flags,
    detect_legal_events,
    determine_required_evidence_roles,
)
from rag.query_expander import QueryExpander
from rag.query_processor import (
    QUESTION_END,
    asks_if_conditions_change,
    contrasting_job_assignments,
    employee_initiates_exit,
    employer_secondment,
    numbered_questions,
)
from rag.query_router import QueryRouter
from rag.statutory_constraints import P_RESTORE_CONTRACTED_JOB


def _asks_one_month_insurance(query: str) -> bool:
    q = fold_vietnamese(query)
    return bool(re.search(r"\b0?1 thang\b", q)
                and re.search(r"\b(?:dong|tham gia) (?:bao hiem|bhxh)\b", q)
                and insurance_schemes(q) != {"tu nguyen"})


@dataclass
class DecomposedIssue:
    issue_id: str          # E.g. "issue_1", "issue_2"
    raw_issue_text: str    # Segment from user query
    retrieval_query: str   # Expanded query for hybrid search
    domain: str = "CORE_LABOR"  # "CORE_LABOR" | "RETIREMENT" | "UNEMPLOYMENT_INSURANCE" | "FOREIGN_WORKER" | "OCCUPATIONAL_SAFETY" | "OCCUPATIONAL_ACCIDENT_DISEASE" | "SOCIAL_INSURANCE"
    legal_event: str = "UNKNOWN"
    legal_events: List[str] = field(default_factory=list)
    required_evidence_roles: List[str] = field(default_factory=list)
    reference_context: str = ""

    @property
    def semantic_query(self) -> str:
        return (self.raw_issue_text + " " + self.reference_context).strip()


class IssueDecomposer:
    """Decomposes compound questions into distinct legal sub-queries."""

    # Conjunction splitters commonly used in Vietnamese legal questions.
    # Never consume negation ("không", "chưa") or split narrative "vừa ... vừa ...".
    COMPOUND_SPLITTERS = [
        re.compile(r"\s+và\s+(?:còn|đồng thời|lại)\s+", re.IGNORECASE),
        re.compile(r"\s+và\s+(?=có\s+được\s+|được\s+(?:nghỉ việc|đền bù tiền lãi)\b)", re.IGNORECASE),
        re.compile(r"\s*,\s*đồng thời\s+", re.IGNORECASE),
    ]

    _REPORTED_SPEECH_RE = re.compile(
        r"\b(?:cho\s+rằng|nói\s+rằng|bảo\s+rằng|tuyên\s+bố\s+rằng|lấy\s+lý\s+do|"
        r"viện\s+lý\s+do|với\s+lý\s+do|đưa\s+ra\s+lý\s+do|nhận\s+định\s+rằng|"
        r"khẳng\s+định\s+rằng|trả\s+lời\s+rằng|giải\s+thích\s+rằng)\b",
        re.IGNORECASE,
    )

    _QUESTION_MARKER_RE = re.compile(
        r"\?|\b(?:là\s+gì|khái\s+niệm|thế\s+nào\s+là|như\s+thế\s+nào|thế\s+nào|ra\s+sao|"
        r"bao\s+nhiêu|bao\s+lâu|mấy\s+(?:ngày|tháng|năm|giờ|loại|lần)|"
        r"có\s+(?:được|phải|bị|đúng|sai|vi\s+phạm|hợp\s+pháp)|"
        r"đúng\s+không|được\s+không|hợp\s+pháp\s+không|quy\s+định\s+gì|thủ\s+tục\s+gì|"
        r"đề\s+nghị\s+cho\s+biết|cho\s+hỏi|xin\s+hỏi)\b",
        re.IGNORECASE,
    )

    _ANAPHORIC_ECHO_RE = re.compile(
        r"^(?:vì\s+sao|tại\s+sao(?:\s+vậy)?|đúng\s+không|có\s+đúng\s+không|"
        r"(?:làm|nói|như)\s+vậy\s+có\s+(?:đúng|sai|hợp\s+pháp|vi\s+phạm)\s*(?:quy\s+định\s*(?:pháp\s+luật\s*)?)?không)\??$",
        re.IGNORECASE,
    )

    _LIFESTYLE_VUA_RE = re.compile(
        r"\b(?:đi\s+học|học\s+(?:đại\s+học|cao\s+đẳng|cấp|phổ\s+thông|thêm)|"
        r"xin\s+đi\s+làm|làm\s+thêm\s+giúp|giúp\s+gia\s+đình|chăm\s+con|nuôi\s+con|"
        r"nội\s+trợ|chữa\s+bệnh|làm\s+việc\s+nhà)\b",
        re.IGNORECASE,
    )

    LEGAL_TOPIC_KEYWORDS = [
        "trách nhiệm", "quyền", "nghĩa vụ", "bảo hiểm", "bhxh", "bhyt", "bhtn",
        "tai nạn", "tnlđ", "chế độ", "hưởng", "bồi thường", "trợ cấp", "chi phí",
        "lương", "thưởng", "kỷ luật", "khiển trách", "sa thải", "đuổi việc",
        "nghỉ việc", "nghỉ từ", "nghỉ ngay", "báo trước", "thôi việc", "chấm dứt", "hợp đồng", "hđlđ", "thử việc",
        "học nghề", "tập nghề", "làm thêm", "tăng ca", "nghỉ phép", "ngày phép", "phép năm", "nghỉ hằng năm", "thai sản",
        "ốm đau", "hưu", "nghỉ hưu", "xử phạt", "phạt", "trái luật", "đúng luật",
        "hợp pháp", "khiếu nại", "tố cáo", "từ chối", "an toàn", "vệ sinh", "quy định",
        "pháp luật", "luật", "kiện", "tòa án", "tranh chấp", "giấy tờ", "giữ bản chính"
    ]

    def __init__(self, query_expander: Optional[QueryExpander] = None):
        self.expander = query_expander or QueryExpander()

    @classmethod
    def standalone_questions(cls, query: str) -> list[str]:
        """Find complete requests that can be answered in isolation without losing a premise."""
        parts = numbered_questions(query)
        if not parts:
            parts = [s.strip() for s in re.split(r"[?;]+", query) if s.strip()]
        if len(parts) < 2:
            # A coordinator between two completed questions is a boundary.
            # Leave noun lists and the two operands of a calculation together.
            parts = [s.strip(" ?,") for s in re.split(r"\s+v[àa]\s+|\s*&\s*", query, flags=re.I)]
            if len(parts) < 2 or not all(QUESTION_END.search(fold_vietnamese(s)) for s in parts):
                return []
        # A punctuation boundary in reported speech, a request to contrast two
        # situations or a follow-up to the preceding rule is not an independent turn.
        if re.search(r'["“”«»]|\b(?:so sánh|so với|khác nhau|trong hai trường hợp trên)\b', query, re.I):
            return []
        personas = cls._extract_persona_facts(query)
        for index, part in enumerate(parts):
            contextual_part, _ = cls._propagate_persona_to_issue(part, part, personas)
            if contextual_part != part:
                return []
            text = fold_vietnamese(part)
            if not cls._QUESTION_MARKER_RE.search(part.rstrip(" ?")) and not re.search(
                r"\b(?:ai|hay|khi nao|o dau)\b|\b(?:nao|(?:du|dung|sai) chua|khong)$", text
            ):
                return []
            if re.search(r"^(?:vay|the thi|nhu vay|trong truong hop (?:nay|do)|khi do|neu (?:the|vay))\b", text):
                return []
            # The effective date, contribution contract or wage here belongs to the preceding question.
            if index and (re.match(r"neu (?:co|khong)(?: thi\b|$)", text)
                          or re.search(r"\bdang (?:duoc )?dung lam can cu\b", text)
                          or re.fullmatch(r"(?:muc )?(?:tien )?luong (?:duoc )?(?:giai quyet|xu ly|tinh)"
                                          r" (?:nhu the nao|ra sao)", text)):
                return []
            if index and re.match(r"(?:co (?:bi|duoc|phai|can|huong)|duoc (?:huong|tinh))\b", text):
                return []  # The coordinated predicate has no independent subject.
            condition = re.fullmatch(r"(.+?) (?:trong (?:nhung )?truong hop nao|khi nao|voi dieu kien gi)", text)
            if index and condition and any(" " + condition[1] + " " in " " + fold_vietnamese(prior) + " "
                                           for prior in parts[:index]):
                return []  # Permission and conditions for exercising the very same right.
            if index and (asks_if_conditions_change(part) or any(
                asks_remaining_benefit_cases(previous, part) or continues_payment_question(previous, part)
                for previous in parts[:index]
            ) or re.search(r"\b(?:quy dinh|nghia vu|viec|hanh vi|ngay le|truong hop|khoan (?:tien|dong)|muc huong|nguoi) (?:nay|do|tren)\b", text)):
                return []
            # Preserve shared facts such as an earlier wage arrear, pregnancy or
            # minority which can change the law for an otherwise complete question.
            events = detect_legal_events(part)
            roles = determine_required_evidence_roles(events, part.lower())
            cls._add_contextual_roles(events, roles, part)
            original = (set(events), set(roles))
            cls._add_contextual_roles(events, roles, query)
            if (set(events), set(roles)) != original:
                return []
        return parts

    @staticmethod
    def _add_contextual_roles(events: List[str], roles: List[str], narrative: str) -> None:
        """Carry only a tightly-scoped cross-issue fact into termination evidence.

        A resignation question can depend on an earlier late-wage fact even when
        that fact is not repeated in the numbered sub-question.
        """
        text = (narrative or "").lower()
        late_wage = any(term in text for term in [
            "chậm trả lương", "chậm lương", "nợ lương", "không trả lương",
            "không trả đủ lương", "trả lương không đúng hạn",
        ])
        if "TERMINATION" in events and late_wage:
            if "EMPLOYEE_NO_NOTICE_EXCEPTION" not in roles:
                roles.append("EMPLOYEE_NO_NOTICE_EXCEPTION")
            if "EMPLOYEE_NOTICE_REQUIREMENT" in roles:
                roles.remove("EMPLOYEE_NOTICE_REQUIREMENT")
        if (
            "DE_FACTO_LABOR_CONTRACT" in events
            and any(term in text for term in ["khởi kiện", "kiện", "tòa án", "tranh chấp"])
            and "INDIVIDUAL_LABOUR_DISPUTE_PROCEDURE" not in roles
        ):
            roles.append("INDIVIDUAL_LABOUR_DISPUTE_PROCEDURE")

        misassigned_work = contrasting_job_assignments(text) or re.search(P_RESTORE_CONTRACTED_JOB, text) or any(term in text for term in [
            "không được bố trí đúng", "không bố trí đúng", "bố trí công việc không đúng",
            "không đúng công việc", "làm công việc khác", "chuyển làm việc khác",
            "chuyển sang làm việc khác", "chuyển công việc khác", "làm bốc vác",
            "công nhân bốc vác", "không đúng thỏa thuận", "không đúng hợp đồng",
            "không theo đúng hợp đồng", "chuyển người lao động làm công việc khác",
            "bố trí công việc theo đúng hợp đồng", "không bố trí theo đúng hợp đồng",
            "kiến nghị bố trí công việc", "kiến nghị với giám đốc",
        ])
        if misassigned_work and "TERMINATION" in events:
            if "MISASSIGNED_WORK_TERMINATION" not in events:
                events.append("MISASSIGNED_WORK_TERMINATION")
            if "EMPLOYEE_NO_NOTICE_FOR_MISASSIGNED_WORK" not in roles:
                roles.append("EMPLOYEE_NO_NOTICE_FOR_MISASSIGNED_WORK")
            if "WORK_REASSIGNMENT_LIMITS" not in roles:
                roles.append("WORK_REASSIGNMENT_LIMITS")
            if any(term in text for term in ["bồi thường", "nghỉ việc", "chấm dứt", "tự ý"]):
                if "EMPLOYEE_UNLAWFUL_TERMINATION_LIABILITY" not in roles:
                    roles.append("EMPLOYEE_UNLAWFUL_TERMINATION_LIABILITY")

        nursing_or_pregnant = any(term in text for term in [
            "mang thai", "thai sản", "nuôi con dưới 12 tháng", "nuôi con dưới 1 tuổi",
            "con dưới 1 tuổi", "con dưới 12 tháng", "con chưa đủ 1 tuổi", "con nhỏ dưới 1 tuổi",
            "bạn nữ con dưới 1 tuổi"
        ])
        if nursing_or_pregnant and not employee_initiates_exit(text) and any(term in text for term in ["sa thải", "đuổi việc", "chấm dứt", "cho nghỉ", "thôi việc", "báo trước", "không có việc"]):
            if "MATERNITY" not in events:
                events.append("MATERNITY")
            if "PREGNANCY_DISMISSAL_PROHIBITION" not in roles:
                roles.append("PREGNANCY_DISMISSAL_PROHIBITION")
            if "EMPLOYER_UNILATERAL_TERMINATION_RIGHT" in roles:
                roles.remove("EMPLOYER_UNILATERAL_TERMINATION_RIGHT")
            if "EMPLOYEE_NOTICE_REQUIREMENT" in roles:
                roles.remove("EMPLOYEE_NOTICE_REQUIREMENT")
            if "UNLAWFUL_TERMINATION_COMPENSATION" in roles:
                roles.remove("UNLAWFUL_TERMINATION_COMPENSATION")

        is_u15, _, is_minor = _detect_minor_worker_flags(text)
        if is_u15:
            if "UNDER_15_WORKER" not in events:
                events.append("UNDER_15_WORKER")
            if "MINOR_WORKER" not in events:
                events.append("MINOR_WORKER")
        elif is_minor:
            if "MINOR_WORKER" not in events:
                events.append("MINOR_WORKER")
        if is_u15 or is_minor:
            for adult_ot_role in ("OVERTIME_CONSENT", "OVERTIME_LIMIT"):
                if adult_ot_role in roles:
                    roles.remove(adult_ot_role)

        if any(term in text for term in ["giúp việc gia đình", "người giúp việc", "lao động giúp việc"]):
            if "DOMESTIC_WORKER" not in events:
                events.append("DOMESTIC_WORKER")
            if "EMPLOYEE_NOTICE_REQUIREMENT" in roles:
                roles.remove("EMPLOYEE_NOTICE_REQUIREMENT")

        full_events = detect_legal_events(text)
        if "ELDERLY_WORKER" in full_events and "ELDERLY_WORKER" not in events:
            events.append("ELDERLY_WORKER")

    @classmethod
    def _can_split_conjunction(cls, left: str, right: str) -> bool:
        """Blocks conjunction splitting inside reported speech or mid-story declarative clauses."""
        left_last_sent = re.split(r"(?<!\d)[.?!;\n]+\s*", left)[-1].strip()
        right_first_sent = re.split(r"(?<!\d)[.?!;\n]+\s*", right)[0].strip()
        # In "A và B thì có được C không?", both facts govern the same
        # decision. A mention of BHXH, a contract or wages in A is not a request.
        if (not cls._QUESTION_MARKER_RE.search(left_last_sent)
                and re.search(r"\S.+?\bthì\s+(?:(?:tôi|em|họ|người lao động|công ty)\s+)?"
                              r"(?:có\b|được\b|phải\b|khi nào\b|bao nhiêu\b)", right_first_sent, re.I)):
            return False
        # A numeric breakdown supplies operands for one legal determination.
        # Splitting here makes each vector see only half the worker's history.
        unit = r"(?:năm|tháng|tuần|ngày|giờ|tiếng|lần|triệu|nghìn|đồng|%)"
        if (not cls._QUESTION_MARKER_RE.search(left_last_sent)
                and re.search(rf"\d+(?:[,.]\d+)?\s*{unit}(?:\b|%)", left_last_sent, re.I)
                and re.match(rf"(?:còn(?: lại)?\s+)?\d+(?:[,.]\d+)?\s*{unit}(?:\b|%)", right_first_sent, re.I)):
            return False
        if cls._REPORTED_SPEECH_RE.search(left_last_sent) and not cls._QUESTION_MARKER_RE.search(left_last_sent):
            return False
        has_later_sentence = bool(re.search(r"(?<!\d)\.\s+\S", right))
        if has_later_sentence and not cls._QUESTION_MARKER_RE.search(f"{left_last_sent} {right_first_sent}"):
            return False
        return True

    def _are_distinct_questions(self, q_a: str, q_b: str) -> bool:
        """Determines whether two `?`-delimited questions ask distinct legal topics or regimes."""
        la = q_a.lower().strip()
        lb = q_b.lower().strip()
        if not any(kw in la for kw in self.LEGAL_TOPIC_KEYWORDS):
            return False
        if not any(kw in lb for kw in self.LEGAL_TOPIC_KEYWORDS):
            return False

        ev_a = set(detect_legal_events(q_a)) - {"UNKNOWN"}
        ev_b = set(detect_legal_events(q_b)) - {"UNKNOWN"}
        if ev_a and ev_b and ev_a != ev_b:
            return True

        if self._detect_domain(q_a) != self._detect_domain(q_b):
            return True

        if (not ev_a or not ev_b) and all(
            self._QUESTION_MARKER_RE.search(q.rstrip(" ?")) for q in (q_a, q_b)
        ):
            # Entitlements such as annual leave have a parsed topic even when no
            # legal event fires. Two explicit requests can share the same domain.
            parser = LegalIssueParser()
            topics = (parser.parse(q_a).topic, parser.parse(q_b).topic)
            if (topics[0] != topics[1] and (ev_a or topics[0] != "general")
                    and (ev_b or topics[1] != "general")):
                return True

        def_re = re.compile(
            r"\b(?:là\s+gì|khái\s+niệm|thế\s+nào\s+là|được\s+hiểu\s+(?:như\s+)?thế\s+nào)\b",
            re.IGNORECASE,
        )
        rule_re = re.compile(
            r"\b(?:mức|bao\s+nhiêu|bao\s+lâu|như\s+thế\s+nào|quy\s+định|điều\s+kiện|"
            r"thủ\s+tục|thời\s+hạn|hồ\s+sơ|khi\s+nào|có\s+(?:được|phải|bắt\s+buộc))\b",
            re.IGNORECASE,
        )
        if (def_re.search(la) and rule_re.search(lb) and not def_re.search(lb)) or (
            def_re.search(lb) and rule_re.search(la) and not def_re.search(la)
        ):
            return True

        dur_re = re.compile(r"\b(?:bao\s+lâu|thời\s+gian\s+tối\s+đa|mấy\s+(?:ngày|tháng)|bao\s+nhiêu\s+ngày)\b", re.IGNORECASE)
        pay_re = re.compile(r"\b(?:lương|bao\s+nhiêu\s+phần\s+trăm|trợ\s+cấp|bồi\s+thường)\b", re.IGNORECASE)
        if (dur_re.search(la) and pay_re.search(lb) and not pay_re.search(la)) or (
            dur_re.search(lb) and pay_re.search(la) and not pay_re.search(lb)
        ):
            return True

        return False

    @classmethod
    def _extract_persona_facts(cls, full_text: str) -> List[Tuple[str, Tuple[str, ...], bool]]:
        """Extracts critical persona/status facts from full query: (label, check_tokens, always_propagate)."""
        norm = unicodedata.normalize("NFC", full_text)
        lower = norm.lower()
        cleaned_child = _CHILD_CARE_CONTEXT_RE.sub(" ", lower)
        personas: List[Tuple[str, Tuple[str, ...], bool]] = []

        # 1. Minor / Under-15 worker age (preserve exact comparator!)
        m_u15 = re.search(
            r"(?:<\s*15|<=?\s*14|dưới\s+15|chưa\s+đến\s+15|chưa\s+đủ\s+15|nhỏ\s+hơn\s+15|ít\s+hơn\s+15)\s*tuổi\b"
            r"|(?:từ\s+đủ\s+)?13\s*(?:tuổi\s*)?đến\s+(?:chưa\s+đủ|dưới)\s+15\s*tuổi\b",
            cleaned_child,
        )
        if m_u15:
            personas.append((f"người lao động {m_u15.group(0).strip()}", ("15 tuổi", "14 tuổi", "13 tuổi", "chưa thành niên"), True))
        else:
            is_u15, is_15_18, is_minor = _detect_minor_worker_flags(lower)
            if is_u15:
                m_age = re.search(r"\b(?:1[0-4]|[6-9])\s*tuổi\b", cleaned_child)
                age_lbl = f"người lao động {m_age.group(0)} (chưa đủ 15 tuổi)" if m_age else "người lao động chưa đủ 15 tuổi"
                personas.append((age_lbl, ("15 tuổi", "14 tuổi", "13 tuổi", "12 tuổi", "chưa thành niên"), True))
            elif is_15_18:
                m_15_18 = re.search(
                    r"từ\s+(?:đủ\s+)?15\s*(?:tuổi\s*)?đến\s+(?:chưa\s+đủ|dưới)\s+18\s*tuổi\b"
                    r"|(?:<\s*18|dưới\s+18|chưa\s+đủ\s+18|chưa\s+đến\s+18)\s*tuổi\b"
                    r"|\b(?:15|16|17)\s*tuổi\b",
                    cleaned_child,
                )
                lbl = f"lao động chưa thành niên ({m_15_18.group(0).strip()})" if m_15_18 else "lao động chưa thành niên (15 đến chưa đủ 18 tuổi)"
                personas.append((lbl, ("18 tuổi", "15 tuổi", "16 tuổi", "17 tuổi", "chưa thành niên"), True))
            elif is_minor:
                personas.append(("lao động chưa thành niên", ("chưa thành niên", "học sinh"), True))

        # 2. Pregnancy / Nursing < 12 months
        m_mat = re.search(
            r"nuôi\s+con\s+(?:nhỏ\s+)?(?:dưới|chưa\s+đủ)\s+(?:12\s*tháng(?:\s*tuổi)?|1\s*tuổi|01\s*tuổi)"
            r"|mang\s+thai(?:\s+tháng\s+thứ\s+\d+)?|đang\s+nghỉ\s+thai\s+sản",
            lower,
        )
        if m_mat:
            personas.append((f"lao động nữ {m_mat.group(0).strip()}", ("mang thai", "thai sản", "nuôi con", "dưới 12 tháng", "dưới 1 tuổi"), True))

        # 3. Domestic worker
        if any(k in lower for k in ["giúp việc gia đình", "người giúp việc", "lao động giúp việc"]):
            personas.append(("lao động là người giúp việc gia đình", ("giúp việc",), True))

        # 4. Elderly worker
        from rag.retirement_context import affirmative_retirement_text
        pension_facts = affirmative_retirement_text(norm)
        pension = re.search(r"\b(?:đang (?:được )?(?:hưởng|nhận|lĩnh)|người hưởng) lương hưu\b", pension_facts)
        if pension:
            personas.append((pension.group(), ("đang hưởng lương hưu", "đang nhận lương hưu", "đang lĩnh lương hưu", "người hưởng lương hưu"), True))
        if "ELDERLY_WORKER" in detect_legal_events(norm) and (not pension or "cao tuổi" in pension_facts):
            personas.append(("người lao động cao tuổi", ("cao tuổi", "nghỉ hưu"), True))

        # 5. Explicit contract duration / type
        if any(k in lower for k in ["không xác định thời hạn", "vô thời hạn"]):
            personas.append(("hợp đồng không xác định thời hạn", ("không xác định thời hạn", "vô thời hạn"), False))
        else:
            q_for_dur = re.sub(
                r"(?:sau|cách\s+đây|đã\s+qua|từ)\s*\d+\s*(?:năm|tháng|ngày)(?:\s*trước)?|\d+\s*(?:năm|tháng|ngày)\s*trước",
                " ",
                lower,
            )
            m_dur = QueryRouter.CONTRACT_DURATION_PATTERN.search(q_for_dur)
            if m_dur:
                dur_phrase = m_dur.group(0).strip()
                if "hợp đồng" not in dur_phrase and "hđ" not in dur_phrase:
                    dur_phrase = f"hợp đồng {dur_phrase}"
                personas.append((dur_phrase, ("tháng", "năm", "không xác định thời hạn"), False))

        return personas

    @classmethod
    def _propagate_persona_to_issue(
        cls,
        raw_text: str,
        retrieval_q: str,
        personas: List[Tuple[str, Tuple[str, ...], bool]],
    ) -> Tuple[str, str]:
        """Propagates missing persona/status facts from scenario to decomposed sub-issues."""
        if not personas:
            return raw_text, retrieval_q
        raw_lower = raw_text.lower()
        ret_lower = retrieval_q.lower()
        contract_relevant = any(k in raw_lower for k in [
            "hợp đồng", "hđlđ", "nghỉ", "thôi việc", "chấm dứt", "đơn phương",
            "sa thải", "báo trước", "bồi thường", "bảo hiểm", "bhxh", "bhtn",
        ])
        missing_for_raw: List[str] = []
        missing_for_ret: List[str] = []
        for label, check_tokens, always_prop in personas:
            if not any(tok in raw_lower for tok in check_tokens):
                if always_prop or contract_relevant:
                    missing_for_raw.append(label)
            if not any(tok in ret_lower for tok in check_tokens):
                missing_for_ret.append(label)
        if missing_for_raw:
            raw_text = f"{raw_text} (bối cảnh: {', '.join(missing_for_raw)})"
        if missing_for_ret:
            retrieval_q = f"{retrieval_q} {' '.join(missing_for_ret)}"
        return raw_text, retrieval_q

    @staticmethod
    def _augment_special_regimes(
        base_text: str,
        expanded: str,
        detected_dom: str,
        events: List[str],
    ) -> Tuple[str, str]:
        """Applies canonical retrieval expansion for minimum wage, minor, domestic, and elderly worker regimes."""
        lower = base_text.lower()
        if "MINIMUM_WAGE" in events or "lương tối thiểu" in lower:
            if "293/2025" not in expanded:
                expanded = (
                    f"{expanded} Điều 91 Bộ luật Lao động Điều 3 Điều 4 Nghị định 293/2025/NĐ-CP "
                    "mức lương tối thiểu tháng mức lương tối thiểu giờ vùng I vùng II vùng III vùng IV"
                )
        elif any(k in lower for k in ["tiền lương là gì", "khái niệm tiền lương", "thế nào là tiền lương"]):
            if "Điều 90" not in expanded:
                expanded = (
                    f"{expanded} khái niệm tiền lương mức lương theo công việc hoặc chức danh "
                    "phụ cấp lương và các khoản bổ sung khác Điều 90 Bộ luật Lao động"
                )

        if "UNDER_15_WORKER" in events:
            if "Điều 145" not in expanded:
                expanded = (
                    f"{expanded} lao động chưa thành niên sử dụng người chưa đủ 15 tuổi làm việc "
                    "thời giờ làm việc của người chưa thành niên không được làm thêm giờ làm việc ban đêm "
                    "Điều 143 Điều 144 Điều 145 Điều 146 Bộ luật Lao động"
                )
        elif "MINOR_WORKER" in events:
            if "Điều 144" not in expanded:
                expanded = (
                    f"{expanded} lao động chưa thành niên nguyên tắc sử dụng lao động chưa thành niên "
                    "sự đồng ý của người đại diện theo pháp luật thời giờ làm việc công việc cấm "
                    "Điều 143 Điều 144 Điều 145 Điều 146 Điều 147 Bộ luật Lao động"
                )

        if "DOMESTIC_WORKER" in events:
            if "Điều 165" not in expanded or "145/2020" not in expanded:
                expanded = (
                    f"{expanded} lao động là người giúp việc gia đình hợp đồng lao động đơn phương chấm dứt "
                    "báo trước ít nhất 15 ngày nghĩa vụ trả lương các hành vi bị nghiêm cấm giữ tiền lương "
                    "Điều 161 Điều 162 Điều 163 Điều 164 Điều 165 Bộ luật Lao động Điều 89 Nghị định 145/2020/NĐ-CP"
                )

        if "ELDERLY_WORKER" in events:
            detected_dom = "CORE_LABOR"
            if "Điều 149" not in expanded:
                expanded = (
                    f"{expanded} người lao động cao tuổi sử dụng người lao động cao tuổi "
                    "thỏa thuận giao kết nhiều lần hợp đồng lao động xác định thời hạn hưởng lương hưu "
                    "Điều 148 Điều 149 Bộ luật Lao động"
                )

        return expanded, detected_dom

    def decompose(self, query: str) -> List[DecomposedIssue]:
        issues = self._split_issues(query)
        if len(issues) == 2:
            first, variant = issues
            if (asks_if_conditions_change(variant.raw_issue_text)
                    or asks_remaining_benefit_cases(first.raw_issue_text, variant.raw_issue_text)
                    or continues_payment_question(first.raw_issue_text, variant.raw_issue_text)):
                # The second sentence varies one premise of the first request.
                # Embedding it alone would drop the actual right and payer.
                first.raw_issue_text = query.strip()
                first.retrieval_query = self.expander.expand(first.raw_issue_text)
                first.reference_context = ""
                return [first]
        for previous, current in pairwise(issues):
            # Resolve a backward reference before embedding. Keep the visible wording and
            # independent questions intact, especially when the user changes the subject.
            implicit = re.search(r"\b(?:căn cứ (?:để )?đóng|mức đóng (?:này|đó)|khoản đóng (?:này|đó)|"
                                 r"thời hạn (?:này|đó)|mức (?:hưởng|phạt) (?:này|đó))\b", current.raw_issue_text, re.I)
            omitted_action = re.match(r"(?:nếu|khi|trường hợp)\s+(?:(?:tôi|em|họ|công ty|người lao động)\s+)?"
                                      r"(?:không|chưa)\s+(?:thực hiện|làm|tuân thủ|chấp hành)"
                                      r"(?:\s+(?:việc|nghĩa vụ|yêu cầu)\s+(?:này|đó))?\s*[,;]?\s+thì\b",
                                      current.raw_issue_text.strip(), re.I)
            if omitted_action or (implicit and previous.domain != "CORE_LABOR" and current.legal_event == "UNKNOWN"):
                if previous.raw_issue_text not in current.reference_context:
                    current.reference_context = " ".join(filter(None, (current.reference_context, previous.raw_issue_text)))
                current.retrieval_query = f"{current.retrieval_query} {previous.raw_issue_text}"
                if current.legal_event == "UNKNOWN":
                    current.domain = previous.domain
        return issues

    def _split_issues(self, query: str) -> List[DecomposedIssue]:
        """Decomposes a query into one or more focused legal issues."""
        if not query or not isinstance(query, str):
            return []

        norm_q = unicodedata.normalize("NFC", query).strip()
        numbered = numbered_questions(norm_q)
        if numbered:
            # Use the same event/role and persona propagation as named issue markers.
            norm_q = "\n".join(f"Câu {i}: {part}" for i, part in enumerate(numbered, 1))
        personas = self._extract_persona_facts(norm_q)
        sub_items: List[Tuple[str, Optional[str]]] = []
        # Legacy topic expansions below may mention articles and statutory thresholds.
        # Only the user's wording may enter semantic search, findings and fact extraction.
        source_parts: list[str] = []
        shared_facts: dict[int, tuple[str, str]] = {}

        def user_phrases(*topics: str) -> list[str]:
            # Some compound inputs do not have a question mark between their issues.
            # Carry the actual clauses (including negation, amounts and names) to search.
            parts = [s.strip(" ,?") for s in re.split(r"[,;?!\n]+|(?<!\d)\.\s+|\s+(?:và|hay|nhưng)\s+", norm_q, flags=re.I)]
            return [", ".join(p for p in parts if re.search(topic, p, re.I)) or norm_q for topic in topics]

        # 0A. Explicit Issue Markers: "Vấn đề 1:", "Vấn đề 2:" or "Câu 1:", "Câu 2:"
        van_de_matches = list(re.finditer(r"(?:^|\n|\s+)(?:vấn đề|câu|yêu cầu)\s*(\d+)\s*:\s*", norm_q, re.IGNORECASE))
        if len(van_de_matches) >= 2:
            raw_qs = []
            for i, m in enumerate(van_de_matches):
                start_idx = m.end()
                end_idx = van_de_matches[i + 1].start() if i + 1 < len(van_de_matches) else len(norm_q)
                issue_text = norm_q[start_idx:end_idx].strip()
                if issue_text:
                    raw_qs.append(issue_text)

            if len(raw_qs) >= 2:
                results = []
                for idx, q_text in enumerate(raw_qs, start=1):
                    q_lower = q_text.lower()
                    enriched = self._enrich_with_scenario(q_text, norm_q[:van_de_matches[0].start()])
                    expanded = self.expander.expand(enriched)
                    q_events = detect_legal_events(q_text)
                    q_roles = determine_required_evidence_roles(q_events, q_lower)
                    self._add_contextual_roles(q_events, q_roles, norm_q)
                    det_domain = self._detect_domain(q_text)

                    # Fine-grained adjustment for specific sub-question intents:
                    # 1. Mandatory insurance for contracts >= 1 month
                    if _asks_one_month_insurance(q_lower):
                        det_domain = "CROSS_DOMAIN"
                        expanded = f"{q_text} trách nhiệm đóng bảo hiểm xã hội bắt buộc từ 01 tháng Điều 168 Khoản 1 Bộ luật Lao động 2019 Điều 2 Khoản 1 Điểm a và Điều 21 Luật Bảo hiểm xã hội 58/VBHN Điều 44 Nghị định 283/2026/NĐ-CP"
                        if "INSURANCE_CONTRIBUTION" not in q_events:
                            q_events.append("INSURANCE_CONTRIBUTION")
                        if "EMPLOYER_INSURANCE_OBLIGATION" not in q_roles:
                            q_roles.append("EMPLOYER_INSURANCE_OBLIGATION")

                    # 2. Uninsured occupational accident
                    elif any(k in q_lower for k in ["tai nạn", "tnlđ"]) and any(k in q_lower for k in ["chưa đóng bảo hiểm", "không đóng bảo hiểm", "chưa tham gia", "trốn đóng", "doanh nghiệp chưa đóng", "chưa đóng"]):
                        det_domain = "OCCUPATIONAL_SAFETY"
                        expanded = f"{q_text} trách nhiệm người sử dụng lao động khi người lao động bị tai nạn lao động mà doanh nghiệp chưa đóng bảo hiểm chi phí y tế tiền lương bồi thường trợ cấp Điều 38 Điều 39 Khoản 4 Luật An toàn vệ sinh lao động Điều 44 Nghị định 283/2026/NĐ-CP"
                        if "OCCUPATIONAL_ACCIDENT" not in q_events:
                            q_events.append("OCCUPATIONAL_ACCIDENT")
                        if "UNPAID_INSURANCE" not in q_events:
                            q_events.append("UNPAID_INSURANCE")
                        for r in ["EMPLOYER_MEDICAL_RESPONSIBILITY", "EMPLOYER_WAGE_RESPONSIBILITY", "EMPLOYER_ACCIDENT_COMPENSATION", "UNINSURED_ACCIDENT_SUBSTITUTION"]:
                            if r not in q_roles:
                                q_roles.append(r)

                    # 3. Statutory employee rights
                    elif any(k in q_lower for k in ["quyền của người lao động", "quyền người lao động", "có những quyền gì"]):
                        det_domain = "CORE_LABOR"
                        expanded = "quyền của người lao động theo quy định pháp luật lao động Điều 5 Bộ luật Lao động 2019 các quyền cơ bản"
                        if "STATUTORY_EMPLOYEE_RIGHTS" not in q_events:
                            q_events.append("STATUTORY_EMPLOYEE_RIGHTS")

                    # 4. Safety work refusal
                    elif any(k in q_lower for k in ["từ chối làm việc", "từ chối tiếp tục làm việc"]):
                        det_domain = "CROSS_DOMAIN"
                        expanded = f"{q_text} quyền từ chối làm việc khi có nguy cơ đe dọa trực tiếp đến tính mạng sức khỏe Điểm d Khoản 1 Điều 5 Bộ luật Lao động Điểm đ Khoản 1 Điều 6 Luật An toàn vệ sinh lao động"
                        if "SAFETY_WORK_REFUSAL" not in q_events:
                            q_events.append("SAFETY_WORK_REFUSAL")

                    expanded, det_domain = self._augment_special_regimes(q_text, expanded, det_domain, q_events)
                    q_text_out, expanded = self._propagate_persona_to_issue(q_text, expanded, personas)

                    results.append(
                        DecomposedIssue(
                            issue_id=f"issue_{idx}",
                            raw_issue_text=q_text_out,
                            reference_context=enriched.removesuffix(q_text).rstrip(". "),
                            retrieval_query=expanded,
                            domain=det_domain,
                            legal_event=q_events[0] if q_events else "UNKNOWN",
                            legal_events=q_events,
                            required_evidence_roles=q_roles,
                        )
                    )
                return results

        # 0. Check for Scenario + Questions marker: "câu hỏi:" or "hỏi:"
        m_marker = re.search(r"(?:câu hỏi|hỏi)\s*:\s*", norm_q, re.IGNORECASE)
        if m_marker:
            scenario = norm_q[:m_marker.start()].strip()
            q_part = norm_q[m_marker.end():].strip()
            
            raw_qs = []
            parts = re.split(r"(?:\?+|\n+|\b\d+[\.\)]\s*)", q_part)
            for p in parts:
                p_clean = p.strip().rstrip("?.,!")
                if len(p_clean) < 5:
                    continue
                if p_clean.lower() in ["vì sao", "tại sao", "như thế nào", "ra sao", "đúng không", "sao"]:
                    if raw_qs:
                        raw_qs[-1] = f"{raw_qs[-1]} ({p_clean})"
                    continue
                # Split compound 'và' if joining distinct actions
                sub_splits = re.split(r"\s+và\s+(?=(?:kéo dài|không đóng|không trả|giữ bằng|sa thải|xử phạt))", p_clean, flags=re.IGNORECASE)
                for s in sub_splits:
                    s_clean = s.strip()
                    if len(s_clean) >= 5:
                        # Ignore conversational meta-talk or trailing chatter without any legal keywords
                        if not any(kw in s_clean.lower() for kw in self.LEGAL_TOPIC_KEYWORDS):
                            continue
                        raw_qs.append(s_clean)
                        
            if len(raw_qs) >= 2:
                results = []
                for idx, q_text in enumerate(raw_qs, start=1):
                    enriched = self._enrich_with_scenario(q_text, scenario)
                    expanded = self.expander.expand(enriched)
                    # Classify the legal event from the sub-question itself.
                    # Scenario enrichment is for retrieval facts only; using the
                    # whole narrative here contaminates one issue with another.
                    q_events = detect_legal_events(q_text)
                    q_roles = determine_required_evidence_roles(q_events, q_text.lower())
                    self._add_contextual_roles(q_events, q_roles, scenario)
                    det_domain = self._detect_domain(enriched)

                    # Fine-grained adjustment for specific sub-question intents
                    q_lower = q_text.lower()
                    if _asks_one_month_insurance(q_lower):
                        det_domain = "CROSS_DOMAIN"
                        expanded = f"{enriched} trách nhiệm đóng bảo hiểm xã hội bắt buộc từ 01 tháng Điều 168 Khoản 1 Bộ luật Lao động 2019 Điều 2 Khoản 1 Điểm a và Điều 21 Luật Bảo hiểm xã hội 58/VBHN Điều 44 Nghị định 283/2026/NĐ-CP"
                        if "INSURANCE_CONTRIBUTION" not in q_events:
                            q_events.append("INSURANCE_CONTRIBUTION")
                        if "EMPLOYER_INSURANCE_OBLIGATION" not in q_roles:
                            q_roles.append("EMPLOYER_INSURANCE_OBLIGATION")
                    elif any(k in q_lower for k in ["tai nạn", "tnlđ"]) and any(k in q_lower for k in ["chưa đóng bảo hiểm", "không đóng bảo hiểm", "chưa tham gia", "trốn đóng", "doanh nghiệp chưa đóng", "chưa đóng"]):
                        det_domain = "OCCUPATIONAL_SAFETY"
                        expanded = f"{enriched} trách nhiệm người sử dụng lao động khi người lao động bị tai nạn lao động mà doanh nghiệp chưa đóng bảo hiểm chi phí y tế tiền lương bồi thường trợ cấp Điều 38 Điều 39 Khoản 4 Luật An toàn vệ sinh lao động Điều 44 Nghị định 283/2026/NĐ-CP"
                        if "OCCUPATIONAL_ACCIDENT" not in q_events:
                            q_events.append("OCCUPATIONAL_ACCIDENT")
                        if "UNPAID_INSURANCE" not in q_events:
                            q_events.append("UNPAID_INSURANCE")
                        for r in ["EMPLOYER_MEDICAL_RESPONSIBILITY", "EMPLOYER_WAGE_RESPONSIBILITY", "EMPLOYER_ACCIDENT_COMPENSATION", "UNINSURED_ACCIDENT_SUBSTITUTION"]:
                            if r not in q_roles:
                                q_roles.append(r)
                    elif any(k in q_lower for k in ["quyền của người lao động", "quyền người lao động", "có những quyền gì"]):
                        det_domain = "CORE_LABOR"
                        expanded = "quyền của người lao động theo quy định pháp luật lao động Điều 5 Bộ luật Lao động 2019 các quyền cơ bản"
                        if "STATUTORY_EMPLOYEE_RIGHTS" not in q_events:
                            q_events.append("STATUTORY_EMPLOYEE_RIGHTS")
                    elif any(k in q_lower for k in ["kỷ luật", "khiển trách"]) and any(k in q_lower for k in ["thưởng", "cắt thưởng", "xét thưởng", "phạt tiền", "lương"]):
                        det_domain = "CROSS_DOMAIN"
                        expanded = f"{q_text} kỷ luật lao động khiển trách quy chế thưởng cấm phạt tiền cắt lương Điều 104 Điều 124 Điều 127 Bộ luật Lao động"
                        if "DISCIPLINE_AND_BONUS" not in q_events:
                            q_events.append("DISCIPLINE_AND_BONUS")
                    elif any(k in q_lower for k in ["từ chối làm việc", "từ chối tiếp tục làm việc"]):
                        det_domain = "CROSS_DOMAIN"
                        expanded = f"{enriched} quyền từ chối làm việc khi có nguy cơ đe dọa trực tiếp đến tính mạng sức khỏe Điểm d Khoản 1 Điều 5 Bộ luật Lao động Điểm đ Khoản 1 Điều 6 Luật An toàn vệ sinh lao động"
                        if "SAFETY_WORK_REFUSAL" not in q_events:
                            q_events.append("SAFETY_WORK_REFUSAL")
                    elif any(k in q_lower for k in ["kỳ hạn trả lương", "thời hạn trả lương", "trả lương định kỳ"]):
                        det_domain = "CORE_LABOR"
                        expanded = f"{enriched} quy định về kỳ hạn trả lương cho người lao động Điều 97 Bộ luật Lao động 2019 trả lương theo giờ ngày tuần tháng sản phẩm khoán bất khả kháng"
                        if "WAGE_PAYMENT_SCHEDULE" not in q_events:
                            q_events.append("WAGE_PAYMENT_SCHEDULE")
                    elif any(k in q_lower for k in ["chậm trả lương", "chậm lương"]) and any(k in q_lower for k in ["xử lý", "như thế nào", "giải quyết", "bồi thường", "chế tài"]):
                        det_domain = "CORE_LABOR"
                        expanded = f"{enriched} xử lý trường hợp người sử dụng lao động chậm trả lương Khoản 4 Điều 97 đền bù tiền lãi Điểm b Khoản 2 Điều 35 đơn phương chấm dứt hợp đồng lao động không cần báo trước Điều 23 Nghị định 283/2026/NĐ-CP"
                        if "DELAYED_WAGE_REMEDY" not in q_events:
                            q_events.append("DELAYED_WAGE_REMEDY")
                    elif any(k in q_lower for k in ["khiếu nại", "tạm ngừng làm việc", "ngừng làm việc"]) and any(k in q_lower for k in ["chậm trả lương", "chậm lương", "lương"]):
                        det_domain = "CORE_LABOR"
                        expanded = f"{enriched} quyền khiếu nại của người lao động khi công ty chậm trả lương Điều 94 Bộ luật Lao động 2019 khiếu nại lần đầu 180 ngày Điều 7 Nghị định 24/2018/NĐ-CP khiếu nại lần hai Điều 27 Chánh Thanh tra Sở khởi kiện Tòa án Điều 10 tự ý tạm ngừng làm việc bỏ việc sa thải Điều 125"
                        if "LABOUR_COMPLAINT" not in q_events:
                            q_events.append("LABOUR_COMPLAINT")
                    elif any(k in q_lower for k in ["thỏa thuận công việc", "tên gọi khác", "không phải hợp đồng lao động", "không phải là hợp đồng", "có phải hợp đồng lao động", "có được coi là hợp đồng"]):
                        det_domain = "CORE_LABOR"
                        expanded = f"{enriched} định nghĩa hợp đồng lao động thỏa thuận bằng tên gọi khác việc làm có trả công tiền lương sự quản lý điều hành giám sát được coi là hợp đồng lao động quyền khởi kiện Điều 13 Khoản 1 Bộ luật Lao động 2019"
                        if "DE_FACTO_LABOR_CONTRACT" not in q_events:
                            q_events.append("DE_FACTO_LABOR_CONTRACT")
                        if "EMPLOYMENT_RELATIONSHIP_DEFINITION" not in q_roles:
                            q_roles.append("EMPLOYMENT_RELATIONSHIP_DEFINITION")
                    elif any(k in q_lower for k in ["giấy tờ tùy thân", "bản chính", "giữ bằng", "giữ cccd", "giữ chứng minh", "đòi giữ"]):
                        det_domain = "CORE_LABOR"
                        expanded = f"{enriched} hành vi người sử dụng lao động không được làm khi giao kết thực hiện hợp đồng lao động giữ bản chính giấy tờ tùy thân văn bằng chứng chỉ Điều 17 Khoản 1 Bộ luật Lao động 2019 Điều 15 Nghị định 283/2026/NĐ-CP"
                        if "EMPLOYER_PROHIBITED_ACTS" not in q_events:
                            q_events.append("EMPLOYER_PROHIBITED_ACTS")
                        if "PROHIBITED_ACTS_IDENTIFICATION" not in q_roles:
                            q_roles.append("PROHIBITED_ACTS_IDENTIFICATION")

                    if len(q_events) > 1 and "UNKNOWN" in q_events:
                        q_events.remove("UNKNOWN")
                    self._add_contextual_roles(q_events, q_roles, f"{scenario} {q_text}")
                    if "MISASSIGNED_WORK_TERMINATION" in q_events:
                        expanded = f"{enriched} quyền đơn phương chấm dứt hợp đồng lao động không cần báo trước khi không được bố trí theo đúng công việc thỏa thuận Điều 35 Khoản 2 Điểm a chuyển người lao động làm công việc khác tạm thời quá 60 ngày Điều 29 Bộ luật Lao động 2019 nghĩa vụ bồi thường Điều 40"
                    expanded, det_domain = self._augment_special_regimes(f"{enriched} {q_text}", expanded, det_domain, q_events)
                    q_text_out, expanded = self._propagate_persona_to_issue(q_text, expanded, personas)

                    results.append(
                        DecomposedIssue(
                            issue_id=f"issue_{idx}",
                            raw_issue_text=q_text_out,
                            reference_context=enriched.removesuffix(q_text).rstrip(". "),
                            retrieval_query=expanded,
                            domain=det_domain,
                            legal_event=q_events[0] if q_events else "UNKNOWN",
                            legal_events=q_events,
                            required_evidence_roles=q_roles,
                        )
                    )
                return results

        # Resolve sentence boundaries before applying within-sentence rules such as "hay" or "và".
        if not sub_items and "?" in norm_q:
            q_matches = list(re.finditer(r"([^?]+\?+)", norm_q))
            raw_q_segs = [m.group(1).strip() for m in q_matches if m.group(1).strip()]
            tail = norm_q[q_matches[-1].end():].strip() if q_matches else ""
            if tail:
                if self._QUESTION_MARKER_RE.search(tail) and len(tail) >= 12:
                    raw_q_segs.append(tail)
                elif raw_q_segs:
                    raw_q_segs[-1] = f"{raw_q_segs[-1]} {tail}"

            if len(raw_q_segs) >= 2:
                narrative_prefix = ""
                first_sents = [s.strip() for s in re.split(r"(?<!\d)\.\s+", raw_q_segs[0]) if s.strip()]
                q0_core = raw_q_segs[0]
                if len(first_sents) >= 2 and not self._QUESTION_MARKER_RE.search(first_sents[0]):
                    narrative_prefix = ". ".join(first_sents[:-1])
                    q0_core = first_sents[-1]

                merged_qs: List[str] = []
                for seg in raw_q_segs:
                    seg_clean = seg.strip()
                    seg_no_punct = seg_clean.rstrip("?.! ")
                    if merged_qs and (
                        len(seg_no_punct.split()) < 4
                        or bool(self._ANAPHORIC_ECHO_RE.match(seg_clean))
                    ):
                        merged_qs[-1] = f"{merged_qs[-1]} {seg_clean}"
                    else:
                        merged_qs.append(seg_clean)

                if len(merged_qs) >= 2:
                    core_qs = [q0_core] + merged_qs[1:]
                    # Facts about one person do not establish a relative's or a colleague's status.
                    def new_person(part: str) -> bool:
                        actor = re.match(
                            r"(?:(?:còn|riêng)\s+)?((?:anh|chị|em|vợ|chồng|bố|mẹ|con|bạn|đồng nghiệp)"
                            r"\s+(?:của\s+)?(?:tôi|em|mình))\b", part, re.I
                        )
                        return bool(actor and actor.group(1).lower() not in q0_core.lower())

                    if all(new_person(part) for part in core_qs[1:]) and all(
                        any(term in q.lower() for term in self.LEGAL_TOPIC_KEYWORDS) for q in core_qs
                    ):
                        results = [issue for part in merged_qs for issue in self.decompose(part)]
                        for idx, issue in enumerate(results, 1):
                            issue.issue_id = f"issue_{idx}"
                        return results
                    if any(
                        self._are_distinct_questions(core_qs[i], core_qs[i + 1])
                        for i in range(len(core_qs) - 1)
                    ):
                        for idx, wording in enumerate(merged_qs, 1):
                            enriched = wording
                            if idx > 1 and narrative_prefix and not new_person(wording):
                                enriched = self._enrich_with_scenario(wording, narrative_prefix)
                                if enriched != wording:
                                    shared_facts[idx] = (wording, enriched.removesuffix(wording).rstrip(". "))
                            sub_items.append((enriched, None))

        # 0B. Pattern: 3-domain compound query (sa thải trái luật + BHXH 1 lần + BHTN)
        q_lower = norm_q.lower()
        if not sub_items and any(k in q_lower for k in ["sa thải", "bị đuổi", "chấm dứt trái luật", "bồi thường"]) and \
           any(k in q_lower for k in ["bhxh một lần", "rút bhxh", "bhxh 1 lần"]) and \
           any(k in q_lower for k in ["bhtn", "thất nghiệp", "trợ cấp thất nghiệp"]):
            source_parts = user_phrases(r"sa thải|bị đuổi|chấm dứt|bồi thường", r"bhxh|bảo hiểm xã hội", r"bhtn|thất nghiệp")
            sub_items = [
                ("Công ty sa thải người lao động trái luật, nghĩa vụ bồi thường theo Điều 41 Bộ luật Lao động", "CORE_LABOR"),
                ("Điều kiện rút bảo hiểm xã hội một lần sau khi nghỉ việc theo Điều 70 Luật BHXH", "SOCIAL_INSURANCE"),
                ("Điều kiện hưởng trợ cấp thất nghiệp từ Quỹ BHTN", "UNEMPLOYMENT_INSURANCE"),
            ]

        # 0C. Pattern: Retirement age + Pension rate
        age_wording = re.sub(r"\b(?:đã|chưa) (?:đủ|đến) tuổi (?:nghỉ |hưởng lương )?hưu\b(?! (?:chưa|hay chưa))",
                             "", q_lower)
        age_question = re.search(r"tuổi (?:nghỉ )?hưu.{0,30}(?:bao nhiêu|ra sao|thế nào)|(?:mấy|bao nhiêu) tuổi|"
                                 r"(?:quy định|lộ trình) (?:về )?tuổi nghỉ hưu|tuổi nghỉ hưu\s+(?:và|&)", age_wording)
        if not sub_items and age_question and any(k in q_lower for k in ["lương hưu", "tỷ lệ hưởng", "mức hưởng lương hưu"]) and not re.search(r"(?:đang|vẫn) (?:hưởng|nhận|lĩnh) (?:tiền )?lương hưu|ngoài (?:điều kiện |yêu cầu )?(?:về )?tuổi", q_lower):
            source_parts = user_phrases(r"tuổi|lộ trình", r"lương hưu|tỷ lệ hưởng|mức hưởng")
            sub_items = [
                ("Tuổi nghỉ hưu của người lao động theo Điều 169 Bộ luật Lao động và Nghị định 135/2020", "RETIREMENT"),
                ("Điều kiện và tỷ lệ mức hưởng lương hưu hàng tháng theo Điều 64, 65, 66 Luật BHXH", "SOCIAL_INSURANCE"),
            ]

        # 0D. Pattern: Colloquial informal questions
        if not sub_items:
            # "tai nạn ở cty thì cty trả gì bhxh trả gì"
            if "tai nạn" in q_lower and any(k in q_lower for k in ["cty trả gì", "công ty trả gì", "công ty phải trả"]) and any(k in q_lower for k in ["bhxh trả gì", "quỹ trả gì", "bảo hiểm trả gì"]):
                source_parts = user_phrases(r"tai nạn|cty trả|công ty (?:phải )?trả", r"tai nạn|(?:bhxh|quỹ|bảo hiểm) trả")
                sub_items = [
                    ("Trách nhiệm bồi thường chi phí y tế và tiền lương của công ty khi người lao động bị tai nạn theo Điều 38, 39 Luật ATVSLĐ", "OCCUPATIONAL_SAFETY"),
                    ("Điều kiện và mức hưởng trợ cấp tai nạn lao động từ Quỹ bảo hiểm tai nạn lao động BHXH theo Điều 45, 48 Luật ATVSLĐ và VBHN 06", "OCCUPATIONAL_ACCIDENT_DISEASE"),
                ]
            # "đang nghỉ thai sản cty đuổi việc thì được bồi thường gì và có được tiền thai sản ko" / "nghỉ sinh con xong đi làm lại bị sa thải"
            # Being on / returning from maternity leave raises two independent
            # issues (dismissal protection + BHXH maternity benefit) even when the
            # user does not mention the benefit. Pregnancy alone stays one issue.
            elif any(k in q_lower for k in ["mang thai", "thai sản", "sinh con", "nuôi con"]) and any(k in q_lower for k in ["đuổi việc", "cho nghỉ", "sa thải", "bị sa thải", "cho thôi việc"]) and (
                any(k in q_lower for k in ["tiền thai sản", "chế độ thai sản", "trợ cấp thai sản", "hưởng thai sản", "bảo hiểm trả", "quỹ trả"])
                or any(k in q_lower for k in ["nghỉ sinh", "nghỉ thai sản", "sinh con xong", "sau sinh", "đi làm lại"])
            ):
                source_parts = user_phrases(r"đuổi|cho nghỉ|sa thải|thôi việc|chấm dứt|bồi thường", r"thai sản|nghỉ sinh|sau sinh|sinh con|nuôi con|bảo hiểm|quỹ")
                sub_items = [
                    ("Công ty đơn phương chấm dứt hợp đồng sa thải lao động nữ trong thời gian mang thai nghỉ sinh con nuôi con, nghĩa vụ bảo đảm việc làm và bồi thường theo Điều 37, 41, 137 Bộ luật Lao động", "CORE_LABOR"),
                    ("Quyền lợi điều kiện hưởng chế độ thai sản và quyền khiếu nại bảo vệ quyền lợi của lao động nữ theo Luật Bảo hiểm xã hội", "SOCIAL_INSURANCE"),
                ]
            elif (re.search(r"(?:đủ|đến) tuổi (?:nghỉ |hưởng lương )?hưu", q_lower)
                  and re.search(r"mới (?:có|đóng)|(?:chưa đủ|còn thiếu).{0,34}(?:năm|thời gian đóng)", q_lower)
                  and re.search(r"bhxh|bảo hiểm", q_lower)):
                if (self._QUESTION_MARKER_RE.search(norm_q) and not age_question
                        or re.search(r"(?:đề nghị|yêu cầu|lựa chọn|hưởng|nhận|rút) (?:hưởng )?(?:bhxh|bảo hiểm xã hội|trợ cấp)", q_lower)):
                    # Age and contribution history are premises of the requested entitlement.
                    sub_items = [(norm_q, "SOCIAL_INSURANCE")]
                else:
                    source_parts = user_phrases(r"tuổi|nghỉ hưu", r"bhxh|bảo hiểm|đóng|năm")
                    sub_items = [
                        ("Tuổi nghỉ hưu theo Bộ luật Lao động", "RETIREMENT"),
                        ("Điều kiện hưởng lương hưu và quyền lựa chọn khi còn thiếu thời gian đóng bảo hiểm xã hội", "SOCIAL_INSURANCE"),
                    ]
            # Unpaid insurance + workplace injury = two independent issues: the
            # employer's contribution obligation and its substitute liability for
            # the accident (Điều 39 Khoản 4 Luật ATVSLĐ). If the unpaid insurance
            # *is* the accident insurance, it is only the premise of a single
            # liability question (rubric TC_IN_05) and is not split.
            elif "bảo hiểm tai nạn" not in q_lower and any(k in q_lower for k in ["chưa đóng", "không đóng", "ko đóng", "trốn đóng", "nợ bhxh", "nợ bảo hiểm", "chưa tham gia"]) and any(k in q_lower for k in ["bhxh", "bảo hiểm"]) and any(k in q_lower for k in ["tai nạn", "tnlđ", "máy kẹp", "máy ép", "ngã giàn giáo", "gãy chân", "gãy tay", "đứt tay", "bị thương", "chấn thương", "xe nâng", "máy khâu", "máy may", "đâm vào tay", "kẹp tay", "đâm vào"]):
                # Unpaid contributions are an actual premise of the employer's
                # substitute liability, so keep that clause with the injury.
                source_parts = user_phrases(r"đóng|bhxh|bảo hiểm", r"đóng|nợ (?:bhxh|bảo hiểm)|tai nạn|tnlđ|máy|ngã|gãy|thương|đứt|đâm|chi phí|bồi thường|trả thay")
                sub_items = [
                    ("Công ty chưa đóng bảo hiểm xã hội bắt buộc cho người lao động, nghĩa vụ tham gia và trách nhiệm của người sử dụng lao động theo Điều 168 Bộ luật Lao động và Điều 2 Luật Bảo hiểm xã hội", "CORE_LABOR"),
                    ("Người lao động bị tai nạn lao động khi công ty chưa đóng bảo hiểm xã hội, trách nhiệm của doanh nghiệp thanh toán chi phí y tế tiền lương và bồi thường thay thế cơ quan bảo hiểm theo Điều 38, 39 Luật An toàn vệ sinh lao động", "OCCUPATIONAL_SAFETY"),
                ]
            # "bị gãy chân trong ca làm việc thì có phải ốm đau ko" / "tai nạn lao động có phải là ốm đau không"
            elif any(k in q_lower for k in ["tai nạn lao động", "gãy chân", "gãy tay", "tnlđ", "tai nạn"]) and any(k in q_lower for k in ["có phải ốm đau", "ốm đau không", "ốm đau ko", "hay là ốm đau"]):
                source_parts = user_phrases(r"tai nạn|gãy|tnlđ", r"ốm đau")
                sub_items = [
                    ("Chế độ và quyền lợi bồi thường của người lao động bị tai nạn lao động chấn thương trong giờ làm việc theo Luật An toàn vệ sinh lao động", "OCCUPATIONAL_SAFETY"),
                    ("Phân biệt chế độ ốm đau của Luật Bảo hiểm xã hội không áp dụng đối với tai nạn lao động theo Luật Bảo hiểm xã hội", "SOCIAL_INSURANCE"),
                ]

            # "deal lương ... chỉ trả ... làm phí ... vi phạm luật nào và hướng xử lý"
            elif any(k in q_lower for k in ["deal lương", "thỏa thuận lương", "chỉ trả", "trả thiếu", "bớt lương", "khấu trừ", "làm phí", "thu phí", "trừ phí", "giữ lương", "không trả đủ", "trả không đủ"]) and any(k in q_lower for k in ["vi phạm luật nào", "hướng xử lý", "làm sao để đòi", "giải quyết thế nào", "xử lý thế nào", "đòi lại tiền", "làm gì"]):
                source_parts = user_phrases(r"lương|phí|khấu trừ|vi phạm", r"đòi|xử lý|làm gì|giải quyết")
                sub_items = [
                    ("Hành vi công ty thỏa thuận lương nhưng chỉ trả một phần và tự ý trừ phí có vi phạm pháp luật không", "CORE_LABOR"),
                    ("Quyền lợi và hướng xử lý đòi lại tiền lương của người lao động khi bị công ty trả thiếu", "CORE_LABOR"),
                ]

        # Check for specific compound patterns
        # 1. Pattern: "công ty ... hay/hoặc ... bhxh/bảo hiểm" or "trợ cấp thôi việc ... hay trợ cấp thất nghiệp"
        if not sub_items:
            m_hay = re.search(r"^(.*?)(?:,\s*|\s+)(.+?)\s+(?:hay|hay là|hoặc)\s+(.+?)(\?)?$", norm_q, re.IGNORECASE)
            if m_hay and any(k in norm_q.lower() for k in ["công ty", "bhxh", "bhtn", "thôi việc", "thất nghiệp", "trả lương", "bảo hiểm", "bồi thường"]):
                part1 = m_hay.group(2).strip()
                part2 = m_hay.group(3).strip()
                p2_clean = re.sub(r"[?.!]+$", "", part2).strip().lower()
                is_p2_question_tag = p2_clean in [
                    "không", "ko", "chưa", "sao", "gì", "gì không", "gì ko", "gì khác", "gì khác không", "gì nữa không", "thế nào", "ra sao"
                ] or len(p2_clean) < 8 or not any(kw in p2_clean for kw in self.LEGAL_TOPIC_KEYWORDS)
                if not is_p2_question_tag and len(part1) >= 5 and len(part2) >= 5:
                    source_parts = [f"{m_hay[1].strip()} {part}".strip() for part in (part1, part2)]
                    if "nghỉ sinh con" in norm_q.lower():
                        if re.search(r"bhxh|bảo hiểm", part1, re.I) and re.search(r"công ty|chủ|lương", part2, re.I):
                            source_parts.reverse()
                        sub_items = [
                            ("Nghỉ sinh con thì người sử dụng lao động, công ty có phải trả lương không theo Điều 139 Bộ luật Lao động", "CORE_LABOR"),
                            ("Nghỉ sinh con thì cơ quan bảo hiểm xã hội chi trả trợ cấp thai sản theo Điều 50, 53, 58, 59 Luật BHXH", "SOCIAL_INSURANCE"),
                        ]
                    elif "thôi việc" in norm_q.lower() and "thất nghiệp" in norm_q.lower():
                        if "thất nghiệp" in part1.lower() and "thôi việc" in part2.lower():
                            source_parts.reverse()
                        sub_items = [
                            ("Nghỉ việc thì điều kiện và trách nhiệm chi trả trợ cấp thôi việc của công ty theo Điều 46 Bộ luật Lao động", "CORE_LABOR"),
                            ("Nghỉ việc thì điều kiện hưởng trợ cấp thất nghiệp từ Quỹ BHTN", "UNEMPLOYMENT_INSURANCE"),
                        ]
                    elif "trợ cấp thôi việc" in norm_q.lower():
                        sub_items = [
                            ("Trợ cấp thôi việc cho người lao động nghỉ việc do người sử dụng lao động chi trả theo Điều 46 Bộ luật Lao động", "CORE_LABOR"),
                            ("Cơ quan bảo hiểm xã hội có chi trả tiền trợ cấp thôi việc không theo quy định pháp luật BHXH", "CORE_LABOR"),
                        ]
                    else:
                        # Alternative outcomes share their subject, facts and governing rule.
                        # Splitting either side from the other invents a new legal question.
                        sub_items = [(norm_q, None)]

        # 2. Pattern: "công ty ... và bảo hiểm / BHXH ..."
        if not sub_items:
            m_comp_bh = re.search(r"^(.*?)(?:,\s*|\s+)(công ty|người sử dụng lao động|doanh nghiệp)\s+(.+?)\s+và\s+(bảo hiểm|bhxh|quỹ|cơ quan bhxh)\s+(.+?)(\?)?$", norm_q, re.IGNORECASE)
            if m_comp_bh:
                scen = m_comp_bh.group(1).strip()
                actor1 = m_comp_bh.group(2).strip()
                act1 = m_comp_bh.group(3).strip()
                actor2 = m_comp_bh.group(4).strip()
                act2 = m_comp_bh.group(5).strip()
                clean_scen = re.sub(r"\s+thì$", "", scen, flags=re.IGNORECASE).strip()

                if "tai nạn" in norm_q.lower():
                    source_parts = [f"{clean_scen}, {actor} {act}".strip(", ") for actor, act in ((actor1, act1), (actor2, act2))]
                    sub_items = [
                        (f"{clean_scen}, trách nhiệm bồi thường chi phí y tế và tiền lương của công ty theo Điều 38, 39 Luật ATVSLĐ", "OCCUPATIONAL_SAFETY"),
                        (f"{clean_scen}, điều kiện và mức hưởng trợ cấp tai nạn lao động từ Quỹ BHXH theo Điều 45, 48 Luật ATVSLĐ và VBHN 06", "OCCUPATIONAL_ACCIDENT_DISEASE"),
                    ]
                elif "nghỉ hưu" in norm_q.lower() or "135/2020" in norm_q.lower():
                    source_parts = [f"{clean_scen}, {actor} {act}".strip(", ") for actor, act in ((actor1, act1), (actor2, act2))]
                    sub_items = [
                        (f"{clean_scen}, công ty giải quyết chấm dứt hợp đồng lao động theo Điều 34, 169 Bộ luật Lao động và Nghị định 135/2020", "CORE_LABOR"),
                        (f"{clean_scen}, cơ quan BHXH giải quyết chế độ rút BHXH một lần hoặc đóng tự nguyện theo Điều 70, 98 Luật BHXH", "SOCIAL_INSURANCE"),
                    ]
                else:
                    sub_items = [
                        (f"{clean_scen}, {actor1} {act1}".strip(", "), None),
                        (f"{clean_scen}, {actor2} {act2}".strip(", "), None),
                    ]

        # 3. Pattern: "... từ công ty và từ BHXH" (ví dụ: qua đời do tai nạn nhận từ công ty và từ BHXH)
        if not sub_items:
            m_tu_cty_bh = re.search(r"^(.*?)\s+từ\s+(công ty|người sử dụng lao động|doanh nghiệp)\s+và\s+từ\s+(bhxh|bảo hiểm xã hội|quỹ|bảo hiểm)(.*)$", norm_q, re.IGNORECASE)
            if m_tu_cty_bh:
                pref = m_tu_cty_bh.group(1).strip()
                source_parts = [f"{pref} từ {m_tu_cty_bh[g]} {m_tu_cty_bh[4]}".strip() for g in (2, 3)]
                if re.search(r"qua đời|tử vong|chết", norm_q, re.I) and not re.search(r"(?:không|chưa) (?:qua đời|tử vong|chết)", norm_q, re.I):
                    sub_items = [
                        (f"{pref} khoản tiền bồi thường tử vong từ người sử dụng lao động công ty theo Khoản 5 Điều 38 Luật ATVSLĐ ít nhất 30 tháng tiền lương", "OCCUPATIONAL_SAFETY"),
                        (f"{pref} khoản tiền trợ cấp mai táng và trợ cấp tuất từ cơ quan BHXH theo Điều 85, 86, 87 Luật BHXH và trợ cấp một lần khi chết do TNLĐ Điều 53 Luật ATVSLĐ", "SOCIAL_INSURANCE"),
                    ]
                elif re.search(r"tai nạn|tnlđ|gãy (?:tay|chân)|bị thương", norm_q, re.I):
                    sub_items = [
                        (f"{source_parts[0]} trách nhiệm người sử dụng lao động Điều 38 Điều 39 Luật ATVSLĐ", "OCCUPATIONAL_SAFETY"),
                        (f"{source_parts[1]} điều kiện trợ cấp bảo hiểm tai nạn lao động Điều 45 Điều 48 Luật ATVSLĐ", "OCCUPATIONAL_ACCIDENT_DISEASE"),
                    ]
                else:
                    sub_items = [
                        (f"{pref} từ công ty".strip(), "CORE_LABOR"),
                        (f"{pref} từ BHXH".strip(), "SOCIAL_INSURANCE"),
                    ]

        # 4. Pattern: "được bồi thường hợp đồng thế nào và chế độ thai sản giải quyết ra sao" / "đơn phương chấm dứt... và chế độ BHXH..."
        if not sub_items:
            m_regimes = re.search(r"^(.*?)(?:,\s*|\s+)(được bồi thường\s+.*?|công ty có quyền đơn phương\s+.*?|công ty giải quyết chấm dứt\s+.*?)\s+và\s+(chế độ thai sản\s+.*?|chế độ bhxh\s+.*?|bhxh giải quyết\s+.*?)(\?)?$", norm_q, re.IGNORECASE)
            if m_regimes:
                scen = m_regimes.group(1).strip()
                clean_scen = re.sub(r"\s+thì$", "", scen, flags=re.IGNORECASE).strip()
                source_parts = [f"{clean_scen}, {m_regimes[g]}".strip(", ") for g in (2, 3)]
                if "mang thai" in norm_q.lower() or "thai sản" in norm_q.lower():
                    sub_items = [
                        (f"{clean_scen}, nghĩa vụ bồi thường của công ty khi chấm dứt hợp đồng trái luật theo Điều 37, 41 Bộ luật Lao động", "CORE_LABOR"),
                        (f"{clean_scen}, điều kiện và mức hưởng chế độ thai sản từ cơ quan BHXH khi đã chấm dứt hợp đồng theo Khoản 4 Điều 50 Luật BHXH", "SOCIAL_INSURANCE"),
                    ]
                elif "ốm đau" in norm_q.lower():
                    sub_items = [
                        (f"{clean_scen}, người sử dụng lao động có quyền đơn phương chấm dứt hợp đồng lao động không theo Điểm b Khoản 1 Điều 36 Bộ luật Lao động", "CORE_LABOR"),
                        (f"{clean_scen}, chế độ trợ cấp ốm đau dài ngày của bảo hiểm xã hội theo Điều 43, 45 Luật BHXH", "SOCIAL_INSURANCE"),
                    ]
                else:
                    r1 = m_regimes.group(2).strip()
                    r2 = m_regimes.group(3).strip()
                    sub_items = [
                        (f"{clean_scen}, {r1}".strip(", "), None),
                        (f"{clean_scen}, {r2}".strip(", "), None),
                    ]

        # 5. Pattern: "tham gia / đóng (BHXH bắt buộc) và (BHTN)"
        if not sub_items:
            m_dong_dong = re.search(r"^(.*?)(?:tham gia|đóng)\s+(bhxh bắt buộc|bảo hiểm xã hội bắt buộc|bhxh)\s+và\s+(bhtn|bảo hiểm thất nghiệp)(.*)$", norm_q, re.IGNORECASE)
            if m_dong_dong:
                pref = m_dong_dong.group(1).strip()
                t1 = m_dong_dong.group(2).strip()
                t2 = m_dong_dong.group(3).strip()
                post = m_dong_dong.group(4).strip()
                source_parts = [f"{norm_q[:m_dong_dong.start(2)]}{term} {post}".strip() for term in (t1, t2)]
                if "nước ngoài" in norm_q.lower() or "người nước ngoài" in norm_q.lower():
                    sub_items = [
                        (f"{pref} người lao động nước ngoài có phải đóng tham gia BHXH bắt buộc không theo Điều 2 Luật BHXH và Nghị định 219 {post}".strip(), "SOCIAL_INSURANCE"),
                        (f"{pref} đối tượng tham gia bảo hiểm thất nghiệp lao động nước ngoài {post}".strip(), "UNEMPLOYMENT_INSURANCE"),
                    ]
                elif "thử việc" in norm_q.lower():
                    sub_items = [
                        ("thời gian thử việc, hợp đồng thử việc riêng biệt không phải tham gia BHXH bắt buộc theo Điều 24 Bộ luật Lao động và Điều 2 Luật BHXH", "CORE_LABOR"),
                        ("đối tượng tham gia bảo hiểm thất nghiệp trong thời gian thử việc", "UNEMPLOYMENT_INSURANCE"),
                    ]
                else:
                    sub_items = [
                        (f"{pref} có phải đóng tham gia {t1} không theo quy định Luật BHXH {post}".strip(), "SOCIAL_INSURANCE"),
                        (f"{pref} đối tượng tham gia {t2} {post}".strip(), "UNEMPLOYMENT_INSURANCE"),
                    ]

        # 6. Pattern: "vừa ... vừa ..."
        if not sub_items:
            m_vua = re.search(r"^(.*?)\bvừa\s+([^.?!;\n]+?)\s+vừa\s+([^.?!;\n]+)$", norm_q, re.IGNORECASE)
            if m_vua:
                pref = m_vua.group(1).strip().rstrip(",")
                p1 = m_vua.group(2).strip()
                p2 = m_vua.group(3).strip()
                if any(k in norm_q.lower() for k in ["thất nghiệp", "bhtn"]) and any(k in norm_q.lower() for k in ["bhxh", "rút"]):
                    requested = sorted((p1, p2), key=lambda part: not re.search(r"bhtn|thất nghiệp", part, re.I))
                    source_parts = [f"{pref} {part}".strip() for part in requested]
                    sub_items = [
                        ("Điều kiện và thời hạn nộp hồ sơ hưởng trợ cấp thất nghiệp", "UNEMPLOYMENT_INSURANCE"),
                        ("Điều kiện rút bảo hiểm xã hội một lần theo Điều 70 Luật BHXH", "SOCIAL_INSURANCE"),
                    ]
                elif not self._LIFESTYLE_VUA_RE.search(p1) and not self._LIFESTYLE_VUA_RE.search(p2):
                    ev1 = set(detect_legal_events(p1)) - {"UNKNOWN"}
                    ev2 = set(detect_legal_events(p2)) - {"UNKNOWN"}
                    if ev1 and ev2 and ev1 != ev2:
                        item1 = f"{pref} {p1}".strip() if pref else p1
                        item2 = f"{pref} {p2}".strip() if pref else p2
                        sub_items = [(item1, None), (item2, None)]

        # 7. Pattern: "nhận BHTN và BHXH một lần"
        if not sub_items:
            m_cross_ins = re.search(r"^(.*?)(?:hưởng|nhận|lấy)\s+(?:cả\s+)?(bhtn|trợ cấp thất nghiệp|bảo hiểm thất nghiệp)\s+và\s+(bhxh một lần|bảo hiểm xã hội một lần|bhxh 1 lần)(.*)$", norm_q, re.IGNORECASE)
            if m_cross_ins:
                pref = m_cross_ins.group(1).strip()
                post = m_cross_ins.group(4).strip()
                source_parts = [f"{norm_q[:m_cross_ins.start(2)]}{m_cross_ins[g]} {post}".strip() for g in (2, 3)]
                sub_items = [
                    (f"{pref} điều kiện và thủ tục hưởng trợ cấp thất nghiệp {post}".strip(), "UNEMPLOYMENT_INSURANCE"),
                    (f"{pref} điều kiện và thủ tục rút BHXH một lần theo Điều 70 Luật BHXH {post}".strip(), "SOCIAL_INSURANCE"),
                ]

        # 8. Pattern: "sa thải trái luật ... bồi thường của công ty và hưởng trợ cấp thất nghiệp"
        if not sub_items:
            m_sa_thai_bhtn = re.search(r"^(.*?)(tiền bồi thường\s+.*?)\s+và\s+(có được hưởng trợ cấp thất nghiệp\s+.*?)(\?)?$", norm_q, re.IGNORECASE)
            if m_sa_thai_bhtn:
                pref = m_sa_thai_bhtn.group(1).strip()
                t1 = m_sa_thai_bhtn.group(2).strip()
                t2 = m_sa_thai_bhtn.group(3).strip()
                source_parts = [f"{pref} {term}".strip() for term in (t1, t2)]
                sub_items = [
                    (f"{pref} {t1} theo Điều 41 Bộ luật Lao động", "CORE_LABOR"),
                    (f"{pref} {t2} điều kiện hưởng trợ cấp thất nghiệp", "UNEMPLOYMENT_INSURANCE"),
                ]

        # 9. Pattern: "nợ BHXH 6 tháng ... chốt sổ để hưởng trợ cấp thất nghiệp"
        if not sub_items:
            m_no_bhxh = re.search(r"^(.*?nợ tiền bảo hiểm xã hội.*?)\s+thì\s+(?:người lao động\s+)?có được chốt sổ để hưởng trợ cấp thất nghiệp không(\?)?$", norm_q, re.IGNORECASE)
            if m_no_bhxh:
                scen = m_no_bhxh.group(1).strip()
                source_parts = [f"{scen} có được chốt sổ", f"{scen} để hưởng trợ cấp thất nghiệp"]
                sub_items = [
                    (f"{scen}, công ty và cơ quan bảo hiểm xã hội giải quyết chốt sổ bảo hiểm xã hội như thế nào theo Điều 2 Luật BHXH và Nghị định 158", "SOCIAL_INSURANCE"),
                    (f"{scen}, điều kiện và hồ sơ đề nghị hưởng trợ cấp thất nghiệp khi bị nợ BHXH", "UNEMPLOYMENT_INSURANCE"),
                ]

        # 10. Fallback: Conjunction splitters
        if not sub_items:
            for splitter in self.COMPOUND_SPLITTERS:
                parts = splitter.split(norm_q)
                if len(parts) >= 2:
                    cleaned_parts = [p.strip() for p in parts if len(p.strip()) > 10]
                    if len(cleaned_parts) >= 2 and all(
                        self._can_split_conjunction(cleaned_parts[i], cleaned_parts[i + 1])
                        for i in range(len(cleaned_parts) - 1)
                    ):
                        sub_items = [(p, None) for p in cleaned_parts]
                        break

        # 11. Fallback: simple "và" (preserving negation words like "không"/"chưa")
        if not sub_items and re.search(r"\s+và\s+", norm_q, re.IGNORECASE):
            parts = re.split(r"\s+và\s+", norm_q, maxsplit=1, flags=re.IGNORECASE)
            if (
                len(parts) == 2
                and self._can_split_conjunction(parts[0], parts[1])
                and any(k in parts[1].lower() for k in ["có được", "không trả", "không đóng", "giữ bằng", "đóng tiền", "sa thải", "thất nghiệp", "bhxh", "tai nạn", "bồi thường", "bảo hiểm", "chế độ"])
            ):
                p0_lower = parts[0].lower()
                p0_has_intent = any(k in p0_lower for k in [
                    "có được", "được không", "đúng không", "sai không", "vi phạm", "phạt", "bồi thường", "chế độ", "trách nhiệm", "khiếu nại", "nghỉ việc", "báo trước", "sa thải", "đuổi việc", "thôi việc", "thất nghiệp", "bhxh"
                ]) and not p0_lower.startswith(("tôi làm cho", "tôi làm việc", "tôi đang làm", "em làm cho", "mình làm cho"))
                # An explicit question about a different domain stands on its own
                # even if the sentence starts by describing the worker's job.
                if (self._QUESTION_MARKER_RE.search(parts[0].rstrip("?, "))
                        and self._are_distinct_questions(parts[0], parts[1])):
                    p0_has_intent = True
                if p0_has_intent and len(parts[0].strip()) > 10:
                    p1_text = parts[1].strip()
                    is_multi_contract_p0 = (
                        any(k in p0_lower for k in ["nhiều hợp đồng", "nhiều công ty", "2 công ty", "hai công ty", "ký thêm hợp đồng"])
                        or (("cty a" in p0_lower or "công ty a" in p0_lower) and ("cty b" in p0_lower or "công ty b" in p0_lower))
                    )
                    if not (is_multi_contract_p0 and len(p1_text.split()) <= 8):
                        sub_items = [(parts[0].strip(), None), (p1_text, None)]

        if not sub_items:
            sent_parts = [
                p.strip()
                for p in re.split(
                    r"(?<!\d)\.\s+|\?\s+|;\s+|,\s*(?=(?:nay|bây giờ|hiện nay|hiện tại|ngoài ra|thêm nữa|mặt khác)\s+)",
                    norm_q,
                    flags=re.IGNORECASE,
                )
                if len(p.strip()) >= 12
            ]
            if len(sent_parts) >= 2:
                ev_first = set(detect_legal_events(sent_parts[0])) - {"UNKNOWN"}
                rest_text = ". ".join(sent_parts[1:])
                ev_rest = set(detect_legal_events(rest_text)) - {"UNKNOWN"}
                if "EMPLOYER_PROHIBITED_ACTS" in ev_first and ev_rest and ev_first.isdisjoint(ev_rest):
                    sub_items = [(sent_parts[0], "CORE_LABOR"), (rest_text, None)]

        # Fallback: single issue
        if not sub_items:
            sub_items = [(norm_q, None)]

        # Process each decomposed sub-query
        results: List[DecomposedIssue] = []

        # Only inherit subject if specific occupation (e.g. flight crew) and target has no actor
        subject_keywords = ["thành viên tổ lái"]
        inherited_subject = ""
        first_text_lower = sub_items[0][0].lower()
        for kw in subject_keywords:
            if kw in first_text_lower:
                inherited_subject = kw
                break

        for idx, (sub_text, explicit_dom) in enumerate(sub_items, start=1):
            original_subject = source_parts[idx - 1] if len(source_parts) == len(sub_items) else sub_text
            clean_text = re.sub(r",?\s*(?:thì sao|thì vi phạm quy định nào|thì sai những gì|có đúng không|có được không)\??$", "", original_subject, flags=re.IGNORECASE).strip()
            if not clean_text:
                clean_text = original_subject

            inherited = ""
            if idx > 1 and inherited_subject and inherited_subject not in clean_text.lower():
                if not any(k in clean_text.lower() for k in ["bảo hiểm", "bhxh", "quỹ", "cơ quan bhxh", "công ty", "người sử dụng lao động"]):
                    inherited = inherited_subject
                    clean_text = f"{inherited_subject} {clean_text}"

            clean_lower = clean_text.lower()
            if _asks_one_month_insurance(clean_lower):
                detected_dom = "CROSS_DOMAIN"
                expanded = f"{clean_text} trách nhiệm đóng bảo hiểm xã hội bắt buộc từ 01 tháng Điều 168 Khoản 1 Bộ luật Lao động 2019 Điều 2 Khoản 1 Điểm a và Điều 21 Luật Bảo hiểm xã hội 58/VBHN Điều 44 Nghị định 283/2026/NĐ-CP"
                sub_events = detect_legal_events(clean_text)
                if "INSURANCE_CONTRIBUTION" not in sub_events:
                    sub_events.append("INSURANCE_CONTRIBUTION")
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                if "EMPLOYER_INSURANCE_OBLIGATION" not in sub_roles:
                    sub_roles.append("EMPLOYER_INSURANCE_OBLIGATION")
            elif any(k in clean_lower for k in ["tai nạn", "tnlđ"]) and any(k in clean_lower for k in ["chưa đóng bảo hiểm", "không đóng bảo hiểm", "chưa tham gia", "trốn đóng", "doanh nghiệp chưa đóng", "chưa đóng"]):
                detected_dom = "OCCUPATIONAL_SAFETY"
                expanded = f"{clean_text} trách nhiệm người sử dụng lao động khi người lao động bị tai nạn lao động mà doanh nghiệp chưa đóng bảo hiểm chi phí y tế tiền lương bồi thường trợ cấp Điều 38 Điều 39 Khoản 4 Luật An toàn vệ sinh lao động Điều 44 Nghị định 283/2026/NĐ-CP"
                sub_events = detect_legal_events(clean_text)
                if "OCCUPATIONAL_ACCIDENT" not in sub_events:
                    sub_events.append("OCCUPATIONAL_ACCIDENT")
                if "UNPAID_INSURANCE" not in sub_events:
                    sub_events.append("UNPAID_INSURANCE")
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                for r in ["EMPLOYER_MEDICAL_RESPONSIBILITY", "EMPLOYER_WAGE_RESPONSIBILITY", "EMPLOYER_ACCIDENT_COMPENSATION", "UNINSURED_ACCIDENT_SUBSTITUTION"]:
                    if r not in sub_roles:
                        sub_roles.append(r)
            elif (any(k in clean_lower for k in ["tai nạn", "tnlđ", "bị ngã", "bị té", "té", "ngã giàn giáo", "máy kẹp", "chấn thương", "gãy chân", "gãy tay"])
                  and any(k in clean_lower for k in ["bồi thường", "chi phí", "trợ cấp", "tiền lương", "y tế", "cty trả", "công ty trả", "được gì", "gì không", "hay gì"])):
                detected_dom = "OCCUPATIONAL_SAFETY"
                expanded = f"{clean_text} trách nhiệm người sử dụng lao động khi người lao động bị tai nạn lao động thanh toán chi phí y tế trả đủ tiền lương bồi thường hoặc trợ cấp tai nạn lao động Điều 38 Điều 39 Luật An toàn vệ sinh lao động trợ cấp tai nạn từ Quỹ bảo hiểm xã hội Điều 45"
                sub_events = detect_legal_events(clean_text)
                if "OCCUPATIONAL_ACCIDENT" not in sub_events:
                    sub_events.append("OCCUPATIONAL_ACCIDENT")
                if "WORKPLACE_INJURY" not in sub_events:
                    sub_events.append("WORKPLACE_INJURY")
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                for r in ["EMPLOYER_MEDICAL_RESPONSIBILITY", "EMPLOYER_WAGE_RESPONSIBILITY", "EMPLOYER_ACCIDENT_COMPENSATION"]:
                    if r not in sub_roles:
                        sub_roles.append(r)
            elif "trợ cấp thôi việc" in clean_lower:
                detected_dom = "CORE_LABOR"
                expanded = f"{clean_text} điều kiện hưởng trợ cấp thôi việc người lao động làm việc thường xuyên từ đủ 12 tháng trở lên Điều 46 Bộ luật Lao động 2019 Điều 8 Nghị định 145/2020/NĐ-CP"
                sub_events = detect_legal_events(clean_text)
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                if "TERMINATION_SEVERANCE_ALLOWANCE" not in sub_roles:
                    sub_roles.append("TERMINATION_SEVERANCE_ALLOWANCE")
            elif (
                any(k in clean_lower for k in ["thời hiệu", "quá hạn", "hết thời hiệu"])
                or bool(re.search(r"(?:sau|cách đây|đã qua|từ)\s*\d+\s*(?:tháng|năm)", clean_lower))
            ) and any(k in clean_lower for k in ["kỷ luật", "sa thải", "khiển trách", "cách chức", "vi phạm"]):
                detected_dom = "CORE_LABOR"
                expanded = (
                    f"{clean_text} thời hiệu xử lý kỷ luật lao động 06 tháng 12 tháng liên quan trực tiếp đến tài chính tài sản "
                    "tiết lộ bí mật công nghệ kinh doanh Điều 123 Khoản 1 Khoản 2 Khoản 3 nguyên tắc trình tự xử lý kỷ luật Điều 122 "
                    "hình thức xử lý kỷ luật sa thải Điều 125 Bộ luật Lao động 2019"
                )
                sub_events = detect_legal_events(clean_text)
                if "DISCIPLINE_STATUTE_OF_LIMITATIONS" not in sub_events:
                    sub_events.append("DISCIPLINE_STATUTE_OF_LIMITATIONS")
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
            elif any(k in clean_lower for k in [
                "bằng gốc", "nộp bằng", "bằng đại học gốc", "làm tin", "giữ bằng", "giấy tờ gốc",
                "bản chính", "giữ cccd", "đặt cọc", "tiền cọc", "ký quỹ", "thế chấp",
            ]):
                detected_dom = "CORE_LABOR"
                expanded = (
                    f"{clean_text} hành vi người sử dụng lao động không được làm khi giao kết thực hiện hợp đồng lao động "
                    "giữ bản chính giấy tờ tùy thân văn bằng chứng chỉ yêu cầu thực hiện biện pháp bảo đảm bằng tiền hoặc tài sản khác đặt cọc "
                    "Điều 17 Khoản 1 Khoản 2 Bộ luật Lao động 2019 Điều 15 Khoản 2 Khoản 3 Nghị định 283/2026/NĐ-CP"
                )
                sub_events = detect_legal_events(clean_text)
                if "EMPLOYER_PROHIBITED_ACTS" not in sub_events:
                    sub_events.append("EMPLOYER_PROHIBITED_ACTS")
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                if "PROHIBITED_ACTS_IDENTIFICATION" not in sub_roles:
                    sub_roles.append("PROHIBITED_ACTS_IDENTIFICATION")
            elif any(k in clean_lower for k in ["nhiều hợp đồng", "nhiều công ty", "2 công ty", "hai công ty"]) or (("cty a" in clean_lower or "công ty a" in clean_lower) and ("cty b" in clean_lower or "công ty b" in clean_lower)):
                detected_dom = "CROSS_DOMAIN" if any(k in clean_lower for k in ["bảo hiểm", "bhxh", "bhyt", "bhtn"]) else "CORE_LABOR"
                expanded = (
                    f"{clean_text} người lao động có thể giao kết nhiều hợp đồng lao động với nhiều người sử dụng lao động "
                    "việc tham gia bảo hiểm xã hội bảo hiểm y tế bảo hiểm thất nghiệp Điều 19 Khoản 1 Khoản 2 Bộ luật Lao động 2019"
                )
                sub_events = detect_legal_events(clean_text)
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                if "MULTIPLE_CONTRACTS_PERMISSION" not in sub_roles:
                    sub_roles.append("MULTIPLE_CONTRACTS_PERMISSION")
            elif any(k in clean_lower for k in ["từ chối làm việc", "từ chối tiếp tục làm việc"]) or (
                any(k in clean_lower for k in ["sạt lở", "đe dọa trực tiếp đến tính mạng", "nguy cơ tai nạn", "mất an toàn"])
                and "từ chối" in clean_lower
            ):
                detected_dom = "CROSS_DOMAIN"
                expanded = (
                    f"{clean_text} quyền từ chối làm việc khi có nguy cơ đe dọa trực tiếp đến tính mạng sức khỏe "
                    "không bị coi là vi phạm kỷ luật lao động Điểm d Khoản 1 Điều 5 Bộ luật Lao động Điểm đ Khoản 1 Điều 6 Luật An toàn vệ sinh lao động"
                )
                sub_events = detect_legal_events(clean_text)
                if "SAFETY_WORK_REFUSAL" not in sub_events:
                    sub_events.append("SAFETY_WORK_REFUSAL")
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
            elif any(k in clean_lower for k in ["nợ lương", "chậm lương", "chậm trả lương"]) and any(k in clean_lower for k in ["nghỉ", "té", "nghỉ việc", "báo trước"]):
                detected_dom = "CORE_LABOR"
                expanded = f"{clean_text} người lao động có quyền đơn phương chấm dứt hợp đồng lao động không cần báo trước khi không được trả đủ lương hoặc trả lương không đúng thời hạn Điều 35 Khoản 2 Điểm b Bộ luật Lao động 2019"
                sub_events = detect_legal_events(clean_text)
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
            elif any(k in clean_lower for k in ["deal lương", "thỏa thuận lương", "chỉ trả", "trả thiếu", "bớt lương", "khấu trừ", "làm phí", "thu phí", "trừ phí", "giữ lương", "không trả đủ", "trả không đủ"]) and not any(k in norm_q.lower() for k in ["giúp việc gia đình", "người giúp việc", "lao động giúp việc"]):
                detected_dom = "CORE_LABOR"
                expanded = f"{clean_text} người sử dụng lao động phải trả lương đầy đủ đúng hạn không được can thiệp tự quyết chi tiêu lương khấu trừ tiền lương chỉ để bồi thường thiệt hại xử phạt hành vi trả không đủ tiền lương quyền đơn phương chấm dứt hợp đồng lao động Điều 90 Điều 94 Điều 102 Điều 35 Khoản 2 Điểm b Điều 188 Bộ luật Lao động 2019 Điều 17 Nghị định 12/2022/NĐ-CP Điều 23 Nghị định 283/2026/NĐ-CP"
                sub_events = detect_legal_events(clean_text)
                if "WAGE_AND_SALARY" not in sub_events:
                    sub_events.append("WAGE_AND_SALARY")
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                for r in ["WAGE_PAYMENT_RULE", "WAGE_DEDUCTION_LIMIT", "UNDERPAYMENT_SANCTION", "DISPUTE_RESOLUTION_PROCEDURE"]:
                    if r not in sub_roles:
                        sub_roles.append(r)
            elif not employee_initiates_exit(clean_text) and any(k in clean_lower for k in [
                "mang thai", "thai sản", "nuôi con dưới 12 tháng", "nuôi con dưới 1 tuổi",
                "con dưới 1 tuổi", "con dưới 12 tháng", "con chưa đủ 1 tuổi", "con nhỏ dưới 1 tuổi",
                "bạn nữ con dưới 1 tuổi"
            ]) and any(k in clean_lower for k in [
                "sa thải", "đuổi việc", "chấm dứt", "cắt giảm", "không có việc", "sắp xếp việc", "cho nghỉ", "thỏa thuận", "báo trước"
            ]):
                detected_dom = "CORE_LABOR"
                expanded = f"{clean_text} người sử dụng lao động không được sa thải hoặc đơn phương chấm dứt hợp đồng lao động đối với lao động nữ mang thai nuôi con dưới 12 tháng tuổi Điều 37 Khoản 3 Điều 137 Khoản 3 Bộ luật Lao động 2019 tạm thời chuyển người lao động làm công việc khác Điều 29"
                sub_events = detect_legal_events(clean_text)
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                if "PREGNANCY_DISMISSAL_PROHIBITION" not in sub_roles:
                    sub_roles.append("PREGNANCY_DISMISSAL_PROHIBITION")
            elif (any(k in clean_lower for k in ["trả sổ", "chốt sổ", "trả lại sổ"]) or
                  ("sổ bảo hiểm" in clean_lower and re.search(r"nghỉ việc|thôi việc|chấm dứt|giữ sổ", clean_lower))):
                detected_dom = "CORE_LABOR"
                expanded = (f"{clean_text} trách nhiệm của người sử dụng lao động khi chấm dứt hợp đồng lao động "
                            "xác nhận thời gian đóng BHXH và bảo hiểm thất nghiệp trả lại bản chính giấy tờ cung cấp bản sao "
                            "tài liệu khi có yêu cầu điểm a và điểm b khoản 3 Điều 48 Bộ luật Lao động")
                sub_events = detect_legal_events(clean_text)
                if "TERMINATION" not in sub_events:
                    sub_events.append("TERMINATION")
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                if "TERMINATION_SETTLEMENT_OBLIGATION" not in sub_roles:
                    sub_roles.append("TERMINATION_SETTLEMENT_OBLIGATION")
            elif "thực tập" in clean_lower and not employer_secondment(clean_text):
                detected_dom = "CORE_LABOR"
                expanded = f"{clean_text} thực tập theo chương trình đào tạo của trường không phải quan hệ lao động hợp đồng đào tạo nghề học nghề tập nghề Điều 13 Khoản 1 Điều 61 Điều 62 Bộ luật Lao động 2019"
                sub_events = detect_legal_events(clean_text)
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
                if "EMPLOYMENT_RELATIONSHIP_DEFINITION" not in sub_roles:
                    sub_roles.append("EMPLOYMENT_RELATIONSHIP_DEFINITION")
                if "EMPLOYER_TRAINING_OBLIGATION" not in sub_roles:
                    sub_roles.append("EMPLOYER_TRAINING_OBLIGATION")
            else:
                expanded = self.expander.expand(clean_text)
                detected_dom = explicit_dom or self._detect_domain(clean_text)
                sub_events = detect_legal_events(clean_text)
                sub_roles = determine_required_evidence_roles(sub_events, clean_lower)
            self._add_contextual_roles(sub_events, sub_roles, norm_q)
            if len(sub_events) > 1 and "UNKNOWN" in sub_events:
                sub_events.remove("UNKNOWN")
            if "MISASSIGNED_WORK_TERMINATION" in sub_events and "Điều 35 Khoản 2 Điểm a" not in expanded:
                expanded = (
                    f"{clean_text} quyền đơn phương chấm dứt hợp đồng lao động không cần báo trước khi không được bố trí theo đúng công việc thỏa thuận "
                    "Điều 35 Khoản 2 Điểm a chuyển người lao động làm công việc khác tạm thời quá 60 ngày Điều 29 Bộ luật Lao động 2019 nghĩa vụ bồi thường Điều 40"
                )
            expanded, detected_dom = self._augment_special_regimes(clean_text, expanded, detected_dom, sub_events)
            if sub_text != original_subject:
                expanded = f"{expanded} {sub_text}"
                detected_dom = explicit_dom or detected_dom
            if len(sub_items) >= 2:
                wording, background = shared_facts.get(idx, (original_subject, ""))
                raw_out, expanded = self._propagate_persona_to_issue(wording, expanded, personas)
                inherited = " ".join(filter(None, (background, inherited)))
            else:
                raw_out = sub_text
            results.append(
                DecomposedIssue(
                    issue_id=f"issue_{idx}",
                    raw_issue_text=raw_out,
                    reference_context=inherited,
                    retrieval_query=expanded,
                    domain=detected_dom,
                    legal_event=sub_events[0] if sub_events else "UNKNOWN",
                    legal_events=sub_events,
                    required_evidence_roles=sub_roles,
                )
            )

        return results

    def _detect_domain(self, text: str) -> str:
        """Detects primary domain of a decomposed sub-query with fine-grained action precedence."""
        t = text.lower()
        if maternity_return_timing(text) and not any(s in t for s in ("bhxh", "bảo hiểm xã hội", "trợ cấp")):
            return "CORE_LABOR"

        # 1. Foreign worker
        if any(k in t for k in ["lao động nước ngoài", "người nước ngoài", "work permit", "giấy phép lao động", "gplđ", "219/2025"]):
            if not any(k in t for k in ["bhtn", "thất nghiệp", "bhxh", "bảo hiểm"]):
                return "FOREIGN_WORKER"

        # 2. Unemployment insurance
        if any(k in t for k in ["thất nghiệp", "bhtn", "quỹ bhtn", "việc làm", "chốt sổ để hưởng trợ cấp thất nghiệp", "hưởng thất nghiệp", "hưởng bhtn"]):
            if not any(k in t for k in ["chốt sổ bảo hiểm xã hội", "nợ bhxh", "nợ tiền bảo hiểm", "bhxh một lần"]):
                return "UNEMPLOYMENT_INSURANCE"

        # 3. Occupational safety (Employer duty, compensation & safety refusal)
        if any(k in t for k in ["bồi thường của công ty khi bị tai nạn", "công ty phải bồi thường khi tai nạn", "công ty có phải bồi thường trợ cấp", "tiền bồi thường nào từ công ty", "luật 84", "atvslđ", "bồi thường tai nạn", "trách nhiệm bồi thường chi phí y tế và tiền lương của công ty", "từ chối làm việc", "đe dọa tính mạng", "sạt lở", "nguy cơ tai nạn"]):
            if not any(k in t for k in ["quỹ tnlđ", "bảo hiểm giải quyết", "trợ cấp tnlđ"]):
                return "OCCUPATIONAL_SAFETY"

        # 4. Occupational accident disease (Fund benefits)
        if any(k in t for k in ["quỹ tnlđ", "trợ cấp tnlđ", "bảo hiểm giải quyết", "suy giảm khả năng lao động", "bệnh nghề nghiệp", "04/vbhn", "quỹ bảo hiểm tnlđ"]):
            return "OCCUPATIONAL_ACCIDENT_DISEASE"

        # 5. Core Labor (Contractual rights, employer obligations, termination, severance, discipline)
        if any(k in t for k in ["chấm dứt hợp đồng", "đơn phương", "sa thải", "bồi thường hợp đồng", "trợ cấp thôi việc", "thử việc", "trả lương", "nghĩa vụ bồi thường của công ty", "kỷ luật", "khiển trách", "cắt thưởng", "xét thưởng"]):
            if not any(k in t for k in ["chế độ thai sản", "chế độ ốm đau", "bhxh giải quyết", "cơ quan bhxh"]):
                return "CORE_LABOR"

        # 6. Retirement
        if any(k in t for k in ["tuổi nghỉ hưu", "135/2020", "nghị định 135"]) and not any(k in t for k in ["bhxh giải quyết", "rút một lần", "đóng tự nguyện"]):
            return "RETIREMENT"

        # 7. Social Insurance
        if any(k in t for k in ["bhxh", "bảo hiểm xã hội", "thai sản", "nghỉ sinh", "ốm đau", "rút một lần", "bhxh một lần", "hưu trí", "tử tuất", "mai táng", "58/vbhn", "chốt sổ bảo hiểm xã hội"]):
            return "SOCIAL_INSURANCE"

        return "CORE_LABOR"

    def _enrich_with_scenario(self, raw_q: str, scenario: str) -> str:
        """Finds sentences in scenario relevant to the sub-question and joins them."""
        if not scenario:
            return raw_q
        sentences = [p.strip() for p in re.split(r"(?<!\d)\.|\.(?!\d)|\n+|:", scenario) if p.strip()]
        matched: List[str] = []
        q_lower = raw_q.lower()
        for s in sentences:
            s_lower = s.lower()
            if any(k in q_lower for k in ["làm thêm", "tăng ca", "ngoài giờ"]):
                if any(k in s_lower for k in ["làm thêm", "tăng ca", "ngoài giờ", "giờ", "trừ thưởng"]):
                    matched.append(s)
            elif any(k in q_lower for k in ["báo trước", "nghỉ việc", "chấm dứt", "bồi thường"]):
                if any(k in s_lower for k in ["hợp đồng", "hđlđ", "báo trước", "nghỉ việc", "chấm dứt", "bồi thường"]):
                    matched.append(s)
            elif any(k in q_lower for k in ["phép năm", "ngày phép", "nghỉ phép", "nghỉ hằng năm"]):
                if re.search(r"\blàm (?:việc|đủ|tròn|được)|điều kiện (?:bình thường|lao động)|"
                             r"\bnặng nhọc|\bkhuyết tật|\bchưa thành niên", s_lower):
                    matched.append(s)
            elif any(k in q_lower for k in ["lương", "tiền lương", "thu nhập"]):
                if re.search(r"trả lương|chậm trả|nợ lương|kỳ hạn trả|mức lương", s_lower):
                    matched.append(s)
            elif any(k in q_lower for k in ["bhxh", "bảo hiểm"]):
                if re.search(r"bhxh|bảo hiểm", s_lower):
                    matched.append(s)
            elif any(k in q_lower for k in ["thông báo", "kết quả", "kéo dài", "ký hợp đồng"]):
                if re.search(r"thông báo|kết quả|kéo dài|đạt yêu cầu", s_lower):
                    matched.append(s)
            elif any(k in q_lower for k in ["từ chối", "kỷ luật", "khiển trách", "thưởng", "an toàn"]):
                if any(k in s_lower for k in ["sạt lở", "tính mạng", "sức khỏe", "từ chối", "kỷ luật", "khiển trách", "thưởng", "nguy cơ", "nguy hiểm"]):
                    matched.append(s)
            elif any(k in q_lower for k in ["thỏa thuận", "hợp đồng", "kiện", "trả tiền công"]):
                if any(k in s_lower for k in ["thỏa thuận", "hợp đồng", "công việc", "tiền công", "thanh toán"]):
                    matched.append(s)
            elif any(k in q_lower for k in ["giấy tờ", "tùy thân", "bản chính"]):
                if any(k in s_lower for k in ["giấy tờ", "tùy thân", "bản chính", "quản lý tiền", "trung thực"]):
                    matched.append(s)

        if any(k in q_lower for k in ["bhxh", "bảo hiểm"]):
            for s in sentences:
                if "thử việc riêng" in s.lower() and s not in matched:
                    matched.insert(0, s)

        if matched:
            return " ".join(matched) + ". " + raw_q
        return raw_q
