# -*- coding: utf-8 -*-
"""
VietLabor AI - Material Premise Gate (Phase 5F)
Deterministic gate evaluating whether a query provides sufficient factual premises
to anchor a specific statutory regime. Prevents premature statutory anchoring
and enforces clarification BEFORE retrieval when material legal premises are missing.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from rag.legal_issue_parser import LegalIssue

logger = logging.getLogger(__name__)


@dataclass
class PremiseGateResult:
    """Outcome of material premise evaluation."""
    is_sufficient: bool
    needs_clarification: bool
    category: str
    missing_facts: List[str] = field(default_factory=list)
    clarification_question: Optional[str] = None
    clarification_options: List[str] = field(default_factory=list)
    forbidden_provisions: List[str] = field(default_factory=list)
    reason: Optional[str] = None


class MaterialPremiseGate:
    """Evaluates factual completeness across legal categories before retrieval."""

    def evaluate(
        self,
        issue: LegalIssue,
        context_facts: Optional[Dict[str, Any]] = None,
    ) -> PremiseGateResult:
        """Evaluates whether the legal premise has sufficient factual grounding."""
        facts = context_facts or {}
        q_lower = issue.raw_query.lower()

        # Anti-Interruption Guardrail: Scenarios & complex consultations must NEVER be interrupted.
        from rag.query_processor import is_scenario_or_legal_consultation, notice_concerns_termination
        if is_scenario_or_legal_consultation(issue.raw_query):
            forbidden_provisions = []
            is_explicit_severance = any(k in q_lower for k in ["trợ cấp thôi việc", "tiền thôi việc"])
            if not is_explicit_severance:
                forbidden_provisions.append("18/VBHN-VPQH#d46")
                forbidden_provisions.append("VBHN_18_2026#d46")
            return PremiseGateResult(
                is_sufficient=True,
                needs_clarification=False,
                category="SCENARIO_LEGAL_CONSULTATION_SUFFICIENT",
                forbidden_provisions=forbidden_provisions,
                reason="Real-world scenario / legal consultation bypassed clarification gate for comprehensive advisory generation",
            )

        # -------------------------------------------------------------
        # CATEGORY 1: Relationship Ambiguity (Internship / Training / De Facto Employee)
        # -------------------------------------------------------------
        is_internship_query = (
            issue.internship_status in ["POSSIBLE", "COMPANY_DIRECT"]
            or "thực tập" in q_lower
            or issue.material_facts.get("claimed_label") == "internship"
        )

        if is_internship_query:
            has_school_fact = (
                bool(facts.get("school_program"))
                or issue.internship_status == "SCHOOL_PROGRAM"
                or (facts.get("relationship_type") == "INTERNSHIP")
                or any(k in q_lower for k in [
                    "theo chương trình của trường", "có giấy giới thiệu của trường",
                    "thỏa thuận với trường", "giấy giới thiệu", "đồ án"
                ])
            )
            has_employee_fact = (
                bool(facts.get("de_facto_employee"))
                or (facts.get("relationship_type") == "EMPLOYMENT")
            )
            has_probation_fact = (
                bool(facts.get("probation_clarified"))
                or (facts.get("relationship_type") == "PROBATION")
                or (facts.get("topic") == "thử việc")
            )

            if not (has_school_fact or has_employee_fact or has_probation_fact):
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="RELATIONSHIP_AMBIGUITY_INTERNSHIP",
                    missing_facts=["internship_program_type", "work_subordination", "wage_agreement"],
                    clarification_question=(
                        "1. Bạn thực tập theo chương trình của nhà trường hay do công ty trực tiếp tuyển dụng?\n\n"
                        "2. Hai bên có thỏa thuận trả công cho công việc bạn làm không? "
                        "Công ty có phân công, quản lý và giám sát việc bạn làm như với nhân viên không?"
                    ),
                    clarification_options=[
                        "Thực tập theo trường (có giấy giới thiệu)",
                        "Công ty tự tuyển, làm việc như nhân viên",
                        "Thực ra là thử việc trước khi ký HĐ",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=["18/VBHN-VPQH#d46", "VBHN_18_2026#d46"],
                    reason="Internship relationship nature (school program vs de facto employment vs probation) is unknown",
                )

        # -------------------------------------------------------------
        # CATEGORY 2: Collaborator / Freelancer Ambiguity
        # -------------------------------------------------------------
        is_collaborator_query = (
            issue.material_facts.get("claimed_label") == "collaborator"
            or any(k in q_lower for k in ["cộng tác viên", "ctv", "freelance"])
        )
        if is_collaborator_query:
            has_subordination = (
                issue.material_facts.get("has_subordination", False)
                or any(k in q_lower for k in ["chấm công", "làm 8 tiếng", "làm 8h", "ngồi văn phòng", "cố định"])
            )
            has_clarified = facts.get("collaborator_nature_clarified") or any(k in q_lower for k in ["đã ký hợp đồng dịch vụ", "tự do hoàn toàn"])
            if has_subordination and not has_clarified:
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="RELATIONSHIP_AMBIGUITY_COLLABORATOR",
                    missing_facts=["actual_subordination_evidence", "agreement_type"],
                    clarification_question=(
                        "Công ty trực tiếp quản lý giờ giấc, giao việc và trả công định kỳ cho bạn, hay bạn chỉ giao nộp sản phẩm theo hợp đồng cộng tác viên?"
                    ),
                    clarification_options=[
                        "Có chấm công, làm việc cố định theo giờ",
                        "Làm việc tự do, chỉ nhận thù lao theo sản phẩm",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=["18/VBHN-VPQH#d46", "VBHN_18_2026#d46"],
                    reason="Collaborator label with employee-like subordination requires clarification",
                )

        # -------------------------------------------------------------
        # CATEGORY 3: Informal Arrangement Ambiguity (Làm quen việc / Đi làm ké)
        # -------------------------------------------------------------
        informal_signals = ["làm quen việc", "làm quen", "đi làm ké", "làm ké", "làm thử việc không lương", "thử việc miệng"]
        is_informal_arrangement = (
            any(k in q_lower for k in informal_signals)
            or issue.material_facts.get("claimed_label") in ["familiarization", "informal_help"]
        )
        if is_informal_arrangement:
            has_clarified = facts.get("relationship_clarified") or facts.get("relationship_type")
            if not has_clarified:
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="INFORMAL_ARRANGEMENT_AMBIGUITY",
                    missing_facts=["agreement_type", "job_qualification_level", "work_subordination"],
                    clarification_question=(
                        "Bạn và công ty đã thỏa thuận thử việc, học nghề, tập nghề hay bắt đầu làm việc chính thức? "
                        "Trong thời gian đó, ai giao việc và quản lý giờ giấc của bạn?"
                    ),
                    clarification_options=[
                        "Thực chất là thử việc trước khi ký HĐ",
                        "Được nhận vào học việc / tập nghề",
                        "Tham gia hỗ trợ dự án, không có văn bản",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=["18/VBHN-VPQH#d46", "VBHN_18_2026#d46"],
                    reason="Informal arrangement label is not a recognized legal relationship",
                )

        # -------------------------------------------------------------
        # CATEGORY 4: Unsigned Employment / Missing Contract Facts
        # -------------------------------------------------------------
        unsigned_signals = [
            "chưa ký hợp đồng", "chưa ký hđlđ", "chưa ký giấy tờ", "chưa ký gì",
            "không ký hợp đồng", "không có hợp đồng", "không ký giấy tờ", "chưa ký gì hết",
        ]
        is_unsigned_query = (
            (issue.contract_status == "UNSIGNED" or any(k in q_lower for k in unsigned_signals))
            and any(k in q_lower for k in ["có sao", "quyền lợi", "được không", "thế nào", "ra sao", "có vi phạm", "bảo vệ"])
            and not any(k in q_lower for k in ["xử phạt", "phạt bao nhiêu", "nghị định 12"])
        )
        if is_unsigned_query:
            has_clarified = facts.get("unsigned_clarified") or facts.get("relationship_clarified")
            if not has_clarified:
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="UNSIGNED_EMPLOYMENT_AMBIGUITY",
                    missing_facts=["nature_of_work", "wage_payment_form", "probation_vs_employment"],
                    clarification_question=(
                        "Để xác định chính xác quyền lợi và nghĩa vụ của công ty khi chưa ký hợp đồng bằng văn bản, "
                        "bạn vui lòng cho biết thêm:\n"
                        "1. Bạn và công ty có thỏa thuận miệng về công việc, tiền lương và thời gian làm việc không?\n"
                        "2. Hàng tháng bạn có được trả lương, chấm công và chịu sự quản lý, giám sát trực tiếp không?"
                    ),
                    clarification_options=[
                        "Có thỏa thuận lương, chấm công và nhận lương hàng tháng",
                        "Mới vào làm thử, chưa thỏa thuận cụ thể",
                        "Làm theo việc tự do, không có giờ cố định",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=["18/VBHN-VPQH#d46", "VBHN_18_2026#d46"],
                    reason="Unsigned employment relationship requires establishing actual labor subordination and wage payment",
                )

        # -------------------------------------------------------------
        # CATEGORY 5: Seasonal / Contract Type Ambiguity
        # -------------------------------------------------------------
        is_seasonal_type_query = (
            any(k in q_lower for k in ["thời vụ", "mùa vụ"])
            and any(k in q_lower for k in ["thuộc loại gì", "loại hợp đồng nào", "là loại gì", "hợp đồng gì", "hợp đồng loại gì"])
        )
        if is_seasonal_type_query:
            has_term = (
                any(k in issue.qualifiers for k in ["contract_indefinite", "contract_definite_12_36_months", "contract_under_12_months"])
                or bool(facts.get("contract_term"))
            )
            if not has_term:
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="CONTRACT_TYPE_AMBIGUITY",
                    missing_facts=["contract_duration_type", "agreed_term"],
                    clarification_question=(
                        "Hợp đồng ghi ngày kết thúc nào, hay hai bên thỏa thuận làm việc không xác định thời hạn?"
                    ),
                    clarification_options=[
                        "Thỏa thuận công việc ngắn hạn dưới 12 tháng",
                        "Thỏa thuận từ 12 đến 36 tháng",
                        "Không thỏa thuận thời hạn cụ thể",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=[],
                    reason="Seasonal work classification depends on agreed duration under Điều 20 BLLĐ 2019",
                )

        # -------------------------------------------------------------
        # CATEGORY 6: Apprenticeship / Vocational Training Ambiguity
        # -------------------------------------------------------------
        is_apprenticeship_query = (
            any(k in q_lower for k in ["học việc", "tập nghề", "học nghề"])
            and any(k in q_lower for k in ["không có lương", "không được đồng nào", "không trả tiền", "không trả lương", "0 đồng", "ko có lương", "không có tiền"])
        )
        if is_apprenticeship_query:
            has_clarified = facts.get("apprenticeship_clarified") or facts.get("direct_labor")
            if not has_clarified:
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="APPRENTICESHIP_TRAINING_AMBIGUITY",
                    missing_facts=["training_contract", "work_performance"],
                    clarification_question=(
                        "Bạn chỉ quan sát, thực hành nghề hay trực tiếp làm sản phẩm cho công ty? "
                        "Hai bên có ký hợp đồng đào tạo hoặc thỏa thuận trả lương không?"
                    ),
                    clarification_options=[
                        "Trực tiếp làm việc, tạo ra sản phẩm/doanh thu cho công ty",
                        "Chỉ quan sát và thực hành học hỏi, không tạo ra sản phẩm",
                        "Có ký hợp đồng đào tạo nghề bằng văn bản",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=["18/VBHN-VPQH#d46", "VBHN_18_2026#d46"],
                    reason="Legality of unpaid apprenticeship depends on direct labor participation under Điều 61 BLLĐ",
                )

        # -------------------------------------------------------------
        # CATEGORY 7: Probation Duration & Transition (Ambiguous Qualification)
        # -------------------------------------------------------------
        from rag.probation_facts import is_contract_under_one_month

        is_sanction_query = (issue.intent == "SANCTION" or any(k in q_lower for k in ["bị phạt", "xử phạt", "phạt bao nhiêu", "nghị định 12"]))
        is_under_1_month = is_contract_under_one_month(issue.raw_query)
        is_probation = (
            issue.topic == "probation"
            or issue.relationship_type == "PROBATION"
            or facts.get("topic") == "thử việc"
            or facts.get("relationship_type") == "PROBATION"
            or any(k in q_lower for k in ["thử việc 3 tháng", "thử việc 2 tháng", "thử việc 1 tháng"])
        )

        is_probation_duration_query = (
            is_probation
            and not is_sanction_query
            and not is_under_1_month
            and (
                any(k in q_lower for k in ["mấy tháng", "bao lâu", "bao nhiêu ngày", "đúng không", "đúng luật không"])
                or bool(re.search(r"\bthử việc\s+(?:trong\s+)?\d+\s+ngày\b", q_lower))
                or any(k in q_lower for k in ["3 tháng", "2 tháng", "1 tháng", "quá thời gian"])
                or bool(facts.get("probation_clarified"))
                or any(k in q_lower for k in ["thực ra là thử việc", "công ty bảo thử việc", "thử việc trước khi ký", "thử việc 3 tháng"])
            )
            and "probation_salary" not in issue.qualifiers
            and "probation_cancellation" not in issue.qualifiers
        )
        if is_probation_duration_query:
            has_qual = (
                any(k in issue.qualifiers for k in [
                    "probation_enterprise_manager", "probation_college_degree",
                    "probation_intermediate", "probation_other_work"
                ])
                or bool(facts.get("qualification"))
            )
            if not has_qual:
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="PROBATION_DURATION_QUALIFICATION_MISSING",
                    missing_facts=["job_qualification_level"],
                    clarification_question=(
                        "Công việc bạn đang thử yêu cầu trình độ hoặc chức danh nào?"
                    ),
                    clarification_options=[
                        "Người quản lý doanh nghiệp",
                        "Cao đẳng trở lên",
                        "Trung cấp / công nhân kỹ thuật",
                        "Công việc khác",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=["18/VBHN-VPQH#d46", "VBHN_18_2026#d46"],
                    reason="Probation duration strictly depends on job qualification level (Điều 25 BLLĐ)",
                )

        # -------------------------------------------------------------
        # CATEGORY 8: Resignation / Termination Notice Period (Ambiguous Contract Term)
        # -------------------------------------------------------------
        is_no_notice_exception = any(k in q_lower for k in [
            "không cần báo trước", "không phải báo trước", "có cần báo trước",
            "có phải báo trước", "trường hợp nào", "miễn báo trước"
        ])
        is_compensation_query = any(k in q_lower for k in ["bồi thường", "trái pháp luật", "trái luật"])
        is_notice_duration_inquiry = any(k in q_lower for k in [
            "báo trước mấy ngày", "báo trước bao nhiêu ngày", "báo trước bao lâu",
            "cần báo trước bao lâu", "phải báo trước bao lâu", "thời hạn báo trước"
        ])

        is_termination_notice_query = (
            is_notice_duration_inquiry
            and notice_concerns_termination(issue.raw_query)
            and not is_no_notice_exception
            and not is_compensation_query
        )
        if is_termination_notice_query:
            has_term = (
                any(k in issue.qualifiers for k in [
                    "contract_indefinite", "contract_definite_12_36_months",
                    "contract_under_12_months", "special_occupation_notice",
                    "domestic_worker",
                ])
                or bool(facts.get("contract_term"))
                or bool(facts.get("special_occupation"))
                or any(k in q_lower for k in [
                    "không xác định", "vô thời hạn", "12 tháng", "24 tháng", "36 tháng",
                    "dưới 12 tháng", "1 năm", "2 năm", "3 năm", "thử việc",
                    "giúp việc gia đình", "người giúp việc",
                ])
                or bool(re.search(
                    r"(?:hợp\s+đồng|hđlđ|hđ|thời\s+hạn|ký|loại)(?:\s+\w+){0,5}?\s+\d+\s*(?:tháng|năm|ngày)\b",
                    q_lower,
                ))
            )
            if not has_term:
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="RESIGNATION_NOTICE_TERM_MISSING",
                    missing_facts=["contract_duration_type", "terminating_party"],
                    clarification_question=(
                        "Ai chủ động chấm dứt hợp đồng? Hợp đồng của bạn là loại không xác định thời hạn hay có thời hạn? Nếu có, thời hạn là bao lâu?"
                    ),
                    clarification_options=[
                        "Hợp đồng không xác định thời hạn (báo trước ít nhất 45 ngày)",
                        "Hợp đồng xác định thời hạn 12 - 36 tháng (báo trước ít nhất 30 ngày)",
                        "Hợp đồng xác định thời hạn dưới 12 tháng (báo trước ít nhất 03 ngày làm việc)",
                        "Ngành nghề đặc thù (như tổ lái tàu bay, tiếp viên hàng không)",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=[],
                    reason="Notice period strictly depends on contract duration (Điều 35, 36 BLLĐ)",
                )

        # -------------------------------------------------------------
        # CATEGORY 8B: Resignation without Notice Grounds Missing (Điều 35k2 vs Điều 40 BLLĐ)
        # -------------------------------------------------------------
        is_quit_no_notice = any(k in q_lower for k in [
            "nghỉ ngang", "nghi ngang", "nghỉ việc không báo trước", "nghỉ không báo trước"
        ])
        has_exception_ground = any(k in q_lower for k in [
            "không được trả lương", "không trả đủ lương", "không trả lương", "chậm lương", "chậm trả lương",
            "trả lương chậm", "trả lương trễ", "trả lương muộn", "nợ lương",
            "ngược đãi", "đánh đập", "nhục mạ", "quấy rối", "mang thai", "ốm đau", "đủ tuổi", "lý do"
        ]) or bool(facts.get("resignation_ground"))
        if is_quit_no_notice and not has_exception_ground:
            return PremiseGateResult(
                is_sufficient=False,
                needs_clarification=True,
                category="RESIGNATION_WITHOUT_NOTICE_GROUNDS_MISSING",
                missing_facts=["resignation_ground"],
                clarification_question=(
                    "Bạn muốn nghỉ ngay vì lý do gì và công ty đã xử lý sự việc đó thế nào?"
                ),
                clarification_options=[
                    "Bị công ty chậm trả lương hoặc không trả đủ lương",
                    "Bị người sử dụng lao động ngược đãi, đánh đập, xúc phạm hoặc quấy rối",
                    "Do lý do cá nhân, muốn nghỉ ngay không báo trước",
                    "Lý do khác",
                ],
                forbidden_provisions=[],
                reason="Resignation without notice requires establishing whether statutory exemption grounds under Điều 35k2 apply vs illegal termination under Điều 40",
            )

        # -------------------------------------------------------------
        # CATEGORY 9: Severance Allowance Facts Missing (Điều 46 BLLĐ)
        # -------------------------------------------------------------
        is_severance_general = (
            any(k in q_lower for k in ["trợ cấp thôi việc", "tiền thôi việc"])
            and any(k in q_lower for k in ["có phải trả", "được hưởng không", "có được nhận không", "khi nào được", "điều kiện gì", "có được không", "phải trả không", "có phải trả tiền"])
        )
        if is_severance_general:
            has_duration = (
                any(k in q_lower for k in ["12 tháng", "1 năm", "2 năm", "3 năm", "6 tháng", "dưới 12 tháng"])
                or bool(facts.get("work_duration"))
            )
            has_ground = (
                any(k in q_lower for k in ["hết hạn", "thỏa thuận", "sa thải", "nghỉ hưu", "đơn phương"])
                or bool(facts.get("termination_ground"))
            )
            if not (has_duration and has_ground):
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="SEVERANCE_FACTS_MISSING",
                    missing_facts=["employment_duration", "termination_ground"],
                    clarification_question=(
                        "Bạn đã làm việc tại công ty bao lâu và hợp đồng chấm dứt vì lý do gì?"
                    ),
                    clarification_options=[
                        "Đã làm việc từ đủ 12 tháng trở lên, hết hạn HĐ hoặc thỏa thuận nghỉ",
                        "Làm việc dưới 12 tháng",
                        "Bị sa thải kỷ luật hoặc tự ý bỏ việc trái luật",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=[],
                    reason="Severance allowance under Điều 46 requires employment duration >= 12 months and valid termination ground",
                )

        # -------------------------------------------------------------
        # CATEGORY 11: Wave 2 Benefit Calculation Ambiguity (Phase 5H)
        # -------------------------------------------------------------
        # A. Maternity Calculation (Thai sản được bao nhiêu tiền?)
        is_calc_maternity = any(k in q_lower for k in ["thai sản được bao nhiêu", "tiền thai sản", "được bao nhiêu tiền thai sản", "tính tiền thai sản"])
        if is_calc_maternity:
            has_salary = bool(facts.get("avg_salary_6m")) or (any(k in q_lower for k in ["lương", "triệu", "đồng", "tháng"]) and any(c.isdigit() for c in q_lower))
            if not has_salary:
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="MATERNITY_CALCULATION_MISSING_PREMISE",
                    missing_facts=["avg_salary_6m", "qualifying_period"],
                    clarification_question=(
                        "Bạn nghỉ sinh từ tháng nào? Bạn đã tham gia BHXH vào những tháng nào và tiền lương làm căn cứ đóng từng tháng trước khi nghỉ là bao nhiêu?"
                    ),
                    clarification_options=[
                        "Đã đóng đủ từ 6 tháng trở lên trong 12 tháng trước sinh",
                        "Đóng dưới 6 tháng",
                        "Tôi chưa rõ mức lương bình quân đóng BHXH",
                    ],
                    forbidden_provisions=[],
                    reason="Maternity benefit calculation requires 6-month average salary and qualifying contribution period under Điều 58, 59 Luật BHXH",
                )

        # B. Sickness Calculation (Nghỉ ốm được bao nhiêu tiền?)
        is_calc_sickness = any(k in q_lower for k in ["nghỉ ốm được bao nhiêu", "tiền ốm đau", "ốm đau được bao nhiêu", "tính tiền ốm"])
        if is_calc_sickness:
            has_salary = bool(facts.get("preceding_salary")) or (any(k in q_lower for k in ["lương", "triệu", "đồng"]) and any(c.isdigit() for c in q_lower))
            has_days = bool(facts.get("sick_days")) or (any(k in q_lower for k in ["ngày", "hôm"]) and any(c.isdigit() for c in q_lower))
            if not (has_salary and has_days):
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="SICKNESS_CALCULATION_MISSING_PREMISE",
                    missing_facts=["preceding_salary", "sick_days"],
                    clarification_question=(
                        "Trước khi nghỉ ốm, bạn đóng BHXH theo mức lương nào? "
                        "Bạn có giấy chỉ định nghỉ trong khoảng thời gian nào và lịch làm việc của bạn ra sao?"
                    ),
                    clarification_options=[
                        "Đã có chỉ định nghỉ ốm và biết mức lương tháng liền kề",
                        "Nghỉ ốm không có giấy chứng nhận của bệnh viện",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=[],
                    reason="Sickness benefit calculation requires preceding salary and number of sick days under Điều 45 Luật BHXH",
                )

        # C. Lump-sum Social Insurance (Rút BHXH một lần được bao nhiêu tiền?)
        is_calc_lump_sum = any(k in q_lower for k in ["rút bhxh một lần được bao nhiêu", "bhxh một lần được bao nhiêu", "tính bhxh một lần", "tiền một lần được bao nhiêu"])
        if is_calc_lump_sum:
            has_salary = bool(facts.get("avg_salary")) or (any(k in q_lower for k in ["lương", "triệu", "đồng"]) and any(c.isdigit() for c in q_lower))
            has_years = bool(facts.get("years_insured")) or (any(k in q_lower for k in ["năm", "tháng"]) and any(c.isdigit() for c in q_lower))
            if not (has_salary and has_years):
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="LUMP_SUM_BHXH_MISSING_PREMISE",
                    missing_facts=["avg_salary", "years_insured"],
                    clarification_question=(
                        "Bạn đã đóng BHXH trong những giai đoạn nào, theo mức lương hoặc thu nhập bao nhiêu? Bạn muốn nhận BHXH một lần theo trường hợp nào?"
                    ),
                    clarification_options=[
                        "Toàn bộ thời gian đóng từ năm 2014 trở đi",
                        "Có cả thời gian đóng trước 2014 và sau 2014",
                        "Tôi không rõ mức lương bình quân đóng BHXH",
                    ],
                    forbidden_provisions=[],
                    reason="Lump sum social insurance calculation requires contribution duration breakdown and average salary under Điều 70 Luật BHXH",
                )

        # D. Workplace Accident Employer Compensation (Bồi thường tai nạn lao động)
        is_calc_accident = any(k in q_lower for k in ["bồi thường tai nạn bao nhiêu", "công ty bồi thường bao nhiêu", "tai nạn lao động được bao nhiêu tiền"])
        if is_calc_accident:
            has_salary = bool(facts.get("monthly_salary")) or (any(k in q_lower for k in ["lương", "triệu", "đồng"]) and any(c.isdigit() for c in q_lower))
            has_impairment = bool(facts.get("impairment_percent")) or ("%" in q_lower and any(c.isdigit() for c in q_lower))
            if not (has_salary and has_impairment):
                return PremiseGateResult(
                    is_sufficient=False,
                    needs_clarification=True,
                    category="ACCIDENT_COMPENSATION_MISSING_PREMISE",
                    missing_facts=["monthly_salary", "impairment_percent"],
                    clarification_question=(
                        "Hội đồng giám định y khoa xác định mức suy giảm khả năng lao động là bao nhiêu? "
                        "Tiền lương của bạn và kết luận điều tra về nguyên nhân tai nạn thế nào?"
                    ),
                    clarification_options=[
                        "Đã có kết quả giám định y khoa về tỷ lệ suy giảm %",
                        "Chưa đi giám định y khoa",
                        "Tai nạn hoàn toàn do lỗi của công ty hoặc không do lỗi của NLĐ",
                        "Tôi không rõ",
                    ],
                    forbidden_provisions=[],
                    reason="Workplace accident compensation calculation requires impairment percentage and contractual wage under Điều 38 Luật 84/2015",
                )

        # -------------------------------------------------------------
        # CATEGORY 10: Severance (Điều 46) Protection Gate
        # -------------------------------------------------------------
        forbidden_provisions = []
        is_explicit_severance = any(k in q_lower for k in ["trợ cấp thôi việc", "tiền thôi việc"])
        if not is_explicit_severance:
            # If user didn't explicitly ask for severance allowance, forbid anchoring to Điều 46
            forbidden_provisions.append("18/VBHN-VPQH#d46")
            forbidden_provisions.append("VBHN_18_2026#d46")

        # Sufficient factual grounding
        return PremiseGateResult(
            is_sufficient=True,
            needs_clarification=False,
            category="SUFFICIENT_PREMISE",
            forbidden_provisions=forbidden_provisions,
        )
