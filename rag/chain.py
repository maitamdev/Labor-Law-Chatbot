# -*- coding: utf-8 -*-
"""
VietLabor AI - Deterministic RAG Chain (Phase 5D)
Orchestrates the grounded legal question-answering workflow:
1. Input question normalization (Unicode NFC, whitespace, safe punctuation).
2. Short-term conversational context resolution (anaphora, contract terms, active facts).
3. Deterministic query routing (Actor-aware, Legal intent, Exact reference vs Hybrid).
4. Multi-issue decomposition for compound questions (IssueDecomposer).
5. Vocabulary divergence expansion (QueryExpander).
6. Multi-issue parallel/independent Hybrid retrieval.
7. Compact statutory context construction with temporary Evidence IDs ([E1], [E2], ...).
8. Local Qwen inference via Ollama (localhost:11434).
9. Structured JSON parsing into LegalAnswer with findings and evidence_ids.
10. Deterministic mapping to canonical chunk IDs via EvidenceMapper.
11. Rigorous citation validation and canonical metadata citation rendering.

STRICTLY DETERMINISTIC WORKFLOW. ZERO AGENTS / ZERO MULTI-AGENT / ZERO LANGGRAPH.
"""
from __future__ import annotations

import logging
import re
import time
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

from httpx import ReadError, RemoteProtocolError, TransportError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from ollama import ResponseError
from requests.exceptions import RequestException

from config.settings import (
    CAN_THO_OFFICIAL_GROUNDING,
    LLM_FOLLOWUP_REWRITE,
    RAG_MAX_CONTEXT_CHARS,
    RAG_MAX_CONTEXT_CHUNKS,
)
from models.local_llm import LocalLLMManager
from rag.answer_claims import without_issue_labels
from rag.answer_presentation import present_answer, requests_verbatim
from rag.answer_quality import (
    OVERVIEW_EXPLANATION_INSTRUCTION,
    complete_joint_entitlement,
    complete_listed_condition,
    complete_rate_basis,
    grounded_overview,
    needs_overview_expansion,
    overview_evidence_is_complete,
    prior_completion,
    scoped_exclusion,
    scoped_statutory_alternative,
)
from rag.bm25_retriever import BM25Retriever
from rag.calculation_inputs import has_regional_minimum_wage_phrase
from rag.calculation_inputs import hourly_salary as calc_hourly_salary
from rag.calculation_inputs import overtime_hours as calc_overtime_hours
from rag.calculation_inputs import parse_salary as calc_parse_salary
from rag.cantho_official_grounding import try_cantho_official_grounding
from rag.case_analyzer import CaseAnalysisResult, CaseAnalyzer
from rag.context_builder import ContextBuilder, FormattedContext
from rag.conversational import SmalltalkReply, detect_smalltalk, fold_vietnamese
from rag.evidence_completeness import EvidenceCompletenessGate, EvidenceCompletenessResult
from rag.evidence_mapper import matches_document_reference
from rag.evidence_selector import EvidenceSelectionResult, EvidenceSelector
from rag.followup_rewriter import FollowupRewriter, looks_like_followup
from rag.foreign_worker_multisite import MULTISITE_EVIDENCE_IDS, is_multisite_filing_question
from rag.foreign_worker_multisite import grounded_answer as grounded_multisite_answer
from rag.hybrid_graph_retriever import HybridGraphRetriever
from rag.hybrid_retriever import HybridRetriever, fuse_issue_rankings, retrieve_for_issue
from rag.issue_decomposer import IssueDecomposer
from rag.leave_ledger import LeaveLedger, leave_balance, read_ledger
from rag.legal_calculator import BenefitCalculator, CalculationResult
from rag.legal_issue_parser import LegalIssue, LegalIssueParser
from rag.legal_time import merge_clarification
from rag.material_premise_gate import MaterialPremiseGate, PremiseGateResult
from rag.output_validator import LegalAnswer, LegalFinding, OutputValidator, ValidatedResponse, format_answer_markdown
from rag.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.qa_anchor import QuestionLawAnchorIndex
from rag.query_expander import QueryExpander
from rag.query_processor import (
    contrasting_job_assignments,
    employee_initiates_exit,
    normalize_colloquial_vietnamese,
    normalize_query,
    without_administrative_preamble,
)
from rag.query_rewriter import AdaptiveQueryRewriter, RelevanceGrader
from rag.query_router import QueryRouter, RouteDecision
from rag.retirement_age import AGE_EVIDENCE_IDS
from rag.retirement_age import grounded_answer as grounded_retirement_age_answer
from rag.retirement_age import request_details as retirement_age_request
from rag.service_contract_vs_labor_contract import (
    SERVICE_CONTRACT_EVIDENCE_IDS,
    grounded_de_facto_labor_contract_answer,
    is_de_facto_labor_contract_evidence_query,
)
from rag.statutory_constraints import P_RESTORE_CONTRACTED_JOB, ConstraintPlan, StatutoryConstraintEngine
from rag.statutory_lookup import (
    complete_source_guide,
    complete_topic_context,
    full_cited_provisions,
    lookup_topic,
    primary_coverage_ids,
    verbatim_provisions,
)
from rag.streaming import (
    extract_partial_json_string as extract_partial_json_string,  # compatibility utility; never emits drafts
)
from rag.voluntary_insurance_support import (
    SUPPORT_EVIDENCE_IDS,
    asks_support_rates,
    support_and_birth,
    support_duration_topic,
    voluntary_payment_options,
)
from rag.voluntary_insurance_support import grounded_answer as grounded_support_answer
from rag.workplace_lockout import (
    LOCKOUT_EVIDENCE_IDS,
    grounded_workplace_lockout_answer,
    standalone_lockout_rule_request,
)

logger = logging.getLogger(__name__)

# Callback types used by the UI for real-time feedback.
StageCallback = Callable[[str, str], None]   # (stage_key, human_label)
TokenCallback = Callable[[str], None]        # full draft answer so far


def _read_model_answer(llm: Any, messages: list, stream: bool) -> str:
    """Restart one interrupted local read. Never emit or reuse a partial answer."""
    def read() -> str:
        if (stream or isinstance(llm, ChatOllama)) and hasattr(llm, "stream"):
            chunks = (getattr(chunk, "content", chunk) for chunk in llm.stream(messages))
            return "".join(str(piece) for piece in chunks if piece)
        reply = llm.invoke(messages)
        return str(getattr(reply, "content", reply))

    try:
        return read()
    except ResponseError as exc:
        if exc.status_code not in (502, 503):
            raise
        logger.warning("Retrying temporary local model HTTP %s", exc.status_code)
        return read()
    except (ReadError, RemoteProtocolError) as exc:
        logger.warning("Retrying interrupted local model response: %s", type(exc).__name__)
        return read()


def _safe_emit(callback: Optional[Callable[..., None]], *args: Any) -> None:
    """UI callbacks must never break the legal pipeline."""
    if callback is None:
        return
    try:
        callback(*args)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("UI callback failed: %s", exc)


@dataclass
class Turn:
    """A single conversational turn."""
    user_query: str
    assistant_response: str
    facts: Dict[str, Any] = field(default_factory=dict)


from rag.retrieval_hints import DOMAIN_PRIMARY_DOCS, EVIDENCE_ROLE_RETRIEVAL_HINTS  # noqa: E402,F401


def _check_followup(
    query: str,
    has_history: bool,
    pending_clarification: bool = False,
) -> bool:
    """Calls looks_like_followup with pending_clarification, falling back safely."""
    try:
        return looks_like_followup(
            query,
            has_history,
            pending_clarification=pending_clarification,
        )
    except TypeError:
        if not has_history:
            return False
        return looks_like_followup(query, has_history) or pending_clarification


class ConversationMemory:
    """Short-term conversational state tracker with statutory premise extraction and state refinement."""

    def __init__(self, max_turns: int = 3):
        self.max_turns = max_turns
        self.history: List[Turn] = []
        self.accumulated_facts: Dict[str, Any] = {}
        self.inferred_states: Dict[str, str] = {}
        self.pending_clarification: bool = False
        self.pending_question: Optional[str] = None
        self.leave_ledger: LeaveLedger | None = None

    def add_turn(
        self,
        user_query: str,
        assistant_response: str,
        needs_clarification: Optional[bool] = None,
        *,
        pending_part: Optional[str] = None,
    ) -> None:
        """Stores a turn and extracts active statutory facts, overriding prior inferences."""
        fact_query = pending_part or user_query
        self.leave_ledger = read_ledger(fact_query, None if pending_part else self.leave_ledger)
        extracted = self._extract_facts(fact_query)
        if pending_part:
            self.accumulated_facts = extracted.copy()
        else:
            self.accumulated_facts.update(extracted)
        if needs_clarification is None:
            resp_low = (assistant_response or "").lower()
            is_clarify = bool(
                assistant_response
                and "CĂN CỨ PHÁP LÝ" not in assistant_response
                and any(
                    cue in resp_low
                    for cue in (
                        "vui lòng cho biết",
                        "vui lòng cung cấp",
                        "vui lòng xác nhận",
                        "để tính chính xác",
                        "để xác định chính xác",
                        "cần làm rõ thêm",
                        "bạn đang thử việc ở vị trí",
                        "loại hợp đồng đang áp dụng",
                    )
                )
            )
        else:
            is_clarify = bool(needs_clarification)

        if is_clarify:
            if pending_part:
                self.pending_question = pending_part
            elif (self.pending_question and _check_followup(user_query, True, self.pending_clarification)
                    and not self._is_unrelated_new_question(user_query)):
                self.pending_question = merge_clarification(self.pending_question, user_query.strip())
            else:
                # A clarification about a new case starts with that case's facts.
                # Otherwise an older contract or resignation enters the next answer.
                if self.history and (
                    self._is_unrelated_new_question(user_query)
                    or not _check_followup(user_query, True, self.pending_clarification)
                ):
                    self.accumulated_facts = extracted.copy()
                self.pending_question = user_query.strip()
            self.pending_clarification = True
        else:
            self.pending_clarification = False
            self.pending_question = None

        turn = Turn(user_query=user_query, assistant_response=assistant_response, facts=extracted)
        self.history.append(turn)
        if len(self.history) > self.max_turns:
            self.history.pop(0)

    def _extract_facts(self, text: str) -> Dict[str, Any]:
        """Extracts factual premises relevant to labor statutes and relationship states."""
        facts: Dict[str, Any] = {}
        t = text.lower()

        # Contract duration / type (only when referring to employment contract, not probation duration).
        # Strip negated durations first (e.g. 'chứ không phải 24 tháng' in S099 Turn 2).
        t_non_neg = re.sub(
            r"(?:chứ\s+)?không\s+phải\s+(?:là\s+)?(?:hợp\s+đồng\s+(?:lao\s+động\s+)?(?:xác\s+định\s+thời\s+hạn\s+)?)?(?:dưới\s*)?\d+\s*(?:năm|tháng)",
            " ",
            t,
        )
        m_contract = re.search(r"(dưới\s*)?(\d+)\s*(năm|tháng)", t_non_neg)
        if m_contract and ("hợp đồng" in t or "hđ" in t or "ký" in t or "nghỉ việc" in t or "thời hạn" in t) and "thử việc" not in t:
            prefix = "dưới " if m_contract.group(1) else ""
            facts["contract_term"] = f"{prefix}{m_contract.group(2)} {m_contract.group(3)}"
        if "không xác định thời hạn" in t or "vô thời hạn" in t:
            facts["contract_term"] = "không xác định thời hạn"
            self.accumulated_facts.pop("contract_term_type", None)
            self.accumulated_facts.pop("contract_term", None)
        elif "xác định thời hạn" in t and "không" not in t:
            facts["contract_term_type"] = "xác định thời hạn"

        # Numeric wage & overtime facts (kept typed as float for BenefitCalculator compatibility)
        h_sal = calc_hourly_salary(text)
        if h_sal is not None:
            facts["hourly_salary"] = h_sal
        elif re.search(r"\b(?:mỗi|/|1|một|theo|hàng|hằng)\s*tháng\b|\blương\s+tháng\b", t):
            m_sal = calc_parse_salary(text)
            if m_sal is not None:
                facts["monthly_salary"] = m_sal

        ot_hrs = calc_overtime_hours(text)
        if ot_hrs is not None:
            facts["overtime_hours"] = ot_hrs

        if re.search(r"ngày\s+nghỉ\s+h[ằà]ng\s+tuần", t):
            m_wday = re.search(
                r"(?:ngày\s+nghỉ\s+h[ằà]ng\s+tuần\s+(?:là|vào)\s+)(chủ\s+nhật|thứ\s+[a-z0-9à-ỹ]+)",
                t,
            )
            facts["weekly_rest_day"] = m_wday.group(1) if m_wday else "ngày nghỉ hằng tuần"

        # Topic identification
        if "thử việc" in t or "làm thử" in t:
            facts["topic"] = "thử việc"
            facts["relationship_type"] = "PROBATION"
            facts["probation_status"] = "IN_PROBATION"
            if any(k in t for k in ["thực ra là thử việc", "công ty bảo thử việc", "thử việc trước khi ký"]):
                facts["probation_clarified"] = "thử việc trước khi ký hợp đồng"
                # Explicit probation overrides prior internship assumptions
                if "school_program" in self.accumulated_facts:
                    del self.accumulated_facts["school_program"]
                if "de_facto_employee" in self.accumulated_facts:
                    del self.accumulated_facts["de_facto_employee"]

        if any(k in t for k in ["sổ bảo hiểm", "trả sổ", "chốt sổ"]):
            facts["topic"] = "trả sổ bảo hiểm khi chấm dứt hợp đồng"
            facts["action"] = "chấm dứt hợp đồng"
        elif (
            "nghỉ việc" in t.replace("nghỉ việc riêng", "")
            or "thôi việc" in t
            or "đơn phương" in t
            or "nghỉ vì có việc mới" in t
            or "xin nghỉ" in t
        ):
            facts["action"] = "chấm dứt hợp đồng"
        if has_regional_minimum_wage_phrase(t):
            facts["topic"] = "mức lương tối thiểu"
            facts["min_wage_unit"] = "giờ" if ("tối thiểu giờ" in t or "theo giờ" in t) else "tháng"
            m_mw_time = re.search(r"(?:tháng\s+\d{1,2}\s*/\s*\d{4}|\bnăm\s+20\d{2}\b)", t)
            if m_mw_time:
                facts["min_wage_time"] = m_mw_time.group(0)
        elif "lương" in t or "chậm lương" in t:
            facts["topic"] = "tiền lương"
        if "làm thêm" in t or "tăng ca" in t:
            facts["topic"] = "làm thêm giờ"

        # A personal diploma or the employer's title is not a job requirement.
        from rag.probation_facts import TIER_LABELS, probation_job_tier
        job_tier = probation_job_tier(text)
        if job_tier:
            facts["qualification"] = TIER_LABELS[job_tier]

        # Special occupation
        if any(k in t for k in ["tổ lái", "tàu bay", "phi công", "tiếp viên hàng không", "thuyền viên"]):
            facts["special_occupation"] = "ngành nghề đặc thù"

        # Factual relationship classification (Phase 5F)
        if any(k in t for k in ["chương trình của trường", "giấy giới thiệu", "thỏa thuận thực tập", "nhà trường", "đồ án"]):
            facts["relationship_type"] = "INTERNSHIP"
            facts["internship_type"] = "SCHOOL_PROGRAM"
            facts["school_program"] = "chương trình nhà trường có giấy giới thiệu"
            facts["topic"] = "thực tập"
            if "de_facto_employee" in self.accumulated_facts:
                del self.accumulated_facts["de_facto_employee"]

        if any(k in t for k in [
            "công ty tự tuyển", "như nhân viên", "8 tiếng", "8 giờ", "chấm công",
            "giao việc như nhân viên", "quản lý trực tiếp", "kpi", "làm việc cố định"
        ]):
            facts["relationship_type"] = "EMPLOYMENT"
            facts["employment_status"] = "ACTUAL_EMPLOYEE"
            facts["de_facto_employee"] = "làm việc như nhân viên có chấm công quản lý"
            facts["topic"] = "quan hệ lao động thực tế"
            if "school_program" in self.accumulated_facts:
                del self.accumulated_facts["school_program"]

        return facts

    def _is_unrelated_new_question(self, current_query: str) -> bool:
        """Detects when a turn after pending_clarification switches to a brand-new standalone question."""
        if not self.pending_question:
            return False
        q_low = current_query.strip().lower()
        prev_low = self.pending_question.lower()
        if any(q_low.startswith(p) for p in ("câu hỏi khác", "hỏi câu khác", "chuyển sang", "vấn đề khác")):
            return True
        new_topic_cues = (
            "kết hôn", "thai sản", "sinh con", "lương hưu", "tuổi nghỉ hưu",
            "giấy phép lao động", "nước ngoài", "đình công", "công đoàn",
        )
        if "?" in q_low and any(cue in q_low and cue not in prev_low for cue in new_topic_cues):
            return True
        return False

    def resolve_context(self, current_query: str) -> str:
        """Resolves follow-up queries by appending active conversational facts if needed."""
        norm_q = current_query.strip()
        if not self.history:
            return norm_q

        # Complete new questions do not inherit the preceding legal topic.
        if not _check_followup(norm_q, True, pending_clarification=self.pending_clarification):
            return norm_q

        from rag.query_router import is_out_of_scope_query
        if is_out_of_scope_query(norm_q, has_history=True):
            return norm_q

        if self.pending_clarification and self._is_unrelated_new_question(norm_q):
            return norm_q

        supplements: List[str] = []
        q_lower = norm_q.lower()

        # Merge facts from previous turns and current query
        current_facts = self._extract_facts(current_query)
        effective_facts = {**self.accumulated_facts, **current_facts}

        # Merge pending clarification question when user supplies follow-up facts (e.g., S091 Turn 2)
        base_q = norm_q
        if (
            self.pending_clarification
            and self.pending_question
            and self.pending_question.lower() not in q_lower
        ):
            base_q = merge_clarification(self.pending_question, norm_q)
            q_lower = base_q.lower()

        # Retain regional minimum wage topic/timeframe across region follow-ups (e.g., S093 Turn 2)
        if (
            effective_facts.get("topic") == "mức lương tối thiểu"
            and "lương tối thiểu" not in q_lower
            and re.search(r"\bvùng\s*(?:i{1,3}|iv|[1-4])\b", q_lower)
        ):
            mw_unit = str(effective_facts.get("min_wage_unit") or "tháng")
            mw_time = str(effective_facts.get("min_wage_time") or "").strip()
            mw_supp = f"mức lương tối thiểu {mw_unit}" + (f" {mw_time}" if mw_time else "")
            supplements.append(mw_supp)

        # Retain hourly salary / overtime context across multi-turn OT calculation follow-ups (e.g., S092 Turn 2)
        if (
            effective_facts.get("hourly_salary") is not None
            and "hourly_salary" not in current_facts
            and ("làm thêm" in q_lower or "tăng ca" in q_lower or effective_facts.get("topic") == "làm thêm giờ")
            and not any(cap_kw in q_lower for cap_kw in ("tối đa bao nhiêu giờ", "giới hạn giờ làm thêm"))
        ):
            h_int = int(round(float(effective_facts["hourly_salary"])))
            h_fmt = f"{h_int:,}".replace(",", ".")
            supplements.append(f"lương {h_fmt} đồng/giờ, tính tiền làm thêm giờ")

        # If previous turn established school internship
        if effective_facts.get("relationship_type") == "INTERNSHIP" and effective_facts.get("school_program"):
            if "thực tập" not in q_lower:
                supplements.append("thực tập sinh theo chương trình nhà trường tiền lương phụ cấp")

        # If previous turn established de facto employment
        elif effective_facts.get("relationship_type") == "EMPLOYMENT" and effective_facts.get("de_facto_employee"):
            if "quan hệ lao động" not in q_lower and "điều 13" not in q_lower:
                supplements.append("quan hệ lao động thực tế Điều 13 Khoản 1 BLLĐ tiền lương nhân viên")

        # If previous turn was about probation and user provides position/qualification
        elif effective_facts.get("topic") == "thử việc" or effective_facts.get("relationship_type") == "PROBATION":
            if "thử việc" not in q_lower:
                if effective_facts.get("payment_issue") or any("lương" in t.user_query.lower() for t in self.history):
                    supplements.append("thời gian thử việc tiền lương thử việc Điều 25 Điều 26 BLLĐ")
                else:
                    supplements.append("thời gian thử việc Điều 25 BLLĐ")
            if self.pending_clarification and current_facts.get("qualification") and len(norm_q.split()) <= 6:
                supplements.append(f"công việc yêu cầu trình độ {current_facts['qualification']}")
            elif "qualification" in effective_facts and str(effective_facts["qualification"]) not in q_lower:
                supplements.append(str(effective_facts["qualification"]))

        # If previous turn was about contract termination and user provides contract term or occupation
        if any(k in q_lower for k in ["sổ bảo hiểm", "trả sổ", "chốt sổ"]):
            supplements.append("thời hạn trả lại sổ bảo hiểm xã hội khi chấm dứt hợp đồng Điều 48 Khoản 1 Khoản 3")
        elif effective_facts.get("action") == "chấm dứt hợp đồng":
            if "nghỉ việc" not in q_lower and "chấm dứt" not in q_lower and not any(k in q_lower for k in ["sổ", "bảo hiểm", "lương"]):
                supplements.append("thời hạn báo trước khi nghỉ việc")
            if "contract_term" in effective_facts and "hợp đồng" not in q_lower:
                supplements.append(f"hợp đồng {effective_facts['contract_term']}")
            if effective_facts.get("special_occupation") and "đặc thù" not in q_lower:
                supplements.append("ngành nghề công việc đặc thù tổ lái tàu bay")

        if supplements:
            return f"{base_q} ({', '.join(supplements)})"
        return base_q

    def has_clarification_facts(self, extra_facts: Optional[Dict[str, Any]] = None) -> bool:
        """Checks whether the user has already provided specific facts resolving ambiguity."""
        merged = {**self.accumulated_facts, **(extra_facts or {})}
        return bool(
            merged.get("qualification")
            or merged.get("contract_term")
            or merged.get("contract_term_type")
            or merged.get("school_program")
            or merged.get("de_facto_employee")
            or merged.get("probation_clarified")
        )

    # Human-readable labels for facts that stay relevant for the whole
    # consultation. Internal routing codes (relationship_type, ...) are omitted.
    FACT_LABELS: Dict[str, str] = {
        "contract_term": "Thời hạn hợp đồng",
        "contract_term_type": "Loại hợp đồng",
        "qualification": "Trình độ / chức danh",
        "special_occupation": "Ngành nghề",
        "school_program": "Thực tập",
        "de_facto_employee": "Quan hệ thực tế",
        "probation_clarified": "Thử việc",
        "hourly_salary": "Tiền lương theo giờ",
        "monthly_salary": "Tiền lương tháng",
        "overtime_hours": "Số giờ làm thêm",
        "weekly_rest_day": "Ngày nghỉ hằng tuần",
    }

    def get_fact_summary(self) -> str:
        """Lists persistent user facts, including those from turns no longer in history."""
        lines: List[str] = []
        for key, label in self.FACT_LABELS.items():
            val = self.accumulated_facts.get(key)
            if not val:
                continue
            if key == "hourly_salary" and isinstance(val, (int, float)):
                lines.append(f"- {label}: {int(round(float(val))):,}".replace(",", ".") + " đồng/giờ")
            elif key == "monthly_salary" and isinstance(val, (int, float)):
                lines.append(f"- {label}: {int(round(float(val))):,}".replace(",", ".") + " đồng/tháng")
            elif key == "overtime_hours" and isinstance(val, (int, float)):
                lines.append(f"- {label}: {float(val):g} giờ")
            else:
                lines.append(f"- {label}: {val}")
        return "\n".join(lines)

    def get_history_summary(self) -> str:
        """Formats recent history plus persistent facts for LLM prompt context."""
        if not self.history:
            return "Không có lịch sử trước đó."
        lines = []
        facts = self.get_fact_summary()
        if facts:
            lines.append("Tình tiết người dùng đã cung cấp (áp dụng cho cả cuộc tư vấn):")
            lines.append(facts)
        for i, turn in enumerate(self.history, start=1):
            lines.append(f"Lượt {i}:")
            lines.append(f"  Người dùng: {turn.user_query}")
            short_resp = turn.assistant_response[:200] + "..." if len(turn.assistant_response) > 200 else turn.assistant_response
            lines.append(f"  VietLabor AI: {short_resp}")
        return "\n".join(lines)

    def clear(self):
        """Clears conversation state."""
        self.history.clear()
        self.accumulated_facts.clear()
        self.inferred_states.clear()
        self.pending_clarification = False
        self.pending_question = None
        self.leave_ledger = None


@dataclass
class ChainExecutionResult:
    """Comprehensive result object holding answer, provenance, and diagnostic metrics."""
    query: str
    normalized_query: str
    resolved_query: str
    route_decision: RouteDecision
    retrieval_method: str
    retrieved_chunks: List[Dict[str, Any]]
    formatted_context: FormattedContext
    raw_llm_output: str
    validated_response: ValidatedResponse
    retrieval_latency_ms: float
    llm_latency_ms: float
    total_latency_ms: float
    selection_latency_ms: float = 0.0
    locked_chunk_ids: List[str] = field(default_factory=list)
    case_analysis: Optional[CaseAnalysisResult] = None
    evidence_completeness: Optional[EvidenceCompletenessResult] = None
    suggestions: List[str] = field(default_factory=list)
    graph_expanded_chunk_ids: List[str] = field(default_factory=list)
    # Standalone question produced by the LLM follow-up rewriter (None if unused).
    followup_rewrite: Optional[str] = None

    @property
    def is_smalltalk(self) -> bool:
        return self.route_decision.strategy == "smalltalk"

    @property
    def answer(self) -> str:
        return self.validated_response.final_answer

    @property
    def cited_chunk_ids(self) -> List[str]:
        return self.validated_response.cited_chunk_ids


def _substantive_first(chunks: list[dict]) -> list[dict]:
    """Keep relevance order across laws and implementing decrees, then append sanctions."""
    priorities = {"ND_283_2026": 1, "ND_12_2022": 2}
    return sorted(chunks, key=lambda c: priorities.get((c.get("metadata") or c).get("doc_id") or "", 0))


def _domestic_worker_provision(chunk: dict) -> bool:
    meta = chunk.get("metadata") or chunk
    doc = meta.get("doc_id")
    article = str(meta.get("article_number"))
    return (doc == "VBHN_18_2026" and article in {"161", "162", "163", "164", "165"}) or (
        doc == "ND_145_2020" and article == "89"
    )


class VietLaborRAGChain:
    """Deterministic LangChain-based RAG pipeline for VietLabor AI (Phase 5E)."""

    def __init__(
        self,
        hybrid_retriever: Optional[HybridRetriever] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        llm_manager: Optional[LocalLLMManager] = None,
        top_k: int = 20,
        max_context_chars: int = RAG_MAX_CONTEXT_CHARS,
        max_chunks: int = RAG_MAX_CONTEXT_CHUNKS,
        max_per_issue_blocks: int = 4,
        index_version: str = "v3",
    ):
        self.top_k = top_k
        self.index_version = index_version
        self.router = QueryRouter()
        self.decomposer = IssueDecomposer()
        self.issue_parser = LegalIssueParser(router=self.router)
        self.evidence_selector = EvidenceSelector()
        self.case_analyzer = CaseAnalyzer()
        self.evidence_gate = EvidenceCompletenessGate()
        self.expander = QueryExpander()
        self.validator = OutputValidator()
        self.memory = ConversationMemory(max_turns=3)
        self.premise_gate = MaterialPremiseGate()
        # Generic statutory constraints (protections, preconditions, exclusive regimes).
        self.constraint_engine = StatutoryConstraintEngine()

        # Initialize or reuse retrievers
        # Default retriever is the Hybrid GraphRAG engine (BM25 + Dense + Neo4j).
        # When Neo4j is disabled/offline it returns exactly the BM25+Dense RRF
        # result, so behaviour degrades gracefully.
        if hybrid_retriever is not None:
            self.hybrid_retriever = hybrid_retriever
            self.bm25_retriever = hybrid_retriever.bm25_retriever
        elif bm25_retriever is not None:
            self.bm25_retriever = bm25_retriever
            self.hybrid_retriever = HybridGraphRetriever(
                bm25_retriever=bm25_retriever,
                index_version=index_version,
            )
        else:
            self.hybrid_retriever = HybridGraphRetriever(index_version=index_version)
            self.bm25_retriever = self.hybrid_retriever.bm25_retriever

        corpus_path = getattr(self.bm25_retriever, "corpus_path", None)
        self.context_builder = ContextBuilder(
            max_context_chars=max_context_chars,
            max_chunks=max_chunks,
            max_per_issue_blocks=max_per_issue_blocks,
            corpus_path=str(corpus_path) if corpus_path is not None else None,
        )
        self.qa_anchor_index = QuestionLawAnchorIndex(corpus_path=Path(self.context_builder.corpus_path))

        # Local LLM manager
        self.llm_manager = llm_manager or LocalLLMManager()

        # Self-reflective relevance grading and adaptive query rewriter
        self.grader = RelevanceGrader()
        self.query_rewriter = AdaptiveQueryRewriter(llm_manager=self.llm_manager)
        # Conversational follow-up rewriter ("Còn vùng III thì sao?" -> standalone).
        self.followup_rewriter = FollowupRewriter(
            llm_manager=self.llm_manager, enabled=LLM_FOLLOWUP_REWRITE,
        )

    @staticmethod
    def _answer_body(final_answer: str) -> str:
        """Answer text without the generated 'CĂN CỨ PHÁP LÝ' citation footer."""
        return re.split(r"\n\s*CĂN CỨ PHÁP LÝ\s*:", final_answer or "", maxsplit=1)[0]

    @classmethod
    def _constraint_claims(cls, response: ValidatedResponse) -> str:
        """Audit conclusions without treating rendered issue labels as claims.

        A finding's issue can quote the user's false premise. Strip only the
        exact metadata label inserted by our renderer; keep the conclusion and
        all prose, including an actual contradictory assertion in the answer.
        """
        return without_issue_labels(cls._answer_body(response.final_answer),
                                    (finding.issue for finding in response.legal_findings))

    def _retain_verified_issues(self, response, issues, owned_chunks, context, plan, case_analysis=None) -> bool:
        """Rebuild a partial answer only from independently verified, owned findings."""
        if (len(issues) < 2 or not response.unresolved_issue_ids or response.abstain
                or response.phantom_citations or response.rejected_chunk_ids):
            return False
        findings = []
        cited = []
        missing = []
        for issue in issues:
            owner = issue.issue_id
            owned = {c.get("chunk_id") for c in owned_chunks.get(owner, [])}
            candidates = [f for f in response.legal_findings if f.issue_id == owner]
            if (owner not in response.unresolved_issue_ids and candidates and all(
                f.grounding_status == "grounded" and f.finding.strip() and f.supporting_chunk_ids
                and set(f.supporting_chunk_ids) <= owned & context.available_chunk_ids for f in candidates
            )):
                findings.extend(candidates)
                for finding in candidates:
                    cited.extend(finding.supporting_chunk_ids)
            else:
                missing.append(owner)
                detail = case_analysis.question_for_missing_facts(owner) if case_analysis else ""
                findings.append(LegalFinding(issue_id=owner, issue=issue.raw_issue_text,
                    finding=detail or "Với yêu cầu này, cần đối chiếu quy định áp dụng tại thời điểm xảy ra sự việc trước khi kết luận.",
                    grounding_status="insufficient"))
        if not cited or not missing:
            return False
        verified_text = "\n\n".join(f.finding for f in findings if f.grounding_status == "grounded")
        evidence_ids = {b.chunk_id: b.evidence_id for b in context.evidence_blocks if b.chunk_id in cited}
        if self.constraint_engine.audit(plan, verified_text, evidence_ids):
            return False
        response.final_answer = self.validator.synthesize_answer_from_findings(findings)
        response.raw_answer = response.final_answer
        response.legal_findings = findings
        response.cited_chunk_ids = list(dict.fromkeys(cited))
        response.formatted_citations = context.evidence_mapper.format_citations_from_metadata(
            [context.chunk_metadata_registry[cid] for cid in response.cited_chunk_ids])
        response.unresolved_issue_ids = missing
        response.evidence_coverage.update(complete_issue_count=len(issues)-len(missing), total_issue_count=len(issues))
        return True

    def _resolve_followup(self, colloquial_q: str, on_stage: Optional[StageCallback] = None) -> tuple[str, Optional[str]]:
        """Returns (resolved_query, llm_standalone_or_None).

        The LLM rewrite (if any) replaces the user's wording, while the
        rule-based statutory hints from ConversationMemory are still appended
        so existing fact-driven retrieval boosts keep working.
        """
        regex_resolved = self.memory.resolve_context(colloquial_q)
        if not self.memory.history:
            return regex_resolved, None
        # Deterministic clarification merge: preserve original pending question verbatim
        if (
            self.memory.pending_clarification
            and self.memory.pending_question
            and regex_resolved != colloquial_q.strip()
        ):
            return regex_resolved, regex_resolved
        rewrite = None
        try:
            if self.followup_rewriter.enabled and _check_followup(
                colloquial_q, True, pending_clarification=self.memory.pending_clarification
            ):
                _safe_emit(on_stage, "analyze", "Đang hiểu câu hỏi nối tiếp từ ngữ cảnh trước…")
                rewrite = self.followup_rewriter.rewrite(colloquial_q, self.memory.history)
        except Exception as exc:  # never let an auxiliary step break the turn
            logger.warning("Follow-up rewriter failed: %s", exc)
            rewrite = None
        if rewrite is None:
            return regex_resolved, None
        suffix = regex_resolved[len(colloquial_q.strip()):] if regex_resolved.startswith(colloquial_q.strip()) else ""
        return f"{rewrite.standalone}{suffix}", rewrite.standalone

    def _statutory_lookup(self, question: str, norm_q: str, route: RouteDecision,
                         update_memory: bool, t0: float, on_token: Optional[TokenCallback],
                         *, absence_month: str = "", separate_questions: Sequence[str] = ()) -> Optional[ChainExecutionResult]:
        original_question = question
        question = without_administrative_preamble(question)
        from rag.absence_discipline import absence_discipline_topics, absence_followup
        from rag.discipline_rules import disciplinary_rule
        from rag.employee_questions import employee_followup, employee_question, family_leave_topic, late_pay_questions
        from rag.foreign_worker_multisite import permit_time_limit
        from rag.internal_rules import workplace_rules_topic
        from rag.labor_disputes import proof_in_employment_litigation
        from rag.maternity_duration import (
            family_benefit_period,
            maternal_contribution_condition,
            maternity_daily_formula,
            maternity_total,
            pregnancy_medical_leave,
            reference_level_lookup,
        )
        from rag.overtime_rates import overtime_lookup
        from rag.penalty_common import commencement_topic
        from rag.query_router import asks_unspecified_days_off
        from rag.retirement_context import (
            earlier_retirement_topic,
            pension_deduction_rule,
            retirement_lump_sum,
            retirement_timing_topic,
        )
        from rag.service_contract_vs_labor_contract import employment_nature_topic, school_internship_contract
        from rag.shift_rest import shift_rest_topics
        from rag.statutory_lookup import (
            LABOR,
            UNSPECIFIED_DAYS_OFF,
            LookupTopic,
            current_benefit_request,
            defined_statutory_expression,
            independent_overviews,
            named_article_overview,
            pension_contribution_period,
            probation_wage_floor,
            protected_discipline_topic,
            reassignment_notice_followup,
            reassignment_resignation_topic,
            retirement_schedule_topic,
            settlement_deadline,
            stated_statutory_duration,
            statutory_choice,
        )
        from rag.statutory_reference import reference_in_fact_check
        from rag.workplace_provisions import workplace_provision
        if route.intent == "termination_entitlements":
            from rag.contract_ending import TERMINATION_ENTITLEMENTS

            answer = self._complete_provision_answer(original_question, norm_q, route, update_memory,
                                                     t0, on_token, TERMINATION_ENTITLEMENTS)
            if answer is not None:
                return answer
            return self._handle_validity_gap(original_question, route,
                "Kho văn bản hiện tại chưa đủ căn cứ để đối chiếu toàn bộ quyền lợi khi nghỉ việc. "
                "Bạn muốn tra riêng tiền lương, trợ cấp hay thủ tục bảo hiểm?",
                update_memory=update_memory)
        checked = reference_in_fact_check(question)
        if checked:
            if separate_questions:
                return self._answer_separate_questions(original_question, norm_q, route, update_memory,
                                                       t0, on_token, separate_questions)
            rows = (self.context_builder._corpus_cache or {}).get("by_article", {}).get(
                (checked.doc_id, checked.article), [])
            if not any(row["chunk_id"] == checked.chunk_id or row["chunk_id"].startswith(checked.chunk_id + "-") for row in rows):
                missing = "Viện dẫn bạn nêu không khớp với điều khoản trong kho luật hiện có."
                wording = fold_vietnamese(question)
                if checked.doc_id == LABOR and str(checked.article) == "115":
                    family = family_leave_topic(wording)
                    if family:
                        verified = self._complete_provision_answer(
                            original_question, norm_q, route, update_memory, t0, on_token,
                            replace(family, guide=missing + " " + family.guide))
                        if verified:
                            return verified
                if (re.search(r"(?:ngay (?:nghi )?phep nam|ngay nghi hang nam)", wording)
                        and re.search(r"(?:cho|voi) (?:tat ca|moi|toan bo) (?:nhan vien|nguoi lao dong)", wording)
                        and not re.search(r"tien|con lai|chuyen|thanh toan|cham dut|nghi bu|hop dong", wording)):
                    from rag.statutory_lookup import _annual_leave_entitlement
                    annual = _annual_leave_entitlement("phep nam duoc bao nhieu ngay")
                    if annual:
                        annual = replace(annual, guide=missing + " Luật quy định số ngày phép theo từng nhóm người lao động.\n\n" + annual.guide)
                        verified = self._complete_provision_answer(original_question, norm_q, route, update_memory, t0, on_token, annual)
                        if verified:
                            return verified
                return self._handle_validity_gap(original_question, route,
                    missing + " Bạn gửi lại số điều, tên văn bản hoặc đoạn trích cần kiểm tra nhé.", update_memory=update_memory)
        benefit_request = current_benefit_request(question)
        if benefit_request:
            norm_q = benefit_request

        if not absence_month and not separate_questions and asks_unspecified_days_off(question):
            # A short question can refer to a previously stated leave event.
            # A previous question about a contract, for example, supplies no such event.
            previous = self.memory.history[-1].user_query if self.memory.history else ""
            previous = fold_vietnamese(previous)
            family = family_leave_topic(f"{previous} {fold_vietnamese(question)}") if previous else None
            if family:
                return self._complete_provision_answer(original_question, norm_q, route, update_memory, t0, on_token, family)
            if not re.search(r"\b(?:nghi (?:phep|hang nam|hang tuan|cuoi tuan|le|tet|bu|viec rieng|khong luong|"
                             r"huong luong|giua ca)|phep nam|ngay phep|dam cuoi|ket hon|dam tang|qua doi|"
                             r"sinh con|om dau|thai san|quoc khanh|le tet|gio to|chuyen ca|truoc ca|sau ca)\b",
                             previous):
                return self._complete_provision_answer(original_question, norm_q, route, update_memory, t0, on_token,
                                                       UNSPECIFIED_DAYS_OFF)

        parts = absence_discipline_topics(question, applicability_query=absence_month)
        group = "absence_discipline"
        if not parts and not absence_month:
            parts = independent_overviews(benefit_request or question, self.context_builder)
            group = "independent_overviews"
            if not parts:
                parts = shift_rest_topics(question, [turn.user_query for turn in self.memory.history])
                group = "shift_rest"
            if not parts:
                parts = late_pay_questions(norm_q, self.context_builder)
                group = "late_pay_and_resignation"
        if separate_questions and len(parts) != len(separate_questions):
            return self._answer_separate_questions(original_question, norm_q, route, update_memory,
                                                   t0, on_token, separate_questions)
        if group == "shift_rest" and len(parts) == 1:
            return self._complete_provision_answer(original_question, norm_q, route, update_memory, t0, on_token, parts[0])
        if parts:
            findings = []
            verified_ids = []
            for idx, part in enumerate(parts, 1):
                source = complete_topic_context(self.context_builder, part, query=absence_month or norm_q)
                if source is None and group not in {"absence_discipline", "independent_overviews"}:
                    return None
                ids = [b.chunk_id for b in source.evidence_blocks] if source else []
                verified_ids.extend(ids)
                findings.append(LegalFinding(
                    issue_id=f"issue_{idx}", issue=part.key, supporting_chunk_ids=ids,
                    grounding_status="grounded" if ids else "missing",
                    finding=part.guide if ids else f"Về {part.key.lower()}, kho luật hiện thiếu căn cứ để kết luận.",
                ))
            if verified_ids:
                combined = LookupTopic(group, "", (), OutputValidator.synthesize_answer_from_findings(findings),
                                       applicability_query=absence_month, exact_chunk_ids=tuple(dict.fromkeys(verified_ids)),
                                       clarification=" ".join(part.clarification for part in parts if part.clarification))
                return self._complete_provision_answer(original_question, norm_q, route, update_memory, t0, on_token,
                                                       combined, findings=findings)
            if group == "independent_overviews":
                subjects = " và ".join(part.key.lower() for part in parts)
                return self._handle_validity_gap(original_question, route,
                    f"Tôi chưa đối chiếu được điều khoản về {subjects} trong kho luật cho thời điểm này.",
                    update_memory=update_memory)
        if absence_month:
            return None
        from rag.labor_registration import employment_service_license, registration_topic
        from rag.social_insurance_boundaries import voluntary_membership
        from rag.unemployment_benefits import benefit_eligibility, benefit_payment, claim_paperwork, job_search_notice
        from rag.unemployment_insurance import contribution_basis, contribution_rule, unemployment_membership
        changed_case = employee_followup(norm_q, self.memory.history[-1].user_query) if self.memory.history else None
        topic = (proof_in_employment_litigation(question) or disciplinary_rule(question, self.context_builder)
                 or protected_discipline_topic(norm_q) or reassignment_resignation_topic(question) or changed_case
                 or contribution_basis(question, self.context_builder) or contribution_rule(question, self.context_builder)
                 or unemployment_membership(question, self.context_builder)
                 or benefit_eligibility(question, self.context_builder) or claim_paperwork(question, self.context_builder)
                 or benefit_payment(question, self.context_builder) or job_search_notice(question, self.context_builder)
                 or registration_topic(question, self.context_builder) or employment_service_license(question, self.context_builder)
                 or employee_question(norm_q) or employment_nature_topic(norm_q)
                 or school_internship_contract(question, self.memory.pending_question or "") or support_and_birth(norm_q)
                 or maternity_total(question, self.context_builder) or maternity_daily_formula(question, self.context_builder)
                 or family_benefit_period(question, self.context_builder)
                 or pregnancy_medical_leave(question, self.context_builder)
                 or maternal_contribution_condition(question, self.context_builder)
                 or voluntary_membership(question, self.context_builder)
                 or support_duration_topic(question, self.context_builder) or voluntary_payment_options(question, self.context_builder)
                 or reference_level_lookup(norm_q, self.context_builder) or commencement_topic(norm_q)
                 or workplace_rules_topic(question, self.context_builder._get_chunk_by_id)
                 or workplace_provision(question, self.context_builder)
                 or probation_wage_floor(norm_q, self.context_builder)
                 or settlement_deadline(norm_q, self.context_builder)
                 or overtime_lookup(norm_q, self.context_builder) or lookup_topic(norm_q)
                 or pension_contribution_period(norm_q, self.context_builder)
                 or retirement_lump_sum(question, self.context_builder)
                 or pension_deduction_rule(norm_q, self.context_builder)
                 or earlier_retirement_topic(norm_q, self.context_builder)
                 or retirement_timing_topic(norm_q, self.context_builder) or retirement_schedule_topic(norm_q, self.context_builder)
                 or permit_time_limit(question, self.context_builder)
                 or named_article_overview(question, self.context_builder)
                 or stated_statutory_duration(question, self.context_builder)
                 or defined_statutory_expression(question, self.context_builder)
                 or statutory_choice(question, self.context_builder))
        if topic is None:
            from rag.benefit_evidence import benefit_request as classify_benefit
            from rag.statutory_lookup import rule_from_benefit_heading
            request = classify_benefit(norm_q)
            if (request and (request.purpose in {"recipients", "adjustment", "preservation", "commencement", "earnings_base"}
                             or (request.purpose == "amount" and request.benefit == "lump_survivor")
                             or (request.purpose == "eligibility" and request.benefit in {"cashout", "funeral", "monthly_survivor", "lump_survivor"}))
                    and len(self.decomposer.decompose(norm_q)) == 1):
                # Canonical headings and verified points can fully resolve this
                # single entitlement even while the dense index is warming up.
                headings = (self.context_builder._corpus_cache or {}).get("benefit_headings", {}).get(request.benefit, ())
                matches = [dict(row, benefit_heading_rank=rank) for rank, row in enumerate(request.heading_candidates(headings, 6), 1)]
                topic = rule_from_benefit_heading(self.context_builder, norm_q, matches, request=request)
        if topic is None and self.memory.history:
            previous_query = self.memory.history[-1].user_query
            topic = absence_followup(norm_q, (turn.user_query for turn in reversed(self.memory.history)))
            if topic is None:
                topic = reassignment_notice_followup(norm_q, previous_query)
        if topic is None:
            return None
        result = self._complete_provision_answer(original_question, norm_q, route, update_memory, t0, on_token, topic)
        if result is None and topic.requested_reference:
            return self._handle_validity_gap(original_question, route,
                f"Tôi chưa đối chiếu được nguyên văn của {topic.requested_reference} trong kho luật hiện có. "
                "Bạn kiểm tra lại viện dẫn hoặc gửi đoạn văn bản cần tra giúp tôi nhé.",
                update_memory=update_memory)
        return result

    def _answer_separate_questions(self, question: str, norm_q: str, route: RouteDecision, update_memory: bool,
                                   t0: float, on_token: Optional[TokenCallback], parts: Sequence[str]) -> ChainExecutionResult:
        """Use the normal single-question pipeline and bind verified sources to their own answer."""
        from rag.statutory_lookup import LookupTopic

        findings, clarifications = [], []
        branches: list[ChainExecutionResult] = []
        for index, part in enumerate(parts, 1):
            # Share the corpus, models and indexes. Each independent request gets
            # the same prior conversation, never a sibling's newly extracted facts.
            branch = copy(self)
            branch.memory = deepcopy(self.memory)
            result = branch.run(part, update_memory=False)
            branches.append(result)
            response = result.validated_response
            verified = bool(
                response.cited_chunk_ids and response.is_fully_grounded and not response.abstain
                and not response.unresolved_issue_ids and not response.phantom_citations
                and not response.rejected_chunk_ids
                and set(response.cited_chunk_ids) <= result.formatted_context.available_chunk_ids
            )
            detail = response.clarification_question
            if verified:
                ids = list(response.cited_chunk_ids)
                registry = result.formatted_context.chunk_metadata_registry
                title = registry[ids[0]].get("article_title") or part
                body = present_answer(self._answer_body(response.final_answer).split("\n### Nguyên văn", 1)[0].strip(), part)
                if detail and body.endswith(detail):
                    body = body[:-len(detail)].rstrip()
                body = re.sub(r"(?m)^\d+\. ", "- ", body)
            else:
                ids, title, body = [], part, ""
                detail = detail or "Tôi chưa xác minh được điều khoản áp dụng cho ý này."
            if detail:
                clarifications.append((part, detail))
                body = "\n\n".join(filter(None, (body, detail)))
            status = ("partial" if detail else "grounded") if verified else "insufficient"
            findings.append(LegalFinding(issue_id=f"issue_{index}", issue=title, finding=body,
                                         supporting_chunk_ids=ids, grounding_status=status))

        cited = tuple(dict.fromkeys(cid for f in findings for cid in f.supporting_chunk_ids))
        answer = OutputValidator.synthesize_answer_from_findings(findings)
        result = None
        if cited:
            topic = LookupTopic("independent_questions", "", (), answer, exact_chunk_ids=cited)
            result = self._complete_provision_answer(question, norm_q, route, False, t0, None, topic, findings=findings)
        if result is None:
            if cited:
                # Some provisions could not be rendered together with their full text.
                return self._handle_validity_gap(question, route, "Tôi chưa xác minh được đầy đủ các trích dẫn cho từng ý.",
                                                 update_memory=update_memory)
            result = self._handle_validity_gap(question, route, answer, update_memory=False)
            result.validated_response.legal_findings = findings
            result.validated_response.unresolved_issue_ids = [f.issue_id for f in findings]
        if clarifications:
            response = result.validated_response
            response.is_fully_grounded = False
            response.needs_clarification = True
            response.clarification_question = " ".join(detail for _, detail in clarifications)
            response.unresolved_issue_ids = [f.issue_id for f in findings if f.grounding_status != "grounded"]
            response.evidence_coverage.update(status="PARTIAL" if cited else "MISSING", complete_provisions=False,
                                             total_issue_count=len(parts), complete_issue_count=len(parts)-len(clarifications))
            response.evidence_coverage["verified_sources_by_issue"] = {
                f.issue_id: f.supporting_chunk_ids for f in findings if f.supporting_chunk_ids
            }
            if len(clarifications) == 1:
                response.evidence_coverage["pending_question"] = clarifications[0][0]
        result.retrieval_method = "Independent per-question verification"
        result.retrieval_latency_ms = sum(r.retrieval_latency_ms for r in branches)
        result.selection_latency_ms = sum(r.selection_latency_ms for r in branches)
        result.llm_latency_ms = sum(r.llm_latency_ms for r in branches)
        result.total_latency_ms = (time.perf_counter() - t0) * 1000
        result.retrieved_chunks = [chunk for r in branches for chunk in r.retrieved_chunks]
        result.graph_expanded_chunk_ids = list(dict.fromkeys(cid for r in branches for cid in r.graph_expanded_chunk_ids))
        if update_memory:
            self.memory.add_turn(question, answer, needs_clarification=bool(clarifications),
                                 pending_part=clarifications[0][0] if len(clarifications) == 1 else None)
        _safe_emit(on_token, result.answer)
        return result

    def _eligible_candidates(self, chunks: list[dict], query: str, *, issue_text: str = "") -> list[dict]:
        from rag.contract_terms import invalid_instrument
        from rag.employee_questions import ordinary_notice_point
        from rag.legal_time import query_event_time, resolve_source_version
        from rag.service_contract_vs_labor_contract import asks_about_contract_formation
        from rag.social_insurance_boundaries import benefits_overview_without_service_history
        from rag.statutory_lookup import (
            LABOR,
            benefit_overview_provisions,
            current_benefit_request,
            matches_benefit_provision,
            material_liability_clause,
        )
        request = current_benefit_request(query) or query
        event = query_event_time(issue_text or request)
        if not event.explicit:
            event = query_event_time(request)
        # These in-force provisions concern crediting service before 1995.
        # Their effective date alone does not make them general benefit rules.
        subject = issue_text or request
        folded_subject = fold_vietnamese(subject)
        from rag.retrieval_hints import compulsory_coverage, opposite_insurance_scope
        insurance_scope = compulsory_coverage(subject) or compulsory_coverage(request)
        instrument = invalid_instrument(folded_subject)
        named_invalidity_articles = {f"{LABOR}#d{n}" for n in re.findall(r"\bdieu (49|50|51|86|87|88)\b", folded_subject)}
        other_instrument = ({f"{LABOR}#d86", f"{LABOR}#d87", f"{LABOR}#d88"} if instrument == "contract" else
                            {f"{LABOR}#d49", f"{LABOR}#d50", f"{LABOR}#d51"} if instrument == "collective" else set())
        benefits_only = benefits_overview_without_service_history(subject)
        overview_provisions = benefit_overview_provisions(subject) if benefits_only and not event.explicit else set()
        formation_applicable = None
        liability = material_liability_clause(subject)
        notice_point = ordinary_notice_point(folded_subject)
        employee_exit = employee_initiates_exit(subject) and not re.search(r"\bdieu 36\b|(?:hai|ca hai) ben.{0,30}cham dut", folded_subject)
        result = []
        seen = set()
        for chunk in chunks:
            # An index hit identifies a candidate. Only the versioned corpus
            # supplies legal text, even when a stale index still has an excerpt.
            if not self.context_builder._get_chunk_by_id(str(chunk.get("chunk_id") or "")):
                continue
            if benefits_only and re.match(r"^ND_158_2025#d3[4-8](?:-|$)", str(chunk.get("chunk_id") or "")):
                continue
            selected = resolve_source_version(chunk, event, self.context_builder._get_chunk_by_id)
            if selected is None or selected["chunk_id"] in seen:
                continue
            if insurance_scope and opposite_insurance_scope(selected, insurance_scope):
                continue
            article_id = selected["chunk_id"].split("-", 1)[0]
            if employee_exit and article_id in {f"{LABOR}#d36", "L_45_2019#d36"}:
                continue
            if article_id in other_instrument and article_id not in named_invalidity_articles:
                continue
            if liability and article_id == f"{LABOR}#d129" and selected["chunk_id"] != liability:
                continue
            if notice_point and re.fullmatch(rf"{LABOR}#d35-k1(?:-[abc])?", selected["chunk_id"]):
                if selected["chunk_id"] != f"{LABOR}#d35-k1-{notice_point}":
                    continue
            if subject and article_id in {f"{LABOR}#d13", "L_45_2019#d13"}:
                if formation_applicable is None:
                    formation_applicable = asks_about_contract_formation(subject)
                if not formation_applicable:
                    continue
            if overview_provisions and not matches_benefit_provision(selected['chunk_id'], overview_provisions):
                continue
            seen.add(selected["chunk_id"])
            result.append(selected)
        return result

    def _handle_validity_gap(self, question: str, route: RouteDecision, message: str, *, update_memory: bool) -> ChainExecutionResult:
        if update_memory:
            self.memory.add_turn(question, message, needs_clarification=True)
        response = ValidatedResponse(
            raw_answer=message, final_answer=message, cited_chunk_ids=[], rejected_chunk_ids=[],
            formatted_citations="", needs_clarification=True, clarification_question=message,
            abstain=True, abstain_reason="Legal applicability requires clarification", is_fully_grounded=False,
        )
        return ChainExecutionResult(
            query=question, normalized_query=question, resolved_query=question, route_decision=route,
            retrieval_method="Legal applicability gate", retrieved_chunks=[],
            formatted_context=self.context_builder.build_context([]), raw_llm_output="",
            validated_response=response, retrieval_latency_ms=0, llm_latency_ms=0, total_latency_ms=0,
        )

    def _complete_provision_answer(self, question, norm_q, route, update_memory, t0, on_token, topic,
                                   method="Canonical complete-provision lookup", *, findings=None) -> Optional[ChainExecutionResult]:
        context = complete_topic_context(self.context_builder, topic, query=topic.applicability_query or norm_q)
        if context is None:
            return None
        blocks = context.evidence_blocks
        ids = [b.chunk_id for b in blocks]
        quoted_text = verbatim_provisions(blocks)
        body = topic.guide
        if topic.source_note:
            body += "\n\n" + topic.source_note
        if topic.clarification:
            body = f"{body}\n\n{topic.clarification}"
        if topic.inline_provisions or requests_verbatim(question):
            body = "\n\n".join(filter(None, (body, quoted_text)))
        citations = context.evidence_mapper.format_citations_from_metadata(
            [context.chunk_metadata_registry[cid] for cid in ids])
        response = ValidatedResponse(
            raw_answer=body, final_answer=body, cited_chunk_ids=ids,
            rejected_chunk_ids=[], formatted_citations=citations,
            legal_findings=[LegalFinding(issue_id='issue_1', issue=question,
                                        finding=body, supporting_chunk_ids=ids)],
            evidence_coverage={'status': 'PASS', 'complete_provisions': True, 'topic': topic.key},
            verbatim_legal_text=quoted_text,
            needs_clarification=bool(topic.clarification),
            clarification_question=topic.clarification or None,
        )
        if findings:
            response.legal_findings = findings
            response.unresolved_issue_ids = [f.issue_id for f in findings if not f.supporting_chunk_ids]
            response.is_fully_grounded = not response.unresolved_issue_ids
            response.evidence_coverage.update(
                status="PASS" if response.is_fully_grounded else "PARTIAL",
                complete_provisions=response.is_fully_grounded, total_issue_count=len(findings),
                complete_issue_count=sum(bool(f.supporting_chunk_ids) for f in findings),
            )
        if topic.source_note:
            response.is_fully_grounded = False
            response.evidence_coverage.update(status="PARTIAL", complete_provisions=False, source_note=topic.source_note)
            if not findings:
                response.legal_findings[0].grounding_status = "partial"
                response.legal_findings[0].grounding_reason = topic.source_note
        if update_memory:
            self.memory.add_turn(question, body, needs_clarification=bool(topic.clarification))
        _safe_emit(on_token, body)
        elapsed = (time.perf_counter() - t0) * 1000
        return ChainExecutionResult(
            query=question, normalized_query=norm_q, resolved_query=norm_q,
            route_decision=route, retrieval_method=method,
            retrieved_chunks=[dict(context.chunk_metadata_registry[cid], chunk_id=cid) for cid in ids],
            formatted_context=context, raw_llm_output='[verbatim statutory lookup]',
            validated_response=response, retrieval_latency_ms=elapsed, llm_latency_ms=0.0,
            total_latency_ms=elapsed, locked_chunk_ids=ids,
        )

    def _retrieve_issue(self, question: str, retrieval_query: str, *, top_k: int, case_query: str = ""):
        return retrieve_for_issue(self.hybrid_retriever, question, retrieval_query, top_k=top_k, case_query=case_query)

    def _repair_role_coverage(
        self,
        issue: LegalIssue,
        selection: EvidenceSelectionResult,
        candidates: List[Dict[str, Any]],
        *,
        applicability_query: str,
        forbidden: List[str],
    ) -> tuple[EvidenceSelectionResult, List[Dict[str, Any]]]:
        """Retries retrieval once when required evidence roles are uncovered."""
        required = list(getattr(issue, "required_evidence_roles", None) or [])
        covered: Set[str] = set()
        for block in selection.locked_evidence_blocks:
            covered.update(getattr(block, "evidence_roles", None) or [])
        missing = [role for role in required if role not in covered]
        hints = [EVIDENCE_ROLE_RETRIEVAL_HINTS[role] for role in missing if role in EVIDENCE_ROLE_RETRIEVAL_HINTS]
        if not hints:
            return selection, candidates

        retry_query = f"{issue.raw_query} {' '.join(hints)}"
        retry_chunks = self._retrieve_issue(issue.raw_query, retry_query, top_k=50, case_query=applicability_query)
        merged: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for chunk in retry_chunks + candidates:
            cid = str(chunk.get("chunk_id") or "")
            if cid and cid not in seen:
                seen.add(cid)
                merged.append(chunk)

        merged = self._eligible_candidates(merged, applicability_query, issue_text=issue.raw_query)
        merged = [row for row in merged if not any(fb in row["chunk_id"] for fb in forbidden)]
        repaired = self.evidence_selector.select_evidence(issue, merged)
        repaired_covered: Set[str] = set()
        for block in repaired.locked_evidence_blocks:
            repaired_covered.update(getattr(block, "evidence_roles", None) or [])
        # A retry must fill a gap without losing an already supported part of the question.
        if covered.intersection(required) < repaired_covered.intersection(required):
            return repaired, merged
        return selection, candidates

    # -------------------------------------------------------------------------
    # Out-of-scope response message (DRY: used in run() and tests)
    # -------------------------------------------------------------------------
    _OOS_MESSAGE = (
        "Câu hỏi của bạn không thuộc phạm vi tra cứu pháp luật lao động Việt Nam "
        "(ví dụ: hôn nhân gia đình, đất đai, hình sự, giao thông, thuế doanh nghiệp, kiện đòi nợ, thủ tục doanh nghiệp, sở hữu trí tuệ). "
        "VietLabor AI chỉ hỗ trợ tra cứu các quy định về quan hệ lao động, tiền lương, "
        "hợp đồng, kỷ luật, bảo hiểm và thời giờ làm việc theo Bộ luật Lao động và các văn bản hướng dẫn thi hành."
    )

    # -------------------------------------------------------------------------
    # Private pipeline stage methods
    # -------------------------------------------------------------------------

    @property
    def graph_enabled(self) -> bool:
        """True when the Neo4j knowledge graph is live in the retrieval pipeline."""
        return bool(getattr(self.hybrid_retriever, "graph_available", False))

    def _handle_smalltalk(self, question: str, norm_q: str, reply: SmalltalkReply, t0: float) -> ChainExecutionResult:
        """Stage 0b: Answer greetings/thanks/identity instantly (no retrieval, no LLM).

        Small talk is intentionally NOT written to memory so that legal facts
        from earlier turns keep driving follow-up resolution.
        """
        resp = ValidatedResponse(
            raw_answer=reply.answer,
            final_answer=reply.answer,
            legal_findings=[],
            cited_chunk_ids=[],
            rejected_chunk_ids=[],
            formatted_citations="",
            needs_clarification=False,
            clarification_question=None,
            abstain=False,
            is_fully_grounded=True,
        )
        return ChainExecutionResult(
            query=question,
            normalized_query=norm_q,
            resolved_query=norm_q,
            route_decision=RouteDecision(
                strategy="smalltalk", reason=f"Conversational: {reply.intent}", intent=reply.intent,
                domain="CONVERSATION", target_domains=["CONVERSATION"],
            ),
            retrieval_method="None (Conversational fast-track)",
            retrieved_chunks=[],
            formatted_context=self.context_builder.build_context([]),
            raw_llm_output="",
            validated_response=resp,
            retrieval_latency_ms=0.0,
            llm_latency_ms=0.0,
            total_latency_ms=(time.perf_counter() - t0) * 1000,
            suggestions=list(reply.suggestions),
        )

    def _handle_empty_query(self, question: str) -> ChainExecutionResult:
        """Stage 0: Return early for empty/whitespace-only queries."""
        empty_resp = ValidatedResponse(
            raw_answer="Vui lòng nhập câu hỏi của bạn.",
            final_answer="Vui lòng nhập câu hỏi của bạn.",
            legal_findings=[],
            cited_chunk_ids=[],
            rejected_chunk_ids=[],
            formatted_citations="",
            needs_clarification=False,
            clarification_question=None,
            abstain=True,
            abstain_reason="Empty query",
            is_fully_grounded=True,
        )
        return ChainExecutionResult(
            query=question,
            normalized_query="",
            resolved_query="",
            route_decision=RouteDecision(strategy="hybrid", reason="Empty"),
            retrieval_method="None",
            retrieved_chunks=[],
            formatted_context=self.context_builder.build_context([]),
            raw_llm_output="",
            validated_response=empty_resp,
            retrieval_latency_ms=0.0,
            llm_latency_ms=0.0,
            total_latency_ms=0.0,
        )

    def _handle_out_of_scope(
        self, question: str, norm_q: str, resolved_q: str, route_decision: RouteDecision,
    ) -> ChainExecutionResult:
        """Stage 1: Return early for queries outside labor law scope."""
        oos_resp = ValidatedResponse(
            raw_answer=self._OOS_MESSAGE,
            final_answer=self._OOS_MESSAGE,
            legal_findings=[],
            cited_chunk_ids=[],
            rejected_chunk_ids=[],
            formatted_citations="",
            needs_clarification=False,
            clarification_question=None,
            abstain=True,
            abstain_reason=route_decision.reason,
            is_fully_grounded=True,
        )
        return ChainExecutionResult(
            query=question,
            normalized_query=norm_q,
            resolved_query=resolved_q,
            route_decision=route_decision,
            retrieval_method="None (Out-of-scope Abstained)",
            retrieved_chunks=[],
            formatted_context=self.context_builder.build_context([]),
            raw_llm_output="",
            validated_response=oos_resp,
            retrieval_latency_ms=0.0,
            llm_latency_ms=0.0,
            total_latency_ms=0.0,
        )

    def _handle_cantho_official(
        self,
        question: str,
        norm_q: str,
        resolved_q: str,
        route_decision: RouteDecision,
        official: tuple[str, list[dict[str, Any]], str, float],
        update_memory: bool,
        t0: float,
    ) -> ChainExecutionResult:
        """Official PBGDPL Can Tho scenario answer with corpus citations (no LLM)."""
        official_answer, official_chunks, official_label, _seq = official
        context = self.context_builder.build_context(official_chunks, query=resolved_q, require_corpus_match=True)
        cited_ids = [b.chunk_id for b in context.evidence_blocks]
        checked = self.validator.validate_and_format(
            LegalAnswer(answer=official_answer, evidence_ids=[b.evidence_id for b in context.evidence_blocks]),
            context.available_chunk_ids, context.chunk_metadata_registry, context.evidence_mapper,
            locked_chunk_ids=cited_ids, query_text=resolved_q,
        )
        if not checked.is_fully_grounded:
            return self._handle_validity_gap(question, route_decision,
                "Các đoạn luật hiện có chưa xác nhận đủ lời giải của tình huống này. Bạn muốn đối chiếu quyền lợi hoặc hành vi nào trước?",
                update_memory=update_memory)
        citations = checked.formatted_citations
        body = format_answer_markdown(official_answer)
        note = (
            "\n\n---\n*Căn cứ trả lời theo tình huống minh họa PBGDPL TP. Cần Thơ; "
            "điều khoản pháp luật đính kèm từ văn bản trong kho dữ liệu.*"
        )
        validated = ValidatedResponse(
            raw_answer=official_answer,
            final_answer=body + note + "\n\n" + citations,
            legal_findings=[
                LegalFinding(
                    issue_id="issue_1",
                    issue=official_label,
                    finding=official_answer[:2000],
                    supporting_chunk_ids=cited_ids,
                )
            ],
            cited_chunk_ids=cited_ids,
            rejected_chunk_ids=[],
            formatted_citations=citations,
            is_fully_grounded=True,
        )
        if update_memory:
            self.memory.add_turn(user_query=norm_q, assistant_response=validated.final_answer)
        t_end = time.perf_counter()
        return ChainExecutionResult(
            query=question,
            normalized_query=norm_q,
            resolved_query=resolved_q,
            route_decision=route_decision,
            retrieval_method="Can Tho PBGDPL official grounding",
            retrieved_chunks=official_chunks,
            formatted_context=context,
            raw_llm_output="[cantho_official_pbgdpl_grounding]",
            validated_response=validated,
            retrieval_latency_ms=0.0,
            llm_latency_ms=0.0,
            total_latency_ms=(t_end - t0) * 1000,
        )

    def _handle_premise_gate(
        self,
        question: str,
        norm_q: str,
        resolved_q: str,
        route_decision: RouteDecision,
        premise_result: "PremiseGateResult",
        update_memory: bool,
        t0: float,
        calc_result: Optional[CalculationResult] = None,
    ) -> ChainExecutionResult:
        """Stage 2: Return clarification when MaterialPremiseGate detects missing facts."""
        clarify_text = premise_result.clarification_question or "Vui lòng cung cấp thêm thông tin chi tiết."
        cited_ids: List[str] = []
        retrieved_for_clarify: List[Dict[str, Any]] = []
        formatted_citations = ""
        if calc_result is not None and calc_result.benefit_type == "OVERTIME_WAGE":
            for cid in ("VBHN_18_2026#d98-k1", "ND_145_2020#d54-k1", "ND_145_2020#d55-k1"):
                ch = self.context_builder._get_chunk_by_id(cid)
                if ch is not None:
                    retrieved_for_clarify.append(ch)
                    cited_ids.append(cid)
        fmt_ctx = self.context_builder.build_context(retrieved_for_clarify, enforce_statutory_bridge=False)
        cited_ids = [block.chunk_id for block in fmt_ctx.evidence_blocks if block.chunk_id in cited_ids]
        if cited_ids:
            metas = [fmt_ctx.chunk_metadata_registry[c] for c in cited_ids if c in fmt_ctx.chunk_metadata_registry]
            formatted_citations = fmt_ctx.evidence_mapper.format_citations_from_metadata(metas)

        clarify_resp = ValidatedResponse(
            raw_answer=clarify_text,
            final_answer=clarify_text,
            legal_findings=[],
            cited_chunk_ids=cited_ids,
            rejected_chunk_ids=[],
            formatted_citations=formatted_citations,
            needs_clarification=True,
            clarification_question=clarify_text,
            clarification_options=premise_result.clarification_options,
            abstain=False,
            is_fully_grounded=bool(cited_ids),
        )
        if update_memory:
            self.memory.add_turn(
                user_query=norm_q,
                assistant_response=clarify_text,
                needs_clarification=True,
            )
        t_end = time.perf_counter()
        return ChainExecutionResult(
            query=question,
            normalized_query=norm_q,
            resolved_query=resolved_q,
            route_decision=route_decision,
            retrieval_method="None (Material Premise Gate Clarification)",
            retrieved_chunks=retrieved_for_clarify,
            formatted_context=fmt_ctx,
            raw_llm_output="",
            validated_response=clarify_resp,
            retrieval_latency_ms=0.0,
            llm_latency_ms=0.0,
            total_latency_ms=(t_end - t0) * 1000,
            selection_latency_ms=0.0,
            locked_chunk_ids=list(cited_ids),
        )

    def _retrieve_and_select(
        self,
        norm_q: str,
        resolved_q: str,
        route_decision: RouteDecision,
        premise_result: "PremiseGateResult",
    ) -> Dict[str, Any]:
        """Stage 3: Decompose, retrieve, filter, and select+lock canonical evidence.

        Returns a dict with keys:
            retrieval_method, combined_candidate_chunks, locked_chunks,
            locked_chunk_ids, multi_issue_locked, decomposed_issues,
            retrieval_latency_ms, selection_latency_ms.
        """
        # --- 3a. Issue Decomposition ---
        t_ret_start = time.perf_counter()
        query_for_retrieval = route_decision.augmented_query or resolved_q
        decomposed_issues = self.decomposer.decompose(resolved_q)
        case_analysis = self.case_analyzer.analyze(resolved_q, decomposed_issues)

        multi_issue_candidates: Dict[str, List[Dict[str, Any]]] = {}
        combined_candidate_chunks: List[Dict[str, Any]] = []
        independent_hits: List[Dict[str, Any]] = []
        retrieval_method = "Hybrid RRF (BM25 + BGE-M3)"

        is_domestic = any(
            k in resolved_q.lower()
            for k in ["giúp việc gia đình", "lao động giúp việc", "người giúp việc", "giúp việc"]
        )

        # --- 3b. Retrieval ---
        if route_decision.is_exact_reference() and len(decomposed_issues) <= 1:
            doc_no = (route_decision.detected_doc_no or "").lower()

            def doc_matches(c):
                return matches_document_reference(c, doc_no)

            if route_decision.detected_article is not None:
                retrieval_method = "BM25 Lexical (Exact Reference)"
                raw_retrieved = self.bm25_retriever.retrieve(query_for_retrieval, top_k=50)
                art_target = str(route_decision.detected_article)
                exact_art_doc = [
                    c for c in raw_retrieved
                    if str(c.get("metadata", {}).get("article_number")) == art_target and doc_matches(c)
                ]
                art_only = [
                    c for c in raw_retrieved
                    if str(c.get("metadata", {}).get("article_number")) == art_target and c not in exact_art_doc
                ]
                other_chunks = [
                    c for c in raw_retrieved
                    if c not in exact_art_doc and c not in art_only
                ]
                combined_candidate_chunks = (exact_art_doc + art_only + other_chunks)[: self.top_k]
            else:
                retrieval_method = "Hybrid Document Lookup"
                raw_retrieved = self._retrieve_issue(resolved_q, query_for_retrieval, top_k=50)
                doc_matching = [c for c in raw_retrieved if doc_matches(c)]
                other_chunks = [c for c in raw_retrieved if c not in doc_matching]
                combined_candidate_chunks = (doc_matching + other_chunks)[: self.top_k]
            independent_hits = combined_candidate_chunks
            combined_candidate_chunks = self.qa_anchor_index.enrich(
                resolved_q, combined_candidate_chunks
            )[: self.top_k]
            if doc_no and route_decision.detected_article is not None:
                # Do not fill an exact reference with the same article number of
                # a different law, even when a lexical or QA hit ranks higher.
                target = str(route_decision.detected_article)
                combined_candidate_chunks = [
                    c for c in combined_candidate_chunks
                    if str((c.get("metadata") or c).get("article_number")) != target or doc_matches(c)
                ]
        else:
            # Multi-issue or single-issue Hybrid retrieval
            if len(decomposed_issues) > 1:
                retrieval_method = "Multi-Issue Hybrid RRF (BM25 + BGE-M3)"
                for iss in decomposed_issues:
                    issue_retrieved = self._retrieve_issue(iss.semantic_query, iss.retrieval_query,
                                                          top_k=self.top_k // 2 + 5, case_query=resolved_q)
                    issue_retrieved = self.qa_anchor_index.enrich(
                        iss.semantic_query, issue_retrieved
                    )

                    # Filter domestic worker provisions unless question is about domestic workers
                    if not is_domestic:
                        issue_retrieved = [c for c in issue_retrieved if not _domestic_worker_provision(c)]

                    # If intent is SUBSTANTIVE_RULE, prioritize canonical substantive provisions over sanctions
                    if route_decision.legal_intent == "SUBSTANTIVE_RULE":
                        issue_retrieved = _substantive_first(issue_retrieved)

                    multi_issue_candidates[iss.issue_id] = issue_retrieved
            else:
                # Single-issue Hybrid retrieval with Actor-aware filtering
                single_query = decomposed_issues[0].retrieval_query if decomposed_issues else query_for_retrieval
                raw_retrieved = self._retrieve_issue(resolved_q, single_query, top_k=50)

                # Prioritize substantive rules over sanctions if intent is SUBSTANTIVE_RULE
                primary_docs = DOMAIN_PRIMARY_DOCS.get(route_decision.domain, {"VBHN_18_2026"})

                # Self-reflective Relevance Grading & Adaptive Query Rewriting (ViLeXa CRAG style)
                grade_res = self.grader.grade(
                    resolved_q,
                    raw_retrieved,
                    primary_docs=primary_docs,
                    expected_intent=route_decision.legal_intent,
                )
                if not grade_res.is_relevant:
                    rewritten_query = self.query_rewriter.rewrite(
                        resolved_q,
                        domain=route_decision.domain,
                        reason=grade_res.reason,
                    )
                    if rewritten_query != single_query:
                        logger.info("Self-reflective query rewrite completed; content omitted for privacy")
                        retry_retrieved = self._retrieve_issue(resolved_q, rewritten_query, top_k=50)
                        if retry_retrieved and self.grader.grade(
                            resolved_q, retry_retrieved,
                            primary_docs=primary_docs, expected_intent=route_decision.legal_intent,
                        ).is_relevant:
                            seen_cids = {c["chunk_id"] for c in retry_retrieved}
                            raw_retrieved = retry_retrieved + [c for c in raw_retrieved if c["chunk_id"] not in seen_cids]

                independent_hits = raw_retrieved
                raw_retrieved = self.qa_anchor_index.enrich(resolved_q, raw_retrieved)
                if route_decision.legal_intent == "SUBSTANTIVE_RULE":
                    raw_retrieved = _substantive_first(raw_retrieved)

                # Actor-aware and statutory intent filtering (strictly for CORE_LABOR contract termination)
                if route_decision.intent == "termination_notice" and route_decision.domain == "CORE_LABOR":
                    is_domestic = any(
                        k in resolved_q.lower()
                        for k in ["giúp việc gia đình", "lao động giúp việc", "người giúp việc", "giúp việc"]
                    )
                    candidates = raw_retrieved
                    if not is_domestic:
                        candidates = [c for c in raw_retrieved if not _domestic_worker_provision(c)]

                    if is_domestic:
                        dom_chunks = [c for c in candidates if _domestic_worker_provision(c)]
                        other_chunks = [c for c in candidates if c not in dom_chunks]
                        combined_candidate_chunks = (dom_chunks + other_chunks)[: 35]
                    elif route_decision.actor == "EMPLOYER":
                        # Prioritize Điều 36 (NSDLĐ đơn phương chấm dứt)
                        d36_chunks = [c for c in candidates if str(c.get("metadata", {}).get("article_number")) == "36"]
                        other_chunks = [c for c in candidates if str(c.get("metadata", {}).get("article_number")) != "36" and str(c.get("metadata", {}).get("article_number")) != "35"]
                        combined_candidate_chunks = (d36_chunks + other_chunks)[: 35]
                    elif route_decision.is_special_occupation:
                        # Special occupation -> prioritize NĐ 145 Điều 7 + BLLĐ Điều 35k1d
                        d7_chunks = [c for c in candidates if c.get("metadata", {}).get("doc_id") == "ND_145_2020" and str(c.get("metadata", {}).get("article_number")) == "7"]
                        d35_special = [
                            c for c in candidates
                            if c.get("metadata", {}).get("doc_id") == "VBHN_18_2026"
                            and str(c.get("metadata", {}).get("article_number")) == "35"
                        ]
                        other_chunks = [c for c in candidates if c not in d7_chunks and c not in d35_special]
                        combined_candidate_chunks = (d7_chunks + d35_special + other_chunks)[: 35]
                    else:
                        # General employee -> prioritize BLLĐ Điều 35, exclude NĐ 145 Điều 7
                        d35_chunks = [c for c in candidates if str(c.get("metadata", {}).get("article_number")) == "35"]
                        is_misassigned = contrasting_job_assignments(resolved_q) or re.search(P_RESTORE_CONTRACTED_JOB, resolved_q, re.I) or any(k in resolved_q.lower() for k in [
                            "không được bố trí đúng", "không bố trí đúng", "công việc khác", "làm bốc vác",
                            "bốc vác", "kiến nghị bố trí công việc", "không đúng thỏa thuận", "không đúng hợp đồng",
                            "chuyển làm việc khác", "điều 29",
                        ])
                        has_unlawful_or_comp = any(k in resolved_q.lower() for k in ["bồi thường", "trái pháp luật", "trái luật"])
                        excluded_arts = ["113", "33", "36", "162", "89"] if (is_misassigned or has_unlawful_or_comp) else ["113", "29", "33", "36", "40", "162", "89"]
                        other_blld = [
                            c for c in candidates
                            if c.get("metadata", {}).get("doc_id") == "VBHN_18_2026"
                            and str(c.get("metadata", {}).get("article_number")) not in excluded_arts
                            and c not in d35_chunks
                        ]
                        combined_candidate_chunks = (d35_chunks + other_blld)[: 35]
                elif route_decision.legal_intent == "SUBSTANTIVE_RULE" and any(k in resolved_q.lower() for k in ["đặt cọc", "thế chấp", "giữ bằng", "giấy tờ tùy thân", "căn cước"]):
                    # Prioritize substantive prohibition (BLLĐ Điều 17)
                    d17_chunks = [c for c in raw_retrieved if str(c.get("metadata", {}).get("article_number")) == "17" and c.get("metadata", {}).get("doc_id") == "VBHN_18_2026"]
                    other_chunks = [c for c in raw_retrieved if c not in d17_chunks]
                    combined_candidate_chunks = (d17_chunks + other_chunks)[: 35]
                elif any(k in resolved_q.lower() for k in [
                    "nhiều hợp đồng", "nhiều hđlđ", "2 hợp đồng", "hai hợp đồng", "3 hợp đồng",
                    "nhận thêm việc", "làm thêm việc", "làm thêm cho", "nhận thêm công việc",
                    "ký thêm hợp đồng", "ký thêm hđlđ", "làm cho 2 công ty", "làm cho hai công ty",
                    "làm việc cho nhiều", "làm ở nhiều nơi", "làm nhiều nơi", "làm song song",
                    "ký kết hợp đồng lao động với các cơ sở", "ký hợp đồng với các cơ sở",
                    "ký hợp đồng với nhiều công ty", "đồng thời làm việc", "làm việc cho người sử dụng lao động khác",
                ]):
                    # Prioritize Điều 19 BLLĐ (Giao kết nhiều hợp đồng lao động)
                    d19_chunks = [c for c in raw_retrieved if str(c.get("metadata", {}).get("article_number")) == "19" and c.get("metadata", {}).get("doc_id") == "VBHN_18_2026"]
                    for req_cid, req_cl in [("VBHN_18_2026#d19-k1", "1"), ("VBHN_18_2026#d19-k2", "2")]:
                        if not any(c.get("chunk_id") == req_cid for c in d19_chunks):
                            try:
                                coll = self.hybrid_retriever.dense_retriever.vectorstore.get_collection()
                                fetched = coll.get(ids=[req_cid])
                                if fetched and fetched.get("ids"):
                                    d19_chunks.append({
                                        "chunk_id": req_cid,
                                        "content": fetched["documents"][0],
                                        "metadata": fetched["metadatas"][0],
                                        "doc_id": "VBHN_18_2026",
                                        "article_number": "19",
                                        "clause_number": req_cl,
                                        "article_title": "Giao kết nhiều hợp đồng lao động",
                                        "document_title": "Bộ luật Lao động 2019",
                                        "document_no": "18/VBHN-VPQH",
                                        "score": 1.0,
                                    })
                            except Exception:
                                pass
                    d19_chunks.sort(key=lambda x: str(x.get("metadata", {}).get("clause_number") or x.get("clause_number") or ""))
                    other_chunks = [c for c in raw_retrieved if c not in d19_chunks]
                    combined_candidate_chunks = (d19_chunks + other_chunks)[: 35]
                else:
                    combined_candidate_chunks = raw_retrieved[: 35]

        # Enforce forbidden provisions from premise gate (prevent premature statutory anchoring)
        forbidden = premise_result.forbidden_provisions if premise_result else []
        if forbidden:
            combined_candidate_chunks = [c for c in combined_candidate_chunks
                                         if not any(fb in c["chunk_id"] for fb in forbidden)]
            multi_issue_candidates = {
                key: [c for c in rows if not any(fb in c["chunk_id"] for fb in forbidden)]
                for key, rows in multi_issue_candidates.items()
            }

        # A workplace lockout during a strike is not contract termination.
        # The general selector otherwise overweights Article 36 merely because
        # it also mentions the employer and the workplace.
        lockout_query = standalone_lockout_rule_request(resolved_q)
        if lockout_query:
            combined_candidate_chunks = [
                c for c in combined_candidate_chunks
                if not (
                    c.get("metadata", {}).get("doc_id") == "VBHN_18_2026"
                    and str(c.get("metadata", {}).get("article_number")) == "36"
                )
            ]
        lockout_chunks = (
            self.qa_anchor_index.lookup_chunk_ids(LOCKOUT_EVIDENCE_IDS)
            if lockout_query and len(decomposed_issues) <= 1 else []
        )
        service_contract_query = is_de_facto_labor_contract_evidence_query(resolved_q)
        service_contract_chunks = (
            self.qa_anchor_index.lookup_chunk_ids(SERVICE_CONTRACT_EVIDENCE_IDS)
            if service_contract_query and len(decomposed_issues) <= 1 else []
        )

        t_ret_end = time.perf_counter()
        retrieval_latency_ms = (t_ret_end - t_ret_start) * 1000

        # Temporal/domain admission must happen before selection, including anchors.
        combined_candidate_chunks = self._eligible_candidates(combined_candidate_chunks, resolved_q)
        subjects = {issue.issue_id: issue.semantic_query for issue in decomposed_issues}
        multi_issue_candidates = {key: self._eligible_candidates(value, resolved_q, issue_text=subjects.get(key, ""))
                                  for key, value in multi_issue_candidates.items()}
        lockout_chunks = self._eligible_candidates(lockout_chunks, resolved_q)
        service_contract_chunks = self._eligible_candidates(service_contract_chunks, resolved_q)
        # --- 3c. Evidence Selection & Locking ---
        t_sel_start = time.perf_counter()
        locked_chunks: List[Dict[str, Any]] = []
        locked_chunk_ids: List[str] = []
        multi_issue_locked: Dict[str, List[Dict[str, Any]]] = {}
        selection_results: Dict[str, EvidenceSelectionResult] = {}
        used_anchor_lock = False

        if len(lockout_chunks) == len(LOCKOUT_EVIDENCE_IDS):
            retrieval_method = "Verified Workplace Lockout Provisions"
            locked_chunks = lockout_chunks
            locked_chunk_ids = [c["chunk_id"] for c in lockout_chunks]
            issue_id = decomposed_issues[0].issue_id if decomposed_issues else "issue_1"
            multi_issue_locked[issue_id] = list(locked_chunks)
            combined_candidate_chunks = lockout_chunks + [
                c for c in combined_candidate_chunks if c.get("chunk_id") not in set(locked_chunk_ids)
            ]
        elif len(service_contract_chunks) == len(SERVICE_CONTRACT_EVIDENCE_IDS):
            retrieval_method = "Verified Service Contract vs Labor Contract Provisions"
            locked_chunks = service_contract_chunks
            locked_chunk_ids = [c["chunk_id"] for c in service_contract_chunks]
            issue_id = decomposed_issues[0].issue_id if decomposed_issues else "issue_1"
            multi_issue_locked[issue_id] = list(locked_chunks)
            combined_candidate_chunks = service_contract_chunks + [
                c for c in combined_candidate_chunks if c.get("chunk_id") not in set(locked_chunk_ids)
            ]
        elif len(decomposed_issues) <= 1:
            anchor_lock_chunks = self.qa_anchor_index.chunks_for_confident_statutory_lock(
                resolved_q,
                retrieval_candidates=self._eligible_candidates(independent_hits[:20], resolved_q),
            )
            if len(self._eligible_candidates(anchor_lock_chunks, resolved_q)) != len(anchor_lock_chunks):
                anchor_lock_chunks = []
            if anchor_lock_chunks:
                used_anchor_lock = True
                retrieval_method = "Verified Question-Statutory Anchor Lock"
                locked_chunks = list(anchor_lock_chunks)
                locked_chunk_ids = [c["chunk_id"] for c in anchor_lock_chunks]
                issue_id = decomposed_issues[0].issue_id if decomposed_issues else "issue_1"
                multi_issue_locked[issue_id] = list(locked_chunks)
                combined_candidate_chunks = anchor_lock_chunks + [
                    c for c in combined_candidate_chunks if c.get("chunk_id") not in set(locked_chunk_ids)
                ]
        if (
            not locked_chunks
            and route_decision.is_exact_reference()
            and len(decomposed_issues) <= 1
            and len(combined_candidate_chunks) > 0
        ):
            matched_anchor = self.qa_anchor_index.matching_question(resolved_q)
            reviewed_ids = set(matched_anchor.get("reviewed_chunk_ids", [])) if matched_anchor else set()
            reviewed_chunks = [c for c in combined_candidate_chunks if c["chunk_id"] in reviewed_ids]
            locked_chunks = reviewed_chunks if reviewed_chunks else combined_candidate_chunks[:3]
            locked_chunk_ids = [c["chunk_id"] for c in locked_chunks]
            issue_id = decomposed_issues[0].issue_id if decomposed_issues else "issue_1"
            multi_issue_locked[issue_id] = list(locked_chunks)
        if len(decomposed_issues) > 1:
            for iss in decomposed_issues:
                # Search hints may describe a legal threshold, actor or exception.
                # Facts are inferred only from the question and its user-supplied context.
                parse_q = iss.semantic_query
                parsed_iss = self.issue_parser.parse(
                    query=parse_q,
                    issue_id=iss.issue_id,
                    context_facts=self.memory.accumulated_facts,
                    forced_domain=getattr(iss, "domain", None),
                )
                from rag.legal_time import query_event_time
                issue_event = query_event_time(parse_q)
                parsed_iss.applicability_time = issue_event if issue_event.explicit else query_event_time(resolved_q)
                if getattr(iss, "legal_event", "UNKNOWN") != "UNKNOWN":
                    parsed_iss.legal_event = iss.legal_event
                if getattr(iss, "legal_events", []):
                    parsed_iss.legal_events = iss.legal_events
                if getattr(iss, "required_evidence_roles", []):
                    parsed_iss.required_evidence_roles = list(dict.fromkeys(iss.required_evidence_roles))

                cands = multi_issue_candidates.get(iss.issue_id, combined_candidate_chunks)
                sel_res = self.evidence_selector.select_evidence(parsed_iss, cands)
                sel_res, repaired_candidates = self._repair_role_coverage(
                    parsed_iss, sel_res, cands, applicability_query=resolved_q, forbidden=forbidden,
                )
                multi_issue_candidates[iss.issue_id] = repaired_candidates
                selection_results[iss.issue_id] = sel_res
                issue_locked = [sc.raw_chunk for sc in sel_res.locked_evidence_blocks]
                multi_issue_locked[iss.issue_id] = issue_locked
                for sc in sel_res.locked_evidence_blocks:
                    if sc.chunk_id not in locked_chunk_ids:
                        locked_chunk_ids.append(sc.chunk_id)
                        locked_chunks.append(sc.raw_chunk)
            combined_candidate_chunks = fuse_issue_rankings(multi_issue_candidates)
        elif not locked_chunks or used_anchor_lock:
            current_turn_facts = self.memory._extract_facts(norm_q)
            history_facts = (
                self.memory.accumulated_facts
                if _check_followup(norm_q, bool(self.memory.history), self.memory.pending_clarification)
                else {}
            )
            effective_facts = {**history_facts, **current_turn_facts}
            issue_id = decomposed_issues[0].issue_id if decomposed_issues else "issue_1"
            parsed_iss = self.issue_parser.parse(
                query=resolved_q,
                issue_id=issue_id,
                context_facts=effective_facts,
            )
            if decomposed_issues:
                first_iss = decomposed_issues[0]
                if getattr(first_iss, "legal_event", "UNKNOWN") != "UNKNOWN":
                    parsed_iss.legal_event = first_iss.legal_event
                if getattr(first_iss, "legal_events", []):
                    parsed_iss.legal_events = first_iss.legal_events
                if getattr(first_iss, "required_evidence_roles", []):
                    parsed_iss.required_evidence_roles = list(dict.fromkeys(first_iss.required_evidence_roles))

            sel_res = self.evidence_selector.select_evidence(parsed_iss, combined_candidate_chunks)
            sel_res, combined_candidate_chunks = self._repair_role_coverage(
                parsed_iss, sel_res, combined_candidate_chunks, applicability_query=resolved_q, forbidden=forbidden,
            )
            selection_results[issue_id] = sel_res
            if used_anchor_lock:
                # Complement QaAnchorIndex rather than letting it blind EvidenceSelector
                for sc in sel_res.locked_evidence_blocks:
                    if sc.chunk_id not in locked_chunk_ids and len(locked_chunks) < self.context_builder.max_chunks:
                        locked_chunk_ids.append(sc.chunk_id)
                        locked_chunks.append(sc.raw_chunk)
                multi_issue_locked[issue_id] = list(locked_chunks)
            else:
                locked_chunks = [sc.raw_chunk for sc in sel_res.locked_evidence_blocks]
                locked_chunk_ids = list(sel_res.selected_chunk_ids)
                multi_issue_locked[issue_id] = list(locked_chunks)

        t_sel_end = time.perf_counter()
        selection_latency_ms = (t_sel_end - t_sel_start) * 1000

        return {
            "retrieval_method": retrieval_method,
            "combined_candidate_chunks": combined_candidate_chunks,
            "locked_chunks": locked_chunks,
            "locked_chunk_ids": locked_chunk_ids,
            "multi_issue_locked": multi_issue_locked,
            "decomposed_issues": decomposed_issues,
            "case_analysis": case_analysis,
            "selection_results": selection_results,
            "retrieval_latency_ms": retrieval_latency_ms,
            "selection_latency_ms": selection_latency_ms,
        }

    def _generate_and_validate(
        self,
        norm_q: str,
        resolved_q: str,
        route_decision: RouteDecision,
        premise_result: "PremiseGateResult",
        locked_chunks: List[Dict[str, Any]],
        locked_chunk_ids: List[str],
        multi_issue_locked: Dict[str, List[Dict[str, Any]]],
        decomposed_issues: list,
        case_analysis: CaseAnalysisResult,
        selection_results: Dict[str, EvidenceSelectionResult],
        calculation_result: Optional[CalculationResult] = None,
        on_token: Optional[TokenCallback] = None,
        on_stage: Optional[StageCallback] = None,
        attachment_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stage 4: Build context, invoke LLM, parse JSON, validate citations.

        Returns a dict with keys:
            context, raw_llm_output, validated_resp, locked_chunk_ids, llm_latency_ms.
        """
        # Generic statutory constraints: decided from the user's facts and from
        # what retrieval selected, for every question (no per-question scripts).
        constraint_plan: ConstraintPlan = self.constraint_engine.plan(
            query=resolved_q,
            issues=decomposed_issues,
            selected_chunks=locked_chunks,
        )

        coverage_ids = primary_coverage_ids(self.context_builder, resolved_q, locked_chunks) if len(decomposed_issues) == 1 else []
        priority_ids = constraint_plan.priority_chunk_ids + [
            (cid, None) for cid in coverage_ids
            if cid not in {item[0] for item in constraint_plan.priority_chunk_ids}
        ]

        # Build compact statutory evidence blocks ONLY from locked evidence
        context = self.context_builder.build_context(
            retrieved_chunks=locked_chunks,
            multi_issue_candidates=multi_issue_locked if len(decomposed_issues) > 1 else None,
            enforce_statutory_bridge=True,
            expand_siblings=True,
            allow_repealed=("12/2022" in resolved_q or "nghị định 12" in resolved_q.lower()),
            query=resolved_q,
            issue_queries={str(issue.issue_id): issue.semantic_query for issue in decomposed_issues},
            priority_chunk_ids=priority_ids,
            require_corpus_match=True,
        )
        chunk_to_evidence: Dict[str, str] = {b.chunk_id: b.evidence_id for b in context.evidence_blocks}

        # Synchronize statutory bridges added by ContextBuilder into locked_chunk_ids
        for cid in context.available_chunk_ids:
            if cid not in locked_chunk_ids:
                locked_chunk_ids.append(cid)

        # The completeness gate evaluates the exact blocks that survived the
        # context budget, not merely the larger retrieval pool.
        context_issue_map: Dict[str, List[Dict[str, Any]]] = {
            str(getattr(issue, "issue_id", f"issue_{idx}")): []
            for idx, issue in enumerate(decomposed_issues, 1)
        }
        default_issue_id = decomposed_issues[0].issue_id if decomposed_issues else "issue_1"
        for block in context.evidence_blocks:
            owner = block.issue_id
            if owner == "statutory_bridge" or not owner:
                owner = default_issue_id
            if owner not in context_issue_map:
                context_issue_map[owner] = []
            meta = dict(context.chunk_metadata_registry.get(block.chunk_id, {}))
            meta["chunk_id"] = block.chunk_id
            context_issue_map[owner].append(meta)

        if multi_issue_locked:
            for issue_id, locked_list in multi_issue_locked.items():
                if issue_id not in context_issue_map:
                    continue
                existing_cids = {m.get("chunk_id") for m in context_issue_map[issue_id]}
                roots = {str(item["chunk_id"]) for item in locked_list if item.get("chunk_id")}
                for block in context.evidence_blocks:
                    cid = block.chunk_id
                    if cid in existing_cids:
                        continue
                    # A shared article number alone does not make another issue's
                    # clause or point valid support. Share only the locked branch.
                    if any(cid == root or cid.startswith(root + "-") or root.startswith(cid + "-") for root in roots):
                        meta = dict(context.chunk_metadata_registry.get(cid, {}))
                        meta["chunk_id"] = cid
                        context_issue_map[issue_id].append(meta)
                        existing_cids.add(cid)

        evidence_completeness = self.evidence_gate.evaluate(
            issues=decomposed_issues,
            issue_evidence_map=context_issue_map,
            selection_results=selection_results,
        )

        if (
            not locked_chunks
            and not context.available_chunk_ids
            and not premise_result.needs_clarification
            and not route_decision.needs_clarification
        ):
            detail = case_analysis.question_for_missing_facts()
            abstain_msg = detail or ("Tôi chưa tìm được điều khoản điều chỉnh đúng yêu cầu này. "
                                     "Bạn có thể gửi nội dung điều khoản hoặc văn bản mà các bên đang viện dẫn để tôi đối chiếu không?")
            validated = ValidatedResponse(
                raw_answer=abstain_msg,
                final_answer=format_answer_markdown(abstain_msg),
                legal_findings=[],
                cited_chunk_ids=[],
                rejected_chunk_ids=[],
                formatted_citations="",
                needs_clarification=True,
                clarification_question=abstain_msg,
                abstain=True,
                abstain_reason="Insufficient locked evidence",
                is_fully_grounded=False,
            )
            validated.evidence_coverage = evidence_completeness.to_dict()
            validated.case_analysis = case_analysis.to_dict()
            return {
                "context": context,
                "raw_llm_output": "",
                "validated_resp": validated,
                "locked_chunk_ids": locked_chunk_ids,
                "llm_latency_ms": 0.0,
                "evidence_completeness": evidence_completeness,
            }

        # Verified statutory schedules and arithmetic do not need a generative
        # model pass. This avoids both hallucinated numbers and Ollama latency.
        single_issue = len(decomposed_issues) <= 1
        deterministic_answer = (
            grounded_retirement_age_answer(resolved_q, context.available_chunk_ids)
            if single_issue else None
        )
        deterministic_ids = AGE_EVIDENCE_IDS if deterministic_answer else ()
        deterministic_issue = "Tuổi nghỉ hưu sớm"
        if single_issue and not deterministic_answer:
            deterministic_answer = grounded_support_answer(resolved_q, context.available_chunk_ids)
            deterministic_ids = SUPPORT_EVIDENCE_IDS if deterministic_answer else ()
            deterministic_issue = "Hỗ trợ đóng BHXH tự nguyện"
        if single_issue and not deterministic_answer:
            deterministic_answer = grounded_multisite_answer(resolved_q, context.available_chunk_ids)
            deterministic_ids = MULTISITE_EVIDENCE_IDS if deterministic_answer else ()
            deterministic_issue = "Thẩm quyền hồ sơ lao động nước ngoài làm việc tại nhiều tỉnh"
        if single_issue and not deterministic_answer:
            deterministic_answer = grounded_workplace_lockout_answer(resolved_q, context.available_chunk_ids)
            deterministic_ids = LOCKOUT_EVIDENCE_IDS if deterministic_answer else ()
            deterministic_issue = "Đóng cửa tạm thời nơi làm việc khi đình công"
        if single_issue and not deterministic_answer:
            deterministic_answer = grounded_de_facto_labor_contract_answer(
                resolved_q, context.available_chunk_ids
            )
            deterministic_ids = SERVICE_CONTRACT_EVIDENCE_IDS if deterministic_answer else ()
            deterministic_issue = "Hợp đồng lao động thực chất (Điều 13 BLLĐ 2019)"
        if deterministic_answer:
            registry = context.chunk_metadata_registry
            self.qa_anchor_index._load()
            for cid in deterministic_ids:
                if cid not in registry and self.qa_anchor_index._by_id:
                    chunk = self.qa_anchor_index._by_id.get(cid)
                    if chunk:
                        registry[cid] = chunk
            cited_ids = [cid for cid in deterministic_ids if cid in registry]
            citations = context.evidence_mapper.format_citations_from_metadata(
                [registry[cid] for cid in cited_ids]
            )
            validated = ValidatedResponse(
                raw_answer=deterministic_answer,
                final_answer=format_answer_markdown(deterministic_answer) + "\n\n" + citations,
                legal_findings=[LegalFinding(
                    issue_id=decomposed_issues[0].issue_id if decomposed_issues else "issue_1",
                    issue=deterministic_issue,
                    finding=deterministic_answer,
                    supporting_chunk_ids=cited_ids,
                )],
                cited_chunk_ids=cited_ids,
                rejected_chunk_ids=[],
                formatted_citations=citations,
                is_fully_grounded=True,
            )
            validated.evidence_coverage = evidence_completeness.to_dict()
            validated.case_analysis = case_analysis.to_dict()
            return {
                "context": context,
                "raw_llm_output": "[deterministic statutory calculation]",
                "validated_resp": validated,
                "locked_chunk_ids": locked_chunk_ids,
                "llm_latency_ms": 0.0,
                "evidence_completeness": evidence_completeness,
            }

        # Check effective clarification facts (including current turn's facts such as contract_term)
        has_hist_now = bool(self.memory.history)
        is_fup_now = _check_followup(norm_q, has_hist_now, self.memory.pending_clarification)
        effective_mem_facts = {
            **(self.memory.accumulated_facts if is_fup_now else {}),
            **self.memory._extract_facts(norm_q),
            **self.memory._extract_facts(resolved_q),
        }
        user_has_facts = self.memory.has_clarification_facts(extra_facts=effective_mem_facts)

        calc_context_parts: List[str] = []
        if calculation_result is not None:
            calc_context_parts.append(f"{getattr(calculation_result, 'total_amount', 0):,.0f} VNĐ")
            calc_context_parts.append(str(getattr(calculation_result, "explanation", "") or ""))
            calc_context_parts.extend(str(x) for x in (getattr(calculation_result, "breakdown", None) or []))
        calc_context_str = "\n".join(p for p in calc_context_parts if p)
        validation_query_text = "\n".join(
            p for p in (norm_q, resolved_q, attachment_context or "") if p
        )

        # Construct Prompt
        conv_summary = (
            self.memory.get_history_summary()
            if is_fup_now
            else "Không có ngữ cảnh liên quan; trả lời câu hỏi hiện tại."
        )
        user_prompt = build_user_prompt(
            query=norm_q,
            context_str=context.prompt_context,
            history_summary=conv_summary,
            needs_clarification_hint=bool(
                route_decision.needs_clarification
                and not user_has_facts
                and not premise_result.is_sufficient
            ),
            clarification_reason_hint=route_decision.clarification_reason or "",
            decomposed_issues=decomposed_issues if len(decomposed_issues) > 1 else None,
            calculation_result=calculation_result,
            case_analysis=case_analysis,
            evidence_completeness=evidence_completeness,
            constraint_block=self.constraint_engine.prompt_block(constraint_plan, chunk_to_evidence),
            attachment_context=attachment_context,
        )

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        # Stream model output into a private buffer when supported. Validate the
        # complete JSON before emitting the answer through on_token; partial
        # legal conclusions must never reach the UI as an unchecked draft.
        t_llm_start = time.perf_counter()
        try:
            llm: Any = self.llm_manager.get_llm()
            raw_llm_output = _read_model_answer(llm, messages, stream=on_token is not None)
        except (TransportError, RequestException, ConnectionError, TimeoutError, FileNotFoundError, ResponseError) as exc:
            logger.warning("Local model transport failed: %s", type(exc).__name__)
            message = ("Mô hình cục bộ chưa phản hồi hoặc kết nối bị gián đoạn. "
                       "Chưa có kết luận pháp lý cho câu hỏi này. Vui lòng thử lại sau khi kiểm tra dịch vụ Ollama.")
            if isinstance(exc, FileNotFoundError) or (isinstance(exc, ResponseError) and exc.status_code == 404):
                message = ("Ollama chưa có mô hình đã cấu hình. Hãy kiểm tra mô hình bằng lệnh `ollama list`. "
                           "Chưa có kết luận pháp lý cho câu hỏi này.")
            failed = ValidatedResponse(
                raw_answer=message, final_answer=message, cited_chunk_ids=[], rejected_chunk_ids=[],
                formatted_citations="", legal_findings=[], is_fully_grounded=False,
                abstain=True, abstain_reason="Local model unavailable",
            )
            failed.evidence_coverage = evidence_completeness.to_dict()
            failed.case_analysis = case_analysis.to_dict()
            _safe_emit(on_token, message)
            return {
                "context": context, "raw_llm_output": "", "validated_resp": failed,
                "locked_chunk_ids": locked_chunk_ids,
                "llm_latency_ms": (time.perf_counter() - t_llm_start) * 1000,
                "evidence_completeness": evidence_completeness,
            }
        t_llm_end = time.perf_counter()
        llm_latency_ms = (t_llm_end - t_llm_start) * 1000

        # Parse structured JSON output
        parsed_answer: LegalAnswer = self.validator.parse_llm_json(raw_llm_output)

        # Enforce clarification flag only if query was ambiguous AND no clarification facts exist in memory/current turn
        from rag.query_processor import is_scenario_or_legal_consultation
        is_scenario = is_scenario_or_legal_consultation(norm_q, raw_query=resolved_q)
        if (
            is_scenario
            or (user_has_facts and premise_result.is_sufficient)
            or route_decision.is_exact_reference()
            or (premise_result.is_sufficient and not route_decision.needs_clarification and not premise_result.needs_clarification)
        ):
            # Scenario/consultation, exact reference, or sufficient premise -> MUST ANSWER, DO NOT CLARIFY
            parsed_answer.needs_clarification = False
            parsed_answer.clarification_question = None
        elif route_decision.needs_clarification and not user_has_facts and not parsed_answer.needs_clarification and not parsed_answer.abstain:
            parsed_answer.needs_clarification = True
            if not parsed_answer.clarification_question:
                parsed_answer.clarification_question = route_decision.clarification_reason or (
                    "Bạn đang thử việc ở vị trí/công việc nào? "
                    "Nếu biết, hãy cho tôi biết vị trí đó yêu cầu trình độ chuyên môn ở mức nào: "
                    "người quản lý doanh nghiệp, cao đẳng trở lên, trung cấp/kỹ thuật hay nhóm công việc khác?"
                )

        # Validate citations & Backend Citation Ownership using EvidenceMapper
        validated_resp: ValidatedResponse = self.validator.validate_and_format(
            legal_answer=parsed_answer,
            available_chunk_ids=context.available_chunk_ids,
            chunk_registry=context.chunk_metadata_registry,
            evidence_mapper=context.evidence_mapper,
            locked_chunk_ids=locked_chunk_ids,
            issue_evidence_map={
                issue_id: [str(item.get("chunk_id")) for item in chunks if item.get("chunk_id")]
                for issue_id, chunks in context_issue_map.items()
            },
            expected_issues=decomposed_issues,
            unsupported_issue_ids=evidence_completeness.unsupported_issue_ids,
            case_analysis=case_analysis,
            query_text=validation_query_text,
            calculator_context=calc_context_str,
        )
        validated_resp.evidence_coverage = evidence_completeness.to_dict()
        validated_resp.case_analysis = case_analysis.to_dict()

        # Retry for substantive statutory violations or entailment/numeric grounding failures.
        expand_overview = validated_resp.is_fully_grounded and needs_overview_expansion(
            resolved_q, self._answer_body(validated_resp.final_answer), len(context.evidence_blocks),
            evidence_complete=overview_evidence_is_complete(context.evidence_blocks, parsed_answer.evidence_ids),
        )
        entailment_failed = bool(
            not validated_resp.is_fully_grounded
            and validated_resp.abstain_reason
            and not validated_resp.abstain
        )
        missing = set(validated_resp.unresolved_issue_ids)
        repairable = [item for item in evidence_completeness.issues
                      if len(decomposed_issues) > 1 and item.issue_id in missing and item.can_conclude
                      and context_issue_map.get(item.issue_id)]
        revision_attempted = revision_accepted = False
        if (
            (not constraint_plan.is_empty or expand_overview or entailment_failed or repairable)
            and not parsed_answer.out_of_scope
            and not parsed_answer.needs_clarification
            and (validated_resp.cited_chunk_ids or repairable)
        ):
            violations = self.constraint_engine.audit(
                constraint_plan, self._constraint_claims(validated_resp), chunk_to_evidence,
            )
            if violations or entailment_failed or repairable:
                logger.info(
                    "Answer correction: constraints=%s, entailment_failed=%s, expand_overview=%s",
                    [v.check.check_id for v in violations],
                    entailment_failed,
                    expand_overview,
                )
                try:
                    correction_parts: List[str] = []
                    if repairable:
                        correction_parts.append("Hãy giữ các ý đã có căn cứ và bổ sung những ý bị bỏ sót sau. "
                                                "Mỗi ý chỉ dùng các đoạn nguồn ghi bên cạnh.")
                        for item in repairable:
                            ids = [chunk_to_evidence[row["chunk_id"]] for row in context_issue_map[item.issue_id]]
                            correction_parts.append(f"{item.issue_id} — {item.issue_text} ({', '.join(ids)})")
                    if violations:
                        correction_parts.append(
                            self.constraint_engine.correction_message(
                                violations, chunk_to_evidence, self._constraint_claims(validated_resp),
                            )
                        )
                    if entailment_failed and validated_resp.abstain_reason:
                        correction_parts.append(
                            f"CẢNH BÁO KIỂM ĐỊNH CĂN CỨ: {validated_resp.abstain_reason} "
                            "Hãy viết lại câu trả lời bám sát tuyệt đối các khối [E...]: giữ nguyên mức 'có thể/thỏa thuận' (không đổi thành 'chắc chắn/bắt buộc/đương nhiên'), "
                            "nêu đầy đủ điều kiện và ngoại lệ ('trừ trường hợp...'), không đảo phủ định, xác định đúng chủ thể áp dụng, "
                            "chỉ dẫn [E...] điều chỉnh đúng vấn đề đang kết luận (nếu thiếu dữ kiện thì yêu cầu bổ sung hoặc giới hạn kết luận), "
                            "và xóa bỏ mọi con số tiền tệ không xuất hiện trong [E...] hoặc [KẾT QUẢ TÍNH TOÁN ĐÃ KHÓA]."
                        )
                    if expand_overview:
                        correction_parts.append(OVERVIEW_EXPLANATION_INSTRUCTION)
                        _safe_emit(on_stage, "generate", "Đang bổ sung giải thích từ các căn cứ đã đối chiếu…")
                    correction = "\n\n".join(correction_parts) or (
                        "Câu trả lời trên quá sơ lược, chưa giải thích các quy định đã được cung cấp."
                    )
                    retry_messages = messages + [
                        AIMessage(content=raw_llm_output),
                        HumanMessage(content=correction),
                    ]
                    t_retry = time.perf_counter()
                    revision_attempted = True
                    retry_raw = _read_model_answer(llm, retry_messages, stream=on_token is not None)
                    llm_latency_ms += (time.perf_counter() - t_retry) * 1000
                    retry_parsed: LegalAnswer = self.validator.parse_llm_json(retry_raw)
                    retry_parsed.needs_clarification = False
                    retry_parsed.clarification_question = None
                    retry_validated: ValidatedResponse = self.validator.validate_and_format(
                        legal_answer=retry_parsed,
                        available_chunk_ids=context.available_chunk_ids,
                        chunk_registry=context.chunk_metadata_registry,
                        evidence_mapper=context.evidence_mapper,
                        locked_chunk_ids=locked_chunk_ids,
                        issue_evidence_map={
                            issue_id: [str(item.get("chunk_id")) for item in chunks if item.get("chunk_id")]
                            for issue_id, chunks in context_issue_map.items()
                        },
                        expected_issues=decomposed_issues,
                        unsupported_issue_ids=evidence_completeness.unsupported_issue_ids,
                        case_analysis=case_analysis,
                        query_text=validation_query_text,
                        calculator_context=calc_context_str,
                    )
                    retry_violations = self.constraint_engine.audit(
                        constraint_plan, self._constraint_claims(retry_validated), chunk_to_evidence,
                    )
                    retry_entailment_failed = bool(
                        not retry_validated.is_fully_grounded
                        and retry_validated.abstain_reason
                        and not retry_validated.abstain
                    )
                    improved_explanation = (
                        expand_overview and retry_validated.is_fully_grounded
                        and not needs_overview_expansion(
                            resolved_q, self._answer_body(retry_validated.final_answer), len(context.evidence_blocks),
                            evidence_complete=overview_evidence_is_complete(context.evidence_blocks, retry_parsed.evidence_ids),
                        )
                    )
                    remaining = set(retry_validated.unresolved_issue_ids)
                    previous_checks = {v.check.check_id for v in violations}
                    remaining_checks = {v.check.check_id for v in retry_violations}
                    if (retry_validated.cited_chunk_ids and not retry_validated.abstain
                        and not retry_validated.needs_clarification and not retry_validated.phantom_citations
                        and not retry_validated.rejected_chunk_ids and remaining <= missing
                        and remaining_checks <= previous_checks and (not retry_entailment_failed or entailment_failed)
                        and (remaining < missing or remaining_checks < previous_checks
                             or (entailment_failed and not retry_entailment_failed) or improved_explanation)
                    ):
                        revision_accepted = True
                        retry_validated.evidence_coverage = evidence_completeness.to_dict()
                        retry_validated.case_analysis = case_analysis.to_dict()
                        validated_resp = retry_validated
                        raw_llm_output = retry_raw
                        parsed_answer = retry_parsed
                        violations = retry_violations
                        entailment_failed = retry_entailment_failed
                except Exception as exc:  # pragma: no cover - never lose the first answer
                    logger.warning("Constraint regeneration failed: %s", exc)

            if violations or entailment_failed:
                # A correct quote below a failed conclusion cannot repair that conclusion.
                # Rebuild the body and its per-issue citations together from the locked evidence.
                allowed = set(locked_chunk_ids)
                cited = set(validated_resp.cited_chunk_ids)
                required = {cid for finding in violations for cid in finding.check.inject_ids}
                safe_blocks = [b for b in context.evidence_blocks if b.chunk_id in allowed and b.chunk_id in (cited | required)]
                if not safe_blocks:
                    safe_blocks = [b for b in context.evidence_blocks if b.chunk_id in allowed]
                usable = {b.chunk_id for b in safe_blocks}
                if (len(decomposed_issues) == 1 and violations
                        and all(f.by_query and f.check.safe_conclusion and set(f.check.inject_ids) <= usable for f in violations)):
                    safe_blocks = [b for b in safe_blocks if b.chunk_id in required]
                    safe_outline = "\n\n".join(f.check.safe_conclusion for f in violations)
                else:
                    safe_outline = (
                        complete_source_guide(self.context_builder, resolved_q, safe_blocks)
                        if len(decomposed_issues) == 1 else None
                    ) or grounded_overview(safe_blocks)
                safe_issue_id = str(decomposed_issues[0].issue_id) if decomposed_issues else "issue_1"
                safe_issue_txt = str(decomposed_issues[0].raw_issue_text) if decomposed_issues else resolved_q
                safe_findings = [LegalFinding(
                    issue_id=safe_issue_id,
                    issue=safe_issue_txt,
                    finding=safe_outline,
                    evidence_ids=[b.evidence_id for b in safe_blocks],
                )]
                if len(decomposed_issues) > 1:
                    safe_findings = []
                    for issue in decomposed_issues:
                        owner = str(issue.issue_id)
                        owned_ids = {str(item.get("chunk_id")) for item in context_issue_map.get(owner, [])}
                        owned_blocks = [b for b in context.evidence_blocks if b.chunk_id in owned_ids]
                        if owner in evidence_completeness.unsupported_issue_ids:
                            owned_blocks = []
                        safe_findings.append(LegalFinding(
                            issue_id=owner,
                            issue=str(issue.raw_issue_text),
                            finding=(
                                grounded_overview(owned_blocks) if owned_blocks
                                else "Chưa đủ căn cứ trong cơ sở dữ liệu để kết luận vấn đề này."
                            ),
                            evidence_ids=[b.evidence_id for b in owned_blocks],
                        ))
                    safe_outline = self.validator.synthesize_answer_from_findings(safe_findings)
                safe_validated = self.validator.validate_and_format(
                    legal_answer=LegalAnswer(
                        answer=safe_outline,
                        findings=safe_findings,
                    ),
                    available_chunk_ids=context.available_chunk_ids,
                    chunk_registry=context.chunk_metadata_registry,
                    evidence_mapper=context.evidence_mapper,
                    locked_chunk_ids=locked_chunk_ids,
                    issue_evidence_map={
                        owner: [str(item["chunk_id"]) for item in chunks if item.get("chunk_id")]
                        for owner, chunks in context_issue_map.items()
                    },
                    expected_issues=decomposed_issues,
                    unsupported_issue_ids=evidence_completeness.unsupported_issue_ids,
                    case_analysis=case_analysis,
                    query_text=validation_query_text,
                    calculator_context=calc_context_str,
                )
                safe_validated.evidence_coverage = evidence_completeness.to_dict()
                safe_validated.case_analysis = case_analysis.to_dict()
                validated_resp = safe_validated

        # If the single-issue overview is still merely a signpost, present the
        # verified provisions as a readable outline. This uses source text only
        # and passes the same validator; an unsafe retry is never promoted.
        from rag.query_processor import is_scenario_or_legal_consultation
        is_scenario_for_guide = is_scenario_or_legal_consultation(resolved_q)
        source_guide = (
            complete_source_guide(self.context_builder, resolved_q, context.evidence_blocks)
            if len(decomposed_issues) == 1
            else None
        )
        explanation_only = self._answer_body(validated_resp.final_answer)
        cited_blocks = [b for b in context.evidence_blocks if b.chunk_id in validated_resp.cited_chunk_ids]
        alternate = None
        alternate_blocks = []
        if len(decomposed_issues) == 1 and validated_resp.is_fully_grounded and source_guide is None:
            if len(cited_blocks) == 1:
                block = cited_blocks[0]
                excluded = scoped_exclusion(resolved_q, block.content, str(block.article_number), str(block.clause_number))
                alternate = ((f"{excluded} [{block.evidence_id}]." if excluded else None)
                             or prior_completion(resolved_q, block)
                             or complete_rate_basis(resolved_q, explanation_only, block)
                             or scoped_statutory_alternative(resolved_q, explanation_only, block))
                alternate_blocks = [block]
            if not alternate and len({(b.document_no, b.article_number) for b in cited_blocks}) == 1:
                readings = [(block, reading) for block in cited_blocks
                            if (reading := complete_joint_entitlement(resolved_q, explanation_only, block))]
                if len(readings) == 1:
                    block, alternate = readings[0]
                    alternate_blocks = [block]
            if not alternate:
                repaired = complete_listed_condition(resolved_q, explanation_only, cited_blocks, context.evidence_blocks)
                if repaired:
                    alternate, alternate_blocks = repaired
        source_guide = source_guide or alternate
        thin_guided_answer = bool(source_guide and (
            len(explanation_only.split()) < 120
            or not validated_resp.is_fully_grounded
        ))
        if (
            len(decomposed_issues) == 1
            and (validated_resp.is_fully_grounded or source_guide is not None)
            and (not is_scenario_for_guide or source_guide is not None)
            and (not validated_resp.abstain or source_guide is not None)
            and not validated_resp.needs_clarification
            and (thin_guided_answer or needs_overview_expansion(
                resolved_q, self._answer_body(validated_resp.final_answer), len(context.evidence_blocks),
                evidence_complete=overview_evidence_is_complete(context.evidence_blocks, parsed_answer.evidence_ids),
            ))
        ):
            # A terse model answer may itself cite only part of the required
            # statute. Include the plan's provisions already in this context;
            # the same validator below still checks their identity and ownership.
            overview_chunk_ids = set(validated_resp.cited_chunk_ids)
            overview_chunk_ids.update(cid for cid, _ in constraint_plan.priority_chunk_ids)
            overview_chunk_ids.update(coverage_ids)
            if source_guide is not None:
                overview_chunk_ids.update(b.chunk_id for b in context.evidence_blocks)
            source_blocks = alternate_blocks if alternate else [b for b in context.evidence_blocks if b.chunk_id in overview_chunk_ids]
            outline = alternate or complete_source_guide(self.context_builder, resolved_q, source_blocks) or grounded_overview(source_blocks)
            issue_id = str(decomposed_issues[0].issue_id)
            detailed = self.validator.validate_and_format(
                legal_answer=LegalAnswer(answer=outline, findings=[LegalFinding(
                    issue_id=issue_id, issue=str(decomposed_issues[0].raw_issue_text),
                    finding=outline, evidence_ids=[b.evidence_id for b in source_blocks],
                )]),
                available_chunk_ids=context.available_chunk_ids,
                chunk_registry=context.chunk_metadata_registry,
                evidence_mapper=context.evidence_mapper,
                locked_chunk_ids=locked_chunk_ids,
                issue_evidence_map={
                    owner: [str(item['chunk_id']) for item in chunks if item.get('chunk_id')]
                    for owner, chunks in context_issue_map.items()
                },
                expected_issues=decomposed_issues,
                unsupported_issue_ids=evidence_completeness.unsupported_issue_ids,
                case_analysis=case_analysis,
                query_text=validation_query_text,
                calculator_context=calc_context_str,
            )
            if detailed.is_fully_grounded and not self.constraint_engine.audit(
                constraint_plan, self._constraint_claims(detailed), chunk_to_evidence,
            ):
                detailed.evidence_coverage = evidence_completeness.to_dict()
                detailed.case_analysis = case_analysis.to_dict()
                validated_resp = detailed

        if (not validated_resp.is_fully_grounded and not validated_resp.needs_clarification
                and not self._retain_verified_issues(validated_resp, decomposed_issues, context_issue_map,
                                                     context, constraint_plan, case_analysis)):
            # A detected unsupported conclusion must not survive with a badge.
            detail = case_analysis.question_for_missing_facts()
            message = detail or ("Tôi chưa xác minh được quy định áp dụng cho yêu cầu này. "
                                 "Bạn có thể gửi phần văn bản hoặc quyết định liên quan để tôi đối chiếu không?")
            validated_resp.final_answer = message
            validated_resp.raw_answer = message
            validated_resp.abstain = True
            validated_resp.needs_clarification = True
            validated_resp.clarification_question = message
            validated_resp.cited_chunk_ids = []
            validated_resp.formatted_citations = ""
            validated_resp.legal_findings = []
        if validated_resp.cited_chunk_ids and not validated_resp.abstain and not validated_resp.needs_clarification:
            quoted = full_cited_provisions(self.context_builder, context, validated_resp.cited_chunk_ids, query=resolved_q)
            if quoted:
                body = self._answer_body(validated_resp.final_answer)
                validated_resp.verbatim_legal_text = verbatim_provisions(quoted)
                if requests_verbatim(norm_q):
                    validated_resp.final_answer = (body.rstrip() + '\n\n### Nguyên văn điều khoản được viện dẫn\n\n'
                                                   + validated_resp.verbatim_legal_text + '\n\n'
                                                   + validated_resp.formatted_citations)

        validated_resp.final_answer = present_answer(validated_resp.final_answer, norm_q)
        if revision_attempted:
            validated_resp.evidence_coverage["revision_accepted"] = revision_accepted
        _safe_emit(on_token, self._answer_body(validated_resp.final_answer))
        return {
            "context": context,
            "raw_llm_output": raw_llm_output,
            "validated_resp": validated_resp,
            "locked_chunk_ids": locked_chunk_ids,
            "llm_latency_ms": llm_latency_ms,
            "evidence_completeness": evidence_completeness,
        }

    # -------------------------------------------------------------------------
    # Public orchestrator
    # -------------------------------------------------------------------------

    _NUMERIC_CALC_MISSING_FIELDS: Set[str] = {
        "hourly_salary",
        "standard_monthly_hours",
        "hours",
        "day_type",
        "daytime_overtime",
        "avg_salary",
        "avg_salary_6m",
        "preceding_salary",
        "monthly_salary",
        "sick_days",
        "contribution_years",
        "total_contribution_months",
        "contribution_periods",
        "worked_months",
        "insured_months",
        "paid_months",
        "impairment_percent",
        "years_insured",
        "gender",
        "region",
        "previous_child_alive",
        "reference_date",
    }

    def run(
        self,
        question: str,
        update_memory: bool = True,
        on_stage: Optional[StageCallback] = None,
        on_token: Optional[TokenCallback] = None,
        attachment_context: Optional[str] = None,
    ) -> ChainExecutionResult:
        """Executes the full deterministic RAG pipeline.

        Pipeline stages:
            0. Normalize input → early return if empty.
            1. Route → early return if out-of-scope.
            2. Material Premise Gate → early return if clarification needed.
            3. Retrieve & Select → decompose, retrieve, filter, score, lock evidence.
            4. Generate & Validate → build context, invoke LLM, parse JSON, validate citations.

        Args:
            question: Raw user question string.
            update_memory: Whether to commit this turn to short-term memory.
            on_stage: Optional UI callback (stage_key, label) fired as stages start.
            on_token: Optional UI callback receiving the validated answer body.
                Model streaming is buffered until validation completes.
            attachment_context: Optional bounded user-uploaded document text injected
                into the generation prompt without polluting routing or embeddings.

        Returns:
            ChainExecutionResult with validated legal answer and full telemetry.
        """
        t0 = time.perf_counter()

        # Stage 0: Normalize
        norm_q = without_administrative_preamble(normalize_query(question))
        if not norm_q:
            return self._handle_empty_query(question)

        # Stage 0b: Conversational fast-track. Checked on the raw turn BEFORE
        # memory resolution, which would otherwise append legal context to
        # "cảm ơn" and make it look like a legal question.
        has_hist = bool(self.memory.history)
        smalltalk = detect_smalltalk(question, has_history=has_hist)
        if smalltalk is not None:
            return self._handle_smalltalk(question, norm_q, smalltalk, t0)

        colloquial_q = normalize_colloquial_vietnamese(norm_q)

        # Stage 0c: Instant Out-of-Scope fast-track BEFORE follow-up LLM rewrite or retrieval.
        from rag.personal_entitlements import personal_entitlement
        personal = None if attachment_context else personal_entitlement(question, self.context_builder, self.memory.pending_question)
        balance = None if attachment_context else leave_balance(question, self.memory.leave_ledger)
        # A labelled correction can omit the original topic ("tôi đã dùng 6 ngày").
        # Keep the router's off-topic checks and the employee's original wording.
        route_input = f"{colloquial_q} (phép năm)" if balance and self.memory.leave_ledger is not None else colloquial_q
        confirmed = None
        if not attachment_context and self.memory.pending_question:
            from rag.overtime_rates import holiday_nationality_reply
            from rag.shift_rest import shift_day_reply
            pending = self.memory.pending_question
            confirmed = holiday_nationality_reply(question, pending, self.context_builder) or shift_day_reply(question, pending)
            if confirmed:
                route_input = pending
        if personal and self.memory.pending_question:
            label = "tuổi nghỉ hưu" if "retirement" in personal.key else "phép năm"
            route_input = f"{route_input} ({label})"
        raw_route = self.router.route(route_input, has_history=has_hist)
        if raw_route.strategy == "out_of_scope":
            if CAN_THO_OFFICIAL_GROUNDING:
                official = try_cantho_official_grounding(colloquial_q, self.qa_anchor_index)
                if official:
                    return self._handle_cantho_official(
                        question, norm_q, colloquial_q, raw_route, official, update_memory, t0,
                    )
            return self._handle_out_of_scope(question, norm_q, colloquial_q, raw_route)

        from rag.legal_time import query_event_time
        event_time = query_event_time(colloquial_q)
        if event_time.error:
            if balance and balance[0] and balance[0].exact_chunk_ids and event_time.start < event_time.end:
                # Separate sick days and annual leave can name different dates. Both rules must
                # still cover the entire interval before the supplied balance can be calculated.
                period = f"trong giai đoạn từ {event_time.start:%d/%m/%Y} đến {event_time.end:%d/%m/%Y}"
                topic = replace(balance[0], applicability_query=period)
                answer = self._complete_provision_answer(question, colloquial_q, raw_route, update_memory, t0,
                                                         on_token, topic, method="Verified annual leave balance")
                if answer:
                    return answer
            # Counting absences, the hearing and the dismissal naturally involve
            # different dates. Only use rules verified for the entire common month.
            if (not attachment_context and event_time.start < event_time.end
                    and (event_time.start.year, event_time.start.month) == (event_time.end.year, event_time.end.month)):
                month = f"tháng {event_time.start.month}/{event_time.start.year}"
                covered = self._statutory_lookup(question, colloquial_q, raw_route, update_memory, t0, on_token,
                                                 absence_month=month)
                if covered:
                    return covered
            return self._handle_validity_gap(question, raw_route, event_time.error, update_memory=update_memory)
        _safe_emit(on_stage, "analyze", "Đang phân tích câu hỏi và ngữ cảnh hội thoại…")
        separate_questions = []
        if not attachment_context and not self.memory.pending_clarification and not event_time.explicit:
            candidates = IssueDecomposer.standalone_questions(question)
            if candidates and all(self.router.route(part, has_history=False).strategy != "out_of_scope" for part in candidates):
                separate_questions = candidates
        if personal and not separate_questions:
            result = self._complete_provision_answer(question, colloquial_q, raw_route, update_memory, t0, on_token, personal)
            if result:
                return result
        # Use only amounts stated by the employee, before a generic legal overview
        # or a follow-up rewrite can lose the decimal separator or change the case.
        if confirmed:
            result = self._complete_provision_answer(question, colloquial_q, raw_route, update_memory, t0, on_token, confirmed)
            if result:
                return result
        if balance and not separate_questions:
            balance_topic, missing_detail = balance
            if missing_detail:
                return self._handle_validity_gap(question, raw_route, missing_detail, update_memory=update_memory)
            if balance_topic:
                result = self._complete_provision_answer(question, colloquial_q, raw_route, update_memory, t0, on_token,
                                                        balance_topic, method="Verified annual leave balance")
                if result:
                    return result
        # Complete source quotations need no token-by-token model rewrite.
        lookup = (None if attachment_context else
                  self._statutory_lookup(question, colloquial_q, raw_route, update_memory, t0, on_token,
                                         separate_questions=separate_questions))
        if lookup is not None:
            _safe_emit(on_stage, "validate", "Đã trích đầy đủ các điều khoản từ văn bản gốc.")
            return lookup
        resolved_q, followup_standalone = self._resolve_followup(colloquial_q, on_stage)

        # Stage 1: Route
        route_decision = self.router.route(resolved_q, has_history=has_hist)
        if CAN_THO_OFFICIAL_GROUNDING:
            official = try_cantho_official_grounding(resolved_q, self.qa_anchor_index)
            if official:
                return self._handle_cantho_official(
                    question, norm_q, resolved_q, route_decision, official, update_memory, t0,
                )
        if route_decision.strategy == "out_of_scope":
            return self._handle_out_of_scope(question, norm_q, resolved_q, route_decision)

        from rag.internal_rules import source_gap as internal_rule_source_gap
        registration_gap = internal_rule_source_gap(resolved_q, self.context_builder._get_chunk_by_id)
        if registration_gap:
            return self._handle_validity_gap(question, route_decision, registration_gap, update_memory=update_memory)

        from rag.voluntary_formulas import voluntary_formula_reading
        formula = voluntary_formula_reading(resolved_q, self.context_builder)
        if formula is not None:
            if formula.clarification:
                return self._handle_validity_gap(question, route_decision, formula.clarification, update_memory=update_memory)
            formula_answer = self._complete_provision_answer(
                question, resolved_q, route_decision, update_memory, t0, on_token, formula.topic,
                method="Verified symbolic BHXH formula reading",
            )
            if formula_answer is not None:
                return formula_answer
            return self._handle_validity_gap(question, route_decision, "Thiếu công thức đã kiểm chứng để giải thích.", update_memory=update_memory)

        from rag.social_insurance_boundaries import social_insurance_boundaries
        insurance_boundary = social_insurance_boundaries(resolved_q, self.context_builder)
        if insurance_boundary is not None:
            if insurance_boundary.clarification:
                return self._handle_validity_gap(question, route_decision, insurance_boundary.clarification, update_memory=update_memory)
            insurance_answer = self._complete_provision_answer(
                question, resolved_q, route_decision, update_memory, t0, on_token, insurance_boundary.topic,
                method="Verified BHXH conditions and exclusions from applicable provisions",
            )
            if insurance_answer is not None:
                return insurance_answer
            return self._handle_validity_gap(question, route_decision, "Thiếu điều khoản BHXH đã đối chiếu để kết luận.", update_memory=update_memory)

        from rag.probation_duration import probation_duration
        probation = probation_duration(resolved_q, self.context_builder)
        if probation is not None:
            if probation.clarification:
                return self._handle_validity_gap(question, route_decision, probation.clarification, update_memory=update_memory)
            probation_answer = self._complete_provision_answer(
                question, resolved_q, route_decision, update_memory, t0, on_token, probation.topic,
                method="Verified probation duration from job requirement and applicable source",
            )
            if probation_answer is not None:
                return probation_answer
            return self._handle_validity_gap(question, route_decision, "Thiếu căn cứ đầy đủ để xác định thời gian thử việc.", update_memory=update_memory)

        from rag.maternity_duration import birth_leave_duration
        birth_leave = birth_leave_duration(resolved_q, self.context_builder)
        if birth_leave is not None:
            if birth_leave.topic is None and birth_leave.clarification:
                return self._handle_validity_gap(question, route_decision, birth_leave.clarification, update_memory=update_memory)
            calculated_birth_leave = self._complete_provision_answer(
                question, resolved_q, route_decision, update_memory and not birth_leave.clarification, t0, on_token, birth_leave.topic,
                method="Verified birth-leave duration by parent and event date",
            )
            if calculated_birth_leave is not None:
                if birth_leave.clarification:
                    answer = calculated_birth_leave.validated_response
                    answer.needs_clarification = True
                    answer.clarification_question = birth_leave.clarification
                    if update_memory:
                        self.memory.add_turn(question, answer.final_answer, needs_clarification=True)
                return calculated_birth_leave
            return self._handle_validity_gap(question, route_decision, "Thiếu căn cứ đầy đủ để xác định thời gian nghỉ sinh.", update_memory=update_memory)

        from rag.penalty_lookup import assess_penalty
        penalty = assess_penalty(resolved_q, self.context_builder)
        if penalty is not None:
            if penalty.clarification:
                return self._handle_validity_gap(question, route_decision, penalty.clarification, update_memory=update_memory)
            if penalty.topic is not None:
                calculated_penalty = self._complete_provision_answer(
                    question, resolved_q, route_decision, update_memory, t0, on_token, penalty.topic,
                    method="Verified source-backed sanction range",
                )
                if calculated_penalty is not None:
                    return calculated_penalty
                return self._handle_validity_gap(question, route_decision,
                    "Chưa đủ toàn văn điều khoản xử phạt đã kiểm chứng để tính tiền phạt cho trường hợp này.", update_memory=update_memory)

        # Stage 2: Material Premise Gate
        current_turn_facts = self.memory._extract_facts(colloquial_q)
        history_facts = (
            self.memory.accumulated_facts
            if _check_followup(colloquial_q, has_hist, self.memory.pending_clarification)
            else {}
        )
        effective_facts = {**history_facts, **current_turn_facts}
        parsed_issue_gate = self.issue_parser.parse(
            query=resolved_q, issue_id="ISSUE_1", context_facts=effective_facts,
        )
        premise_result = self.premise_gate.evaluate(parsed_issue_gate, context_facts=effective_facts)

        from rag.query_processor import is_scenario_or_legal_consultation
        is_scenario = is_scenario_or_legal_consultation(resolved_q, raw_query=question)
        if is_scenario:
            premise_result.needs_clarification = False
            premise_result.clarification_question = None
            premise_result.clarification_options = []
            premise_result.is_sufficient = True

        calc_result = BenefitCalculator.extract_and_calculate(resolved_q, effective_facts)
        from rag.calculation_grounding import calculation_topic

        calc_topic = calculation_topic(calc_result, resolved_q)
        if calc_topic is not None:
            calculated = self._complete_provision_answer(
                question, resolved_q, route_decision, update_memory, t0, on_token, calc_topic,
                method="Canonical verified calculation",
            )
            if calculated is not None:
                _safe_emit(on_stage, "validate", "Đã đối chiếu công thức với đầy đủ căn cứ trong kho luật.")
                return calculated
        if calc_result and calc_result.needs_clarification:
            has_numeric_missing = any(
                f in self._NUMERIC_CALC_MISSING_FIELDS for f in (calc_result.missing_fields or [])
            )
            dispute_text = resolved_q.lower()
            if calc_result.benefit_type == "SEVERANCE_ALLOWANCE":
                # An agreed termination is a fact for this calculation. Keep
                # other grounds, disputes, and questions of legality visible.
                dispute_text = re.sub(r"thỏa thuận chấm dứt|thoả thuận chấm dứt", "", dispute_text)
            is_compound_dispute = bool(re.search(
                r"sa thải|chấm dứt|tranh chấp|khiếu nại|khởi kiện|trái luật", dispute_text,
            ))
            if is_scenario and (not has_numeric_missing or is_compound_dispute):
                calc_result = None
            else:
                premise_result.needs_clarification = True
                premise_result.clarification_question = calc_result.explanation

        if premise_result.needs_clarification:
            return self._handle_premise_gate(
                question,
                norm_q,
                resolved_q,
                route_decision,
                premise_result,
                update_memory,
                t0,
                calc_result=calc_result,
            )

        # Stage 3: Retrieve & Select
        _safe_emit(
            on_stage, "retrieve",
            "Đang truy hồi điều luật (BM25 + Vector + Đồ thị tri thức Neo4j)…"
            if self.graph_enabled else "Đang truy hồi điều luật (BM25 + Vector)…",
        )
        ret_sel = self._retrieve_and_select(norm_q, resolved_q, route_decision, premise_result)
        if not attachment_context and len(ret_sel["decomposed_issues"]) == 1:
            from rag.statutory_lookup import list_from_retrieved_title, rule_from_benefit_heading
            candidates = ret_sel["combined_candidate_chunks"]
            listed = (list_from_retrieved_title(self.context_builder, resolved_q, candidates)
                      or rule_from_benefit_heading(self.context_builder, resolved_q, candidates))
            if listed:
                result = self._complete_provision_answer(question, resolved_q, route_decision, update_memory, t0,
                                                         on_token, listed, method=("Complete list from matched article title" if listed.key == "article_title_list"
                                                                                    else "Verified rule from matched benefit heading"))
                if result:
                    return result
        graph_ids = [
            str(c.get("chunk_id")) for c in ret_sel["combined_candidate_chunks"]
            if c.get("retrieval_source") == "graph" and c.get("chunk_id")
        ]
        if graph_ids and not ret_sel["retrieval_method"].startswith("Verified "):
            ret_sel["retrieval_method"] = f"{ret_sel['retrieval_method']} + Neo4j Graph Expansion"
        if getattr(self.hybrid_retriever, "dense_ready", True) is False and "BGE-M3" in ret_sel["retrieval_method"]:
            ret_sel["retrieval_method"] = ret_sel["retrieval_method"].replace(
                "BM25 + BGE-M3", "BM25 only - dense unavailable"
            )

        # Supply the ordinary/five-year tables with their conditions. Other
        # early-pension exceptions require their own BHXH sources and are not
        # attributed to nonexistent ND135 Article5 clauses.
        if len(ret_sel["decomposed_issues"]) <= 1 and retirement_age_request(resolved_q):
            age_chunks = []
            for chunk_id in AGE_EVIDENCE_IDS:
                chunk = self.context_builder._get_chunk_by_id(chunk_id)
                if chunk:
                    age_chunks.append(chunk)
            if len(age_chunks) == len(AGE_EVIDENCE_IDS):
                ret_sel["locked_chunks"] = age_chunks + [
                    chunk for chunk in ret_sel["locked_chunks"]
                    if chunk.get("chunk_id") not in set(AGE_EVIDENCE_IDS)
                ]
                ret_sel["locked_chunk_ids"] = list(AGE_EVIDENCE_IDS) + [
                    chunk_id for chunk_id in ret_sel["locked_chunk_ids"]
                    if chunk_id not in set(AGE_EVIDENCE_IDS)
                ]

        if len(ret_sel["decomposed_issues"]) <= 1 and asks_support_rates(resolved_q):
            support_chunks = [chunk for cid in SUPPORT_EVIDENCE_IDS
                              if (chunk := self.context_builder._get_chunk_by_id(cid)) is not None]
            if len(support_chunks) == len(SUPPORT_EVIDENCE_IDS):
                support_ids = set(SUPPORT_EVIDENCE_IDS)
                ret_sel["locked_chunks"] = support_chunks + [
                    chunk for chunk in ret_sel["locked_chunks"]
                    if chunk.get("chunk_id") not in support_ids
                ]
                ret_sel["locked_chunk_ids"] = list(SUPPORT_EVIDENCE_IDS) + [
                    cid for cid in ret_sel["locked_chunk_ids"] if cid not in support_ids
                ]

        if len(ret_sel["decomposed_issues"]) <= 1 and is_multisite_filing_question(resolved_q):
            multisite_chunks = [chunk for cid in MULTISITE_EVIDENCE_IDS
                                if (chunk := self.context_builder._get_chunk_by_id(cid)) is not None]
            if len(multisite_chunks) == len(MULTISITE_EVIDENCE_IDS):
                multisite_ids = set(MULTISITE_EVIDENCE_IDS)
                ret_sel["locked_chunks"] = multisite_chunks + [
                    chunk for chunk in ret_sel["locked_chunks"]
                    if chunk.get("chunk_id") not in multisite_ids
                ]
                ret_sel["locked_chunk_ids"] = list(MULTISITE_EVIDENCE_IDS) + [
                    cid for cid in ret_sel["locked_chunk_ids"] if cid not in multisite_ids
                ]

        # Stage 4: Generate & Validate
        _safe_emit(on_stage, "generate", "Đang soạn câu trả lời từ căn cứ đã khóa…")
        gen_val = self._generate_and_validate(
            followup_standalone or norm_q, resolved_q, route_decision, premise_result,
            ret_sel["locked_chunks"], ret_sel["locked_chunk_ids"],
            ret_sel["multi_issue_locked"], ret_sel["decomposed_issues"],
            ret_sel["case_analysis"], ret_sel["selection_results"],
            calculation_result=calc_result,
            on_token=on_token,
            on_stage=on_stage,
            attachment_context=attachment_context,
        )
        _safe_emit(on_stage, "validate", "Đã đối soát trích dẫn với căn cứ pháp lý.")

        # Commit to short-term conversation state
        if update_memory:
            self.memory.add_turn(
                user_query=norm_q,
                assistant_response=gen_val["validated_resp"].final_answer,
                needs_clarification=bool(gen_val["validated_resp"].needs_clarification),
            )

        t_end = time.perf_counter()

        return ChainExecutionResult(
            query=question,
            normalized_query=norm_q,
            resolved_query=resolved_q,
            route_decision=route_decision,
            retrieval_method=ret_sel["retrieval_method"],
            retrieved_chunks=ret_sel["combined_candidate_chunks"],
            formatted_context=gen_val["context"],
            raw_llm_output=gen_val["raw_llm_output"],
            validated_response=gen_val["validated_resp"],
            retrieval_latency_ms=ret_sel["retrieval_latency_ms"],
            llm_latency_ms=gen_val["llm_latency_ms"],
            total_latency_ms=(t_end - t0) * 1000,
            selection_latency_ms=ret_sel["selection_latency_ms"],
            locked_chunk_ids=gen_val["locked_chunk_ids"],
            case_analysis=ret_sel["case_analysis"],
            evidence_completeness=gen_val["evidence_completeness"],
            graph_expanded_chunk_ids=graph_ids,
            followup_rewrite=followup_standalone,
        )

    def invoke(
        self,
        input: Any,
        config: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChainExecutionResult:
        """Standard LangChain Runnable interface: accepts str or dict with 'query'/'question'."""
        if isinstance(input, str):
            question = input
        elif isinstance(input, dict):
            question = str(input.get("query") or input.get("question") or input.get("input") or "")
            if "attachment_context" in input and "attachment_context" not in kwargs:
                kwargs["attachment_context"] = input["attachment_context"]
        else:
            question = str(input)
        return self.run(question, **kwargs)

