"""Clause-grounded answer for a foreign worker assigned across provinces.

Article 4(1) of Decree 219/2025 places competence at the employer's head-office
province. Article 4(2) only permits delegation and does not establish that rule.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from rag.context_builder import ContextBuilder
    from rag.statutory_lookup import LookupTopic

MULTISITE_EVIDENCE_IDS = ("ND_219_2025#d4-k1",)


def permit_time_limit(question: str, builder: ContextBuilder) -> LookupTopic | None:
    """Read the time limit for the requested document, administrative step and event."""
    from rag.conversational import fold_vietnamese
    from rag.statutory_lookup import LookupTopic, _has_separate_requests, complete_topic_context
    from rag.statutory_reference import procedural_heading, unique_title_scope

    heading = procedural_heading(question)
    if not heading or heading[1] != "ND_219_2025" or _has_separate_requests(question):
        return None
    q = fold_vietnamese(question)
    if (not re.search(r"thoi han|bao lau|bao nhieu|may (?:lan|ngay)|khoang thoi gian|con lai|"
                      r"truoc (?:it nhat|cham nhat|som nhat)|\d+ nam", q)
            or re.search(r"tu choi|vi pham|xu phat|doi chieu|xin muon|qua han|dang cho|dong thoi|"
                         r"le phi|chi phi|bao nhieu tien|can (?:kem|chuan bi)|giay to nao|ho so gom", q)):
        return None
    cache = builder._corpus_cache or {}
    scope = unique_title_scope(cache.get("article_titles", {}), *heading)
    if not scope:
        return None
    if heading[0].startswith("thoi han"):
        selected = [scope]
    elif heading[0].startswith("trinh tu"):
        filing = bool(re.search(r"nop|truoc ngay|truoc khi .{0,24}het han", q))
        decision = bool(re.search(r"giai quyet|xu ly ho so|nhan ket qua", q))
        if filing == decision or "thong bao" in q:
            return None
        # A filing window counts from the start of work or expiry. The time for
        # an authority to decide normally starts on receipt of a complete dossier.
        match = (r"nguoi su dung lao dong nop ho so" if filing else
                 r"ke tu (?:ngay|khi) nhan (?:du|duoc (?:day )?du) ho so")
        doc, article = scope.split("#d", 1)
        rows = cache["by_article"].get((doc, article), ())
        selected = [row["chunk_id"] for row in rows if row.get("clause_number") and not row.get("point")
                    and re.search(r"\b\d+ ngay\b", fold_vietnamese(row["content"]))
                    and re.search(match, fold_vietnamese(row["content"]))]
    else:
        return None
    if len(selected) != 1:
        return None
    topic = LookupTopic("work_permit_deadline", "", (), "", applicability_query=question, exact_chunk_ids=tuple(selected))
    context = complete_topic_context(builder, topic, question)
    if not context or context.available_chunk_ids != set(selected):
        return None
    source = re.sub(r"^(?:Điều \d+\.[^\n]*\n|\d+\.\s*)", "", context.evidence_blocks[0].content.strip())
    body = " ".join(source.split())
    if len(body.split()) > 220 or not body.endswith("."):
        return None
    return replace(topic, guide=body)


def is_multisite_filing_question(question: str) -> bool:
    text = unicodedata.normalize("NFC", question).lower()
    foreign_worker = "người nước ngoài" in text or "lao động nước ngoài" in text
    many_places = bool(re.search(r"nhiều\s+(?:tỉnh|thành phố|địa phương)", text))
    filing = any(term in text for term in ("hồ sơ", "nộp", "thẩm quyền", "cơ quan nào", "tỉnh nào"))
    notification = any(term in text for term in ("thông báo", "bao lâu", "mấy ngày", "trước bao nhiêu"))
    return foreign_worker and many_places and filing and not notification


def grounded_answer(question: str, available_chunk_ids: Iterable[str]) -> str | None:
    if not is_multisite_filing_question(question):
        return None
    if not set(MULTISITE_EVIDENCE_IDS).issubset(set(available_chunk_ids)):
        return None
    return (
        "Nếu một người lao động nước ngoài làm việc cho cùng một người sử dụng lao động "
        "tại nhiều tỉnh/thành phố, UBND cấp tỉnh nơi người sử dụng lao động đặt trụ sở "
        "chính có thẩm quyền cấp, cấp lại, gia hạn hoặc thu hồi giấy phép lao động và "
        "giấy xác nhận không thuộc diện cấp giấy phép lao động. Đây là quy tắc tại "
        "khoản 1 Điều 4 Nghị định 219/2025/NĐ-CP. Vì vậy không thể tùy ý chọn một "
        "tỉnh bất kỳ để cơ quan tỉnh đó giải quyết hồ sơ. Khi nộp, doanh nghiệp cần "
        "theo kênh tiếp nhận được công bố cho thủ tục tương ứng tại địa phương có "
        "thẩm quyền; quy định về thẩm quyền không tự nó thay thế hướng dẫn về cách nộp."
    )
