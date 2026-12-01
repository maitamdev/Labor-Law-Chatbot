"""Statutory determination of Service Contract vs Labor Contract (HĐ dịch vụ vs HĐLĐ).

Under Article 13 of the 2019 Labor Code, any agreement involving paid work and the
management, direction, or supervision of one party is deemed an employment contract
regardless of the name used. Employers cannot substitute a service contract for an
employment contract to evade statutory social insurance or labor obligations.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection

from rag.conversational import fold_vietnamese
from rag.statutory_lookup import LABOR, LookupTopic

SERVICE_CONTRACT_EVIDENCE_IDS = (
    "VBHN_18_2026#d13-k1",
    "VBHN_18_2026#d13-k2",
)


def employment_nature_topic(query: str) -> LookupTopic | None:
    text = fold_vietnamese(query)
    if not (re.search(r"cong tac vien|hop dong (?:dich vu|khoan)|thoa thuan cong viec|\bctv\b", text)
            and re.search(r"ban chat|quan he lao dong|co (?:phai|duoc (?:coi|xem)) la hop dong lao dong", text)):
        return None
    if re.search(r"bhxh|bao hiem|khau tru|khoi kien|no luong|sa thai|boi thuong|dong thue|tai nan|nghi phep|xu phat|thu tuc|thoi hieu", text):
        return None
    paid = re.search(r"(?:tra|nhan|huong) (?:tien )?(?:luong|cong)|lam viec co tra cong", text)
    supervised = re.search(r"dieu hanh|giam sat|cham cong|quan ly truc tiep|phan ca", text)
    unclear = re.search(r"khong|chua|co the|tu quyet|tu chu", text[:max(paid.end() if paid else 0, supervised.end() if supervised else 0)])
    law = "Khoản 1 Điều 13 Bộ luật Lao động xét công việc thực tế. Khi có việc làm được trả công, tiền lương và một bên quản lý, điều hành, giám sát bên kia, hai bên đã giao kết hợp đồng lao động, dù văn bản mang tên khác."
    if paid and supervised and not unclear:
        guide = ("Với việc công ty trả lương cho công việc của bạn và trực tiếp quản lý, giám sát bạn làm việc như đã nêu, "
                 "**đây là hợp đồng lao động**. " + law)
        return LookupTopic("paid_supervised_work", "", ((LABOR, 13, (1,)),), guide, applicability_query=query)
    return LookupTopic("work_relationship_facts", "", ((LABOR, 13, (1,)),), law, applicability_query=query,
                       clarification="Trong thực tế, hai bên thỏa thuận trả công ra sao và ai có quyền phân công, quản lý công việc?")


def school_internship_contract(query: str, previous: str = "") -> LookupTopic | None:
    text = fold_vietnamese(query)
    if ("thuc tap" not in text or not re.search(r"theo (?:chuong trinh (?:cua )?)?(?:nha )?truong|giay gioi thieu", text)
            or re.search(r"thu viec|muc luong|bao hiem|tai nan|phu cap|thu phi|boi thuong|xu phat|gioi han", text)):
        return None
    # A school referral answers the pending question about the arrangement.
    # It proves neither an employment relationship nor its absence.
    context = fold_vietnamese(previous)
    if not (re.search(r"(?:hop dong lao dong|hdld)", text)
            or ("thuc tap" in context and re.search(r"hop dong lao dong|hdld", context)
                and len(text.split()) <= 18)):
        return None
    return LookupTopic("school_internship_contract", "", (),
                       "Giấy giới thiệu thực tập của trường **chưa đủ để kết luận bạn phải ký hợp đồng lao động**. "
                       "Theo khoản 1 Điều 13 Bộ luật Lao động, nếu công ty và bạn thỏa thuận làm công việc có trả công, "
                       "tiền lương và bạn chịu sự quản lý, điều hành, giám sát của công ty, thì thỏa thuận đó được coi "
                       "là hợp đồng lao động, kể cả khi mang tên thực tập. Khi tuyển bạn vào làm việc, công ty phải "
                       "giao kết hợp đồng lao động trước khi nhận bạn vào làm theo khoản 2 Điều 13. "
                       "Nếu bạn chỉ đến học, quan sát theo chương trình của trường và không có thỏa thuận làm việc "
                       "như trên thì riêng việc đến thực tập không làm phát sinh nghĩa vụ ký hợp đồng lao động.",
                       exact_chunk_ids=SERVICE_CONTRACT_EVIDENCE_IDS)


def is_service_contract_vs_labor_contract_query(query: str) -> bool:
    """Detect queries comparing or asking whether a service contract can replace an employment contract."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", query).lower())
    
    # Must mention service contract / hợp đồng dịch vụ / cung cấp dịch vụ
    has_service = any(term in text for term in (
        "hợp đồng dịch vụ", "hợp đồng cung cấp dịch vụ", "hđ dịch vụ", "ký hợp đồng dịch vụ",
        "hợp đồng khoán", "hợp đồng cộng tác viên"
    ))
    # And must mention employment contract or labor relationship
    has_labor = any(term in text for term in (
        "hđlđ", "hợp đồng lao động", "quan hệ lao động", "thay cho hđlđ", "thay thế hđlđ",
        "nlđ", "người lao động", "nsdlđ"
    ))
    # Or comparison terms
    has_comparison = any(term in text for term in (
        "thay cho", "thay thế", "phân biệt", "trường hợp nào ký", "được không", "có được",
        "khác nhau", "là hợp đồng dịch vụ hay hđlđ", "hđlđ hay hợp đồng dịch vụ"
    ))

    return has_service and (has_labor or has_comparison)


def is_work_agreement_vs_labor_contract_query(query: str) -> bool:
    """Detect «Thỏa thuận công việc» or similar labels denied as HĐLĐ (Article 13 de facto rule)."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", query).lower())
    has_work_agreement = any(
        term in text
        for term in ("thỏa thuận công việc", "thoa thuan cong viec", "thỏa thuận việc làm")
    )
    if not has_work_agreement:
        return False
    return any(
        term in text
        for term in (
            "không phải hợp đồng lao động",
            "không phải là hợp đồng lao động",
            "không có căn cứ để kiện",
            "không có căn cứ kiện",
            "có được coi là hợp đồng",
            "tên gọi khác",
            "tiền công",
            "trả công",
            "thanh toán",
        )
    )


def is_de_facto_labor_contract_evidence_query(query: str) -> bool:
    """Whether to lock Article 13 evidence for de facto employment (any label)."""
    return (
        is_service_contract_vs_labor_contract_query(query)
        or is_work_agreement_vs_labor_contract_query(query)
    )


def asks_about_contract_formation(query: str) -> bool:
    """When may Article 13 replace other retrieved passages for this particular issue?"""
    from rag.legal_issue_parser import detect_legal_events
    if is_de_facto_labor_contract_evidence_query(query):
        return True
    q = fold_vietnamese(query)
    if (re.search(r"tra cong|nhan luong|huong luong|tien cong", q)
            and re.search(r"chiu (?:su )?(?:quan ly|giam sat|dieu hanh)|bi giam sat|cham cong nhu nhan vien", q)):
        return True
    if re.search(r"\bdieu 13 (?:cua )?(?:bo luat lao dong|blld)\b|\b(?:blld|bo luat lao dong).{0,30}\bdieu 13\b", q):
        return True
    contract = r"(?:hop dong(?: lao dong)?|hdld|quan he lao dong)"
    if re.search(rf"\b(?:the nao la|co phai(?: la)?|(?:co )?duoc (?:coi|xem) la|"
                 rf"khai niem(?: ve)?|dinh nghia(?: ve)?|ban chat cua) {contract}\b|"
                 rf"\b{contract} (?:la gi|duoc hieu|co nghia la|co ton tai)\b|"
                 rf"\b(?:chua|khong) (?:duoc )?(?:ky|co|giao ket) {contract}\b|"
                 r"\b(?:thoa thuan cong viec|bang ten goi khac|quan he lao dong thuc te|"
                 r"khong (?:phai la |phai |duoc coi la )?(?:nhan vien|nguoi lao dong)|"
                 r"(?:co|duoc|phai) (?:cong nhan|xac dinh) (?:la )?(?:nhan vien|nguoi lao dong)|"
                 r"ai (?:la|duoc coi la) nguoi su dung lao dong)\b", q):
        return True
    return "CONTRACT_SIGNING_TIMING" in detect_legal_events(query)


def grounded_service_contract_answer(query: str, available_chunk_ids: Collection[str]) -> str | None:
    if not is_service_contract_vs_labor_contract_query(query):
        return None
    if not set(SERVICE_CONTRACT_EVIDENCE_IDS).issubset(set(available_chunk_ids)):
        return None

    return (
        "**Công ty KHÔNG ĐƯỢC PHÉP dùng tên hợp đồng dịch vụ để thay đổi bản chất của quan hệ lao động.** "
        "Khoản 1 Điều 13 Bộ luật Lao động xác định hợp đồng lao động theo công việc có trả công, tiền lương "
        "và sự quản lý, điều hành, giám sát của một bên. Nếu hai bên thỏa thuận như vậy, dù ký văn bản "
        "mang tên hợp đồng dịch vụ, quan hệ đó vẫn được coi là hợp đồng lao động.\n\n"
        "Theo khoản 2 Điều 13, trước khi nhận người lao động vào làm việc, công ty phải giao kết "
        "hợp đồng lao động. Để phân biệt trong trường hợp cụ thể, cần xem hai bên thỏa thuận trả công "
        "thế nào và ai thực tế phân công, điều hành, giám sát công việc."
    )


def grounded_work_agreement_vs_labor_contract_answer(
    query: str, available_chunk_ids: Collection[str]
) -> str | None:
    if not is_work_agreement_vs_labor_contract_query(query):
        return None
    if not set(SERVICE_CONTRACT_EVIDENCE_IDS).issubset(set(available_chunk_ids)):
        return None

    return (
        "Nếu thỏa thuận của hai bên có nội dung về việc làm có trả công, tiền lương và sự quản lý, điều hành, "
        "giám sát của một bên, thì **có căn cứ xác định đây là hợp đồng lao động** theo khoản 1 Điều 13 "
        "Bộ luật Lao động, dù văn bản mang tên thỏa thuận công việc. Theo khoản 2 Điều 13, công ty phải "
        "giao kết hợp đồng lao động trước khi nhận người lao động vào làm."
    )


def grounded_de_facto_labor_contract_answer(
    query: str, available_chunk_ids: Collection[str]
) -> str | None:
    """Deterministic Article 13 answer for service-contract or work-agreement disguises."""
    for builder in (
        grounded_service_contract_answer,
        grounded_work_agreement_vs_labor_contract_answer,
    ):
        answer = builder(query, available_chunk_ids)
        if answer:
            return answer
    return None
