"""Claim-by-claim condition, modality, exception, polarity, actor, and cross-issue citation guards.

Deterministic checks that probabilistic NLI or surface keyword matching cannot override.
Splits generated answers into atomic claims and verifies each claim against supplied statutory sources.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from rag.conversational import fold_vietnamese
from rag.procedural_deadlines import conflicting_court_authority, conflicting_deadline


@dataclass(frozen=True)
class ClaimVerificationIssue:
    """Structured failure emitted when an atomic claim exceeds or contradicts its cited sources."""

    category: str
    claim: str
    reason: str
    resolution: str  # "bound_conclusion" | "request_clarification"
    suggested_bound: str


_CITATION_TAG_RE = re.compile(r"\[\s*(?:E\d+|SOURCE:[^\]]+)\s*\]", re.IGNORECASE)
_ANNUAL_ALLOWANCE = re.compile(r"\b(?:(?:duoc|co quyen) (?:huong |nghi )?\d+ ngay (?:lam viec )?(?:nghi )?phep|"
                               r"(?:phep nam|nghi hang nam).{0,22}(?:la|toi da|it nhat) \d+ ngay)\b")
_INSURANCE_YEARS = re.compile(r"\b(?:dong (?:bao hiem xa hoi|bhxh)|(?:bao hiem xa hoi|bhxh) (?:bat buoc )?(?:duoi|tu|tren))"
                              r".{0,36}\b\d+ nam\b")
_DISCIPLINE_FORMS = ("khien trach", "keo dai thoi han nang luong", "cach chuc", "sa thai")
_CLOSED_DISCIPLINE_LIST = re.compile(
    r"\b(?:chi (?:duoc|co the) (?:xu ly )?ky luat(?: lao dong)? (?:bang|theo)|"
    r"(?:cac )?hinh thuc (?:xu ly )?ky luat(?: lao dong)? chi (?:co|gom|bao gom))\b"
)
_NEGATED_ESCALATION_RE = re.compile(
    r"\b(?:khong|chua|chang|khong phai|chua phai|khong the coi la)\s+"
    r"(?:phai\s+|la\s+)?(?:chac chan|bat buoc|duong nhien|mac nhien|tu dong|luon luon|trong moi truong hop)\b"
)
_STRONG_ESCALATION_RE = re.compile(
    r"\b(?:chac chan\s+(?:duoc|phai|huong|la)|"
    r"bat buoc\s+phai\s+(?:cho|dong y|gia han|thuong|tra thuong|ky tiep|chap nhan)|"
    r"duong nhien\s+(?:duoc|huong)|"
    r"mac nhien\s+(?:duoc|huong)|"
    r"tu dong\s+(?:duoc|huong)|"
    r"luon luon\s+(?:duoc|phai))\b"
)
_SOURCE_MANDATORY_RE = re.compile(
    r"\b(?:phai|bat buoc|co nghia vu|co trach nhiem|nghiem cam|bi nghiem cam|"
    r"khong duoc|duong nhien|mac nhien|chac chan)\b"
)
_SOURCE_PERMISSIVE_RE = re.compile(
    r"\b(?:co the|duoc thoa thuan|do hai ben thoa thuan|thoa thuan voi|thuong luong|khuyen khich)\b"
)

_WAIVES_CONSENT = re.compile(r"\b(?:khong can|khong phai xin|khong can phai co) "
                             r"(?:(?:co|xin|su|duoc|phai) )*(?:dong y|chap thuan|thoa thuan)\b")
_CONSENT_ACTIONS = (r"tiep tuc (?:lam viec|lao dong)|lam viec (?:sau|tiep)|nghi huu o tuoi cao hon|"
                    r"giao ket nhieu lan hop dong", r"lam them gio|tang ca",
                    r"chuyen.{0,35}(?:viec khac|cong viec khac)")

_SOURCE_EXCEPTION_RE = re.compile(
    r"\b(?:tru truong hop|ngoai tru|khong ap dung doi voi|tru cac truong hop|tru quy dinh tai)\b"
)
_CLAIM_UNIVERSAL_ABSOLUTE_RE = re.compile(
    r"\b(?:trong moi truong hop|tat ca moi truong hop|moi truong hop deu|"
    r"tuyet doi khong co ngoai le|khong co bat ky ngoai le nao|bat ke truong hop nao cung)\b"
)
_QUALIFIER_OR_EXCEPTION_RE = re.compile(
    r"\b(?:tru|ngoai tru|ngoai le|rieng|khong ap dung|neu khong thuoc|tuy truong hop)\b"
)

_SOURCE_CONDITION_RE = re.compile(
    r"\b(?:khi co du|neu dap ung|voi dieu kien|phai co tu du|"
    r"tu du\s+\d+\s+(?:nam|thang|ngay)\s+tro len|"
    r"suy giam kha nang lao dong tu\s+\d+|"
    r"trong thoi gian\s+\d+\s+thang truoc khi sinh|"
    r"dang tham gia bao hiem xa hoi bat buoc)\b"
)
_UNCONDITIONAL_ENTITLEMENT_RE = re.compile(
    r"\b(?:duong nhien duoc huong|mac nhien duoc huong|tu dong duoc huong|"
    r"huong ngay ma khong can dieu kien|khong can dap ung dieu kien|"
    r"khong phu thuoc(?: vao)? (?:dieu kien|thoi gian dong)|"
    r"cu du tuoi la duoc huong luong huu|chi can nghi viec la duoc huong tro cap)\b"
)
_CONDITION_MARKER_IN_CLAIM_RE = re.compile(
    r"\b(?:neu|khi|dieu kien|truong hop|voi dieu kien|phai co|tu du|dap ung)\b"
)

_NEGATED_PERMISSION_BEFORE_RE = re.compile(
    r"\b(?:khong|chua|chang|cam|nghiem cam|trai|vi pham)\s+"
    r"(?:duoc|duoc phep|co quyen|cho phep|hop phap|dung quy dinh|ap dung)\b"
)

# Specific permissive statutory constructs that must never be escalated to mandatory/automatic
_TARGETED_MODAL_ESCALATION_RULES: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (
        re.compile(r"dieu 104\b|thuong la so tien.{0,80}ket qua san xuat"),
        re.compile(
            r"(?:cong ty|nguoi su dung lao dong|doanh nghiep)\s+bat buoc\s+phai\s+(?:thuong|tra thuong|chia thuong)|"
            r"(?:duong nhien|chac chan|mac nhien)\s+duoc\s+(?:huong\s+)?thuong(?:\s+tet)?"
        ),
        "Điều 104 Bộ luật Lao động quy định thưởng căn cứ kết quả sản xuất, kinh doanh và mức độ hoàn thành công việc theo quy chế thưởng, không phải nghĩa vụ bắt buộc mặc nhiên khi chưa có quy chế/thỏa thuận.",
    ),
    (
        re.compile(r"co the nghi huu o tuoi cao hon khi thoa thuan|tiep tuc lam viec sau tuoi nghi huu"),
        re.compile(
            r"(?:bat buoc\s+phai\s+(?:cho\s+)?(?:tiep tuc\s+lam\s+viec|gia\s+han)|"
            r"(?:duong nhien|mac nhien|chac chan|tu dong)\s+duoc\s+(?:tiep tuc\s+lam\s+viec|nghi\s+huu\s+o\s+tuoi\s+cao\s+hon))"
        ),
        "Việc nghỉ hưu ở tuổi cao hơn tại doanh nghiệp phụ thuộc sự thỏa thuận với người sử dụng lao động (Điều 6 Nghị định 135/2020/NĐ-CP), không phải quyền mặc nhiên hoặc nghĩa vụ bắt buộc một phía.",
    ),
    (
        re.compile(r"co the nghi huu o tuoi thap hon nhung khong qua 0?5 tuoi"),
        re.compile(
            r"(?:bat buoc\s+phai\s+nghi\s+huu\s+som|chac chan\s+duoc\s+huong\s+luong\s+huu\s+ngay\s+khi\s+nghi\s+som)"
        ),
        "Quy định tại Điều 5 Nghị định 135/2020/NĐ-CP là quyền 'có thể nghỉ hưu ở tuổi thấp hơn' kèm điều kiện hưởng lương hưu riêng, không phải bắt buộc nghỉ sớm hoặc chắc chắn hưởng lương hưu vô điều kiện.",
    ),
    (
        re.compile(r"co the thoa thuan noi dung thu viec|thoa thuan bang hop dong thu viec"),
        re.compile(r"(?:moi\s+hop\s+dong.{0,30}bat\s+buoc\s+phai\s+thu\s+viec|bat\s+buoc\s+nguoi\s+lao\s+dong\s+phai\s+thu\s+viec)"),
        "Thử việc do hai bên thỏa thuận ('có thể thỏa thuận'), không phải thủ tục bắt buộc đối với mọi hợp đồng lao động.",
    ),
)

# Clause-level prohibition -> permission inversions
_PROHIBITION_INVERSION_RULES: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (
        re.compile(r"chi duoc thu viec mot lan doi voi mot cong viec|khong duoc keo dai thoi gian thu viec"),
        re.compile(
            r"(?:duoc\s+(?:phep\s+)?|co\s+quyen\s+)(?:keo\s+dai\s+thoi\s+gian\s+thu\s+viec|thu\s+viec\s+(?:lan\s+hai|2\s+lan|them\s+mot\s+lan))"
        ),
        "Đảo ngược quy định cấm: pháp luật chỉ cho phép thử việc một lần đối với một công việc và không cho phép kéo dài thời gian thử việc.",
    ),
    (
        re.compile(r"khong ap dung thu viec doi voi nguoi lao dong giao ket hop dong lao dong co thoi han duoi 01 thang"),
        re.compile(
            r"(?:duoc\s+(?:phep\s+)?|co\s+quyen\s+|ap\s+dung\s+)thu\s+viec\s+doi\s+voi\s+hop\s+dong.{0,25}duoi\s+0?1\s+thang"
        ),
        "Đảo ngược quy định cấm tại khoản 3 Điều 24 Bộ luật Lao động (không áp dụng thử việc đối với hợp đồng dưới 01 tháng).",
    ),
    (
        re.compile(r"khong duoc xu ly ky luat lao dong doi voi nguoi lao dong dang trong thoi gian.{0,120}(?:mang thai|nuoi con duoi 12 thang)"),
        re.compile(
            r"(?:duoc\s+(?:phep\s+)?|co\s+quyen\s+)(?:xu\s+ly\s+ky\s+luat|sa\s+thai)\s+(?:ngay\s+)?(?:khi|trong\s+thoi\s+gian).{0,40}(?:mang\s+thai|nghi\s+thai\s+san|nuoi\s+con\s+duoi\s+12\s+thang)"
        ),
        "Đảo ngược quy định tại khoản 4 Điều 122 Bộ luật Lao động (không được xử lý kỷ luật lao động trong thời gian mang thai, nghỉ thai sản, nuôi con dưới 12 tháng tuổi).",
    ),
    (
        re.compile(r"nguoi su dung lao dong khong duoc quyen don phuong cham dut.{0,160}(?:mang thai|nuoi con duoi 12 thang)"),
        re.compile(
            r"(?:nguoi\s+su\s+dung\s+lao\s+dong|cong\s+ty|doanh\s+nghiep)\s+(?:duoc\s+(?:phep\s+)?|co\s+quyen\s+)don\s+phuong\s+cham\s+dut.{0,50}(?:mang\s+thai|nghi\s+thai\s+san|nuoi\s+con\s+duoi\s+12\s+thang)"
        ),
        "Đảo ngược khoản 3 Điều 37 Bộ luật Lao động (người sử dụng lao động không được quyền đơn phương chấm dứt hợp đồng đối với lao động đang mang thai, nghỉ thai sản, nuôi con dưới 12 tháng tuổi).",
    ),
    (
        re.compile(r"muc khau tru hang thang khong duoc qua 30\b"),
        re.compile(
            r"(?:duoc\s+(?:phep\s+)?|co\s+quyen\s+)khau\s+tru\s+(?:qua\s+30\b|40\b|50\b|70\b|100\b|toan\s+bo)\s*(?:tien\s+)?luong"
        ),
        "Đảo ngược giới hạn tại khoản 3 Điều 102 Bộ luật Lao động (mức khấu trừ tiền lương hằng tháng không được quá 30%).",
    ),
    (
        re.compile(r"phat tien,?\s*cat luong thay viec xu ly ky luat lao dong"),
        re.compile(
            r"(?:cong\s+ty|nguoi\s+su\s+dung\s+lao\s+dong|doanh\s+nghiep)\s+(?:duoc\s+(?:phep\s+)?|co\s+quyen\s+)(?:phat\s+tien|cat\s+luong|tru\s+luong\s+phat)"
        ),
        "Đảo ngược điều cấm tại khoản 2 Điều 127 Bộ luật Lao động (cấm phạt tiền, cắt lương thay việc xử lý kỷ luật lao động).",
    ),
)

# Subject / actor swap rules
_SUBJECT_SWAP_RULES: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (
        # Art 37 restricts EMPLOYER unilateral termination, NOT pregnant employee resignation!
        re.compile(r"nguoi su dung lao dong khong duoc quyen don phuong cham dut"),
        re.compile(
            r"(?:nguoi\s+lao\s+dong|lao\s+dong\s+nu)(?:\s+mang\s+thai)?\s+"
            r"(?:khong\s+duoc(?:\s+phep|\s+quyen)?|bi\s+cam)\s+don\s+phuong\s+cham\s+dut\s+hop\s+dong"
        ),
        "Nhầm chủ thể chịu điều cấm: Điều 37 Bộ luật Lao động cấm người sử dụng lao động đơn phương chấm dứt hợp đồng, không cấm người lao động/lao động nữ mang thai chấm dứt hợp đồng.",
    ),
    (
        # Nursing/menstruation break belongs to female workers, not male workers
        re.compile(r"lao dong nu trong thoi gian hanh kinh|nuoi con duoi 12 thang tuoi.{0,80}60 phut"),
        re.compile(
            r"lao\s+dong\s+nam\s+duoc\s+nghi\s+(?:30\s+phut.{0,25}hanh\s+kinh|60\s+phut\s+moi\s+ngay.{0,30}nuoi\s+con\s+duoi\s+12\s+thang)"
        ),
        "Nhầm đối tượng hưởng chế độ: quy định nghỉ 30 phút hành kinh và 60 phút nuôi con dưới 12 tháng tại Điều 137 áp dụng cho lao động nữ, không phải lao động nam.",
    ),
    (
        # Voluntary BHXH does not provide compulsory sickness or unemployment regimes
        re.compile(r"bao hiem xa hoi tu nguyen co cac che do"),
        re.compile(
            r"tham\s+gia\s+bao\s+hiem\s+xa\s+hoi\s+tu\s+nguyen\s+duoc\s+huong\s+(?:che\s+do\s+)?(?:om\s+dau|tro\s+cap\s+that\s+nghiep|bao\s+hiem\s+that\s+nghiep)"
        ),
        "Nhầm đối tượng tham gia BHXH: người tham gia BHXH tự nguyện không thuộc diện hưởng chế độ ốm đau hoặc trợ cấp thất nghiệp của BHXH bắt buộc/BHTN.",
    ),
    (
        # Severance payment obligation swapped from employer onto employee
        re.compile(r"nguoi su dung lao dong co trach nhiem tra tro cap thoi viec"),
        re.compile(
            r"nguoi\s+lao\s+dong\s+(?:phai|co\s+nghia\s+vu|co\s+trach\s+nhiem)\s+tra\s+tro\s+cap\s+thoi\s+viec\s+cho\s+(?:cong\s+ty|nguoi\s+su\s+dung\s+lao\s+dong)"
        ),
        "Nhầm chủ thể có nghĩa vụ: người sử dụng lao động mới là bên có trách nhiệm chi trả trợ cấp thôi việc cho người lao động (Điều 46 Bộ luật Lao động).",
    ),
)

_STOPWORDS_FOLDED: frozenset[str] = frozenset(
    {
    "nguoi", "lao", "dong", "su", "dung", "quy", "dinh", "theo", "dieu", "khoan", "diem",
        "luat", "bo", "nghi", "thong", "tu", "phap", "hop", "cong", "ty", "doanh", "nghiep",
        "viec", "lam", "nam", "ngay", "thang", "gio", "truong", "cua", "cho", "khi", "neu",
        "duoc", "phai", "khong", "co", "la", "va", "hoac", "tai", "trong", "voi", "den",
        "tren", "duoi", "nay", "do", "cac", "mot", "hai", "ba", "bon", "sau", "bay",
        "tam", "chin", "muoi", "can", "cu", "hien", "hanh", "ve", "muc", "so", "huong",
        "quyen", "nghia", "vu", "trach", "nhiem", "thoi", "han", "gian", "ap", "nhu", "the", "nao",
    }
)

_DISJOINT_TOPIC_SIGNATURES: dict[str, tuple[str, ...]] = {
    "probation": ("thu viec",),
    "overtime_night": ("lam them gio", "tang ca", "lam viec vao ban dem", "gio lam dem"),
    "annual_leave": ("nghi hang nam", "phep nam"),
    "personal_leave": ("nghi viec rieng", "ket hon", "dam cuoi", "dam tang"),
    "public_holiday": ("nghi le tet", "ngay quoc khanh", "tet co truyen", "gio to hung vuong"),
    "shift_rest": ("nghi chuyen ca", "nghi giua gio", "nghi giua ca", "nghi giua hai ca",
                   "truoc khi chuyen sang ca lam viec khac"),
    "maternity_birth": ("nghi thai san", "khi sinh con", "mang thai", "kham thai", "vo sinh con"),
    "discipline": ("xu ly ky luat", "ky luat sa thai", "khien trach", "keo dai thoi han nang luong"),
    "retirement_pension": ("tuoi nghi huu", "luong huu hang thang", "nghi huu o tuoi"),
    "work_permit_foreign": ("giay phep lao dong", "nguoi lao dong nuoc ngoai"),
    "unemployment": ("tro cap that nghiep", "bao hiem that nghiep"),
    "deposit_id_retention": ("giu ban chinh giay to", "yeu cau dat coc", "bien phap bao dam bang tien"),
    "minimum_wage": ("luong toi thieu vung", "muc luong toi thieu thang", "muc luong toi thieu gio"),
}


def birth_order_conflation(claim: str, evidence: list[str]) -> str | None:
    """A multiple-birth rule does not itself create a second-birth entitlement.

    Do not reject a correct six-month baseline, twins calculation, denial of
    entitlement, or a source which actually contains the amended second-birth rule.
    This is a limited guard, not a general entailment proof.
    """
    source = fold_vietnamese(" ".join(evidence))
    if "sinh doi" not in source or re.search(r"sinh con thu (?:hai|2)\b", source):
        return None
    for sentence in re.split(r"[.!?;\n]", fold_vietnamese(claim)):
        if not re.search(r"sinh (?:con thu (?:hai|2)|mot con (?:la )?(?:con )?thu (?:hai|2))\b", sentence):
            continue
        if re.search(
            r"(?:khong|chua)(?: duong nhien| tu dong)? (?:duoc|co quyen|cho phep)|"
            r"khong (?:co|du) can cu|chua (?:co|du) can cu|khong dong nghia",
            sentence,
        ):
            continue
        if re.search(r"(?:duoc|cho phep|co quyen|duong nhien|tu dong).*nghi", sentence) and re.search(
            r"\b(?:0?7\s*thang|10\s*ngay)\b", sentence
        ):
            return (
                "Nguồn được viện dẫn chỉ quy định sinh đôi/sinh nhiều con trong một lần; "
                "không hỗ trợ việc tự chuyển thành quyền nghỉ tăng thêm do sinh con thứ hai."
            )
    return None


def split_answer_claims(text: str) -> list[str]:
    """Split an answer or finding into clean atomic assertion sentences/clauses."""
    if not text or not text.strip():
        return []
    body = text
    for marker in (
        "### Nguyên văn điều khoản được viện dẫn",
        "### Lưu ý đối chiếu bắt buộc",
        "— nguyên văn quy định cần đối chiếu:",
        "### Căn cứ pháp lý",
        "**Căn cứ pháp lý:**",
        "Căn cứ pháp lý:",
        "*Lưu ý hệ thống:",
    ):
        if marker in body:
            body = body.split(marker, 1)[0]
    cleaned_lines: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("###") or line in {"---", "***"}:
            continue
        line = _CITATION_TAG_RE.sub("", line)
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if line:
            cleaned_lines.append(line)
    claims: list[str] = []
    for line in cleaned_lines:
        for part in re.split(r"(?<=[.!?;])\s+", line):
            atom = part.strip(" \t-–—:;.")
            if len(atom.split()) >= 4:
                claims.append(atom)
    return claims


def _substantive_tokens(folded_text: str) -> set[str]:
    tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", folded_text)
        if not tok.isdigit() and tok not in _STOPWORDS_FOLDED
    }
    return tokens


def check_cross_issue_citation_support(
    finding_text: str,
    cited_chunks: Sequence[dict[str, Any]],
    *,
    issue_text: str = "",
) -> str | None:
    """Detect when a finding cites chunks belonging to a completely different legal issue."""
    if not finding_text or not cited_chunks:
        return None
    claims = split_answer_claims(finding_text)
    if not claims:
        return None
    # A clarification sentence must not exempt the other claims in a finding.
    bounded = r"\b(?:chua du can cu|chua the ket luan|vui long cung cap|can lam ro them|ngoai pham vi)\b"
    assertions = [(claim, fold_vietnamese(claim)) for claim in claims]
    assertions = [(claim, atom) for claim, atom in assertions if not re.search(bounded, atom)]
    if not assertions:
        return None
    folded_finding = " ".join(atom for _, atom in assertions)

    # A true description of contracts is still a wrong answer to a question about leave.
    # Check the user's requested issue even when the model labels its own finding incorrectly.
    bodies = [str(ch.get("content") or (ch.get("metadata") or {}).get("content") or "").strip() for ch in cited_chunks]
    if all(body.endswith(":") for body in bodies):
        source = fold_vietnamese(" ".join(bodies))
        quantities = re.findall(r"\b\d+(?:[.,]\d+)? (?:ngay|thang|nam|gio|lan|phan tram)\b", folded_finding)
        if any(quantity not in source for quantity in quantities):
            return "Đoạn được trích chỉ mở đầu danh sách và thiếu quy định xác định con số đang kết luận."
    if issue_text:
        from rag.employee_questions import notice_contract, ordinary_notice_point
        from rag.query_processor import employee_initiates_exit
        from rag.statutory_lookup import benefit_overview_provisions, matches_benefit_provision

        required = benefit_overview_provisions(issue_text)
        cited_ids = [str(ch.get("chunk_id") or (ch.get("metadata") or {}).get("chunk_id") or "") for ch in cited_chunks]
        if (employee_initiates_exit(issue_text) and cited_ids
                and all(re.fullmatch(r"(?:VBHN_18_2026|L_45_2019)#d36(?:-.*)?", cid) for cid in cited_ids)
                and re.search(r"(?:khong )?phai boi thuong|(?:khong )?(?:can|phai) bao truoc|"
                              r"nghi (?:ngay|viec) (?:hop|trai) (?:phap )?luat", folded_finding)):
            return ("Điều 36 quy định quyền của người sử dụng lao động. Cần căn cứ áp dụng cho người lao động "
                    "để kết luận về việc họ nghỉ, thời hạn báo trước hoặc nghĩa vụ bồi thường.")
        if required and all(cited_ids) and not any(matches_benefit_provision(cid, required) for cid in cited_ids):
            return "Điều khoản được trích không quy định quyền lợi về ngày phép hoặc chế độ bảo hiểm mà người dùng đang hỏi."
        wording = fold_vietnamese(issue_text)
        if ordinary_notice_point(wording) and (contract := notice_contract(wording)):
            minimum = contract[1]
            for _, atom in assertions:
                # A general comparison may describe other thresholds. Check only
                # the obligation assigned to this worker's actual contract.
                applied = re.search(r"\b(?:ban|toi|em|truong hop cua (?:ban|toi|em))\b.{0,75}?"
                                    r"(?<!khong )(?<!khong can )\b(?:phai|can) bao truoc (?:it nhat |toi thieu )?(\d+) ngay( lam viec)?\b", atom)
                if applied and not re.search(r"\bneu\b|\bgia su\b", atom[:applied.end()]):
                    stated = (int(applied[1]), bool(applied[2]))
                    if stated != (int(minimum.split()[0]), "làm việc" in minimum):
                        return "Thời hạn báo trước hoặc cách đếm ngày không khớp với loại hợp đồng của người đang hỏi."

    source_parts: list[str] = []
    for ch in cited_chunks:
        meta = ch.get("metadata") if isinstance(ch.get("metadata"), dict) else ch
        for key in ("content", "article_title", "chapter_title", "section_title", "document_title", "doc_title"):
            val = ch.get(key) or (meta.get(key) if isinstance(meta, dict) else None)
            if val:
                source_parts.append(str(val))
    folded_source = fold_vietnamese(" ".join(source_parts))
    if not folded_source.strip():
        return None

    source_topics = {
        topic
        for topic, phrases in _DISJOINT_TOPIC_SIGNATURES.items()
        if any(p in folded_source for p in phrases)
    }
    source_tokens = _substantive_tokens(folded_source)
    for claim, atom in assertions:
        claim_topics = {topic for topic, phrases in _DISJOINT_TOPIC_SIGNATURES.items() if any(p in atom for p in phrases)}
        if not claim_topics or claim_topics & source_topics:
            continue
        claim_tokens = _substantive_tokens(atom)
        if source_topics or (claim_tokens and len(claim_tokens & source_tokens) < 0.20 * len(claim_tokens)):
            return f"Đoạn luật được dẫn quy định vấn đề khác với nhận định “{claim}”."
    return None


def verify_answer_claims(
    answer_text: str,
    evidence_texts: Sequence[str],
    *,
    cited_chunks: Sequence[dict[str, Any]] | None = None,
    issue_text: str = "",
) -> list[ClaimVerificationIssue]:
    """Decompose `answer_text` into claims and check all 6 grounding dimensions."""
    non_empty_ev = [e.strip() for e in evidence_texts if e and e.strip()]
    if not answer_text or not non_empty_ev:
        return []

    issues: list[ClaimVerificationIssue] = []
    ev_folded = fold_vietnamese(" \n ".join(non_empty_ev))
    full_ans_folded = fold_vietnamese(answer_text)

    # 0. Existing narrow birth-order condition check
    birth_err = birth_order_conflation(answer_text, non_empty_ev)
    if birth_err:
        issues.append(
            ClaimVerificationIssue(
                category="missing_condition",
                claim=answer_text.strip(),
                reason=birth_err,
                resolution="bound_conclusion",
                suggested_bound="Giới hạn kết luận theo đúng quy định sinh nhiều con một lần hoặc bổ sung căn cứ sửa đổi áp dụng cho sinh con thứ hai.",
            )
        )

    claims = split_answer_claims(answer_text)
    source_is_permissive_only = bool(_SOURCE_PERMISSIVE_RE.search(ev_folded)) and not bool(
        _SOURCE_MANDATORY_RE.search(ev_folded)
    )
    source_has_exception = bool(_SOURCE_EXCEPTION_RE.search(ev_folded)) and not bool(
        _CLAIM_UNIVERSAL_ABSOLUTE_RE.search(ev_folded)
    )
    source_has_conditions = bool(_SOURCE_CONDITION_RE.search(ev_folded)) and not bool(
        re.search(r"\b(?:duong nhien duoc huong|mac nhien duoc huong)\b", ev_folded)
    )

    for raw_claim in claims:
        c_fold = fold_vietnamese(raw_claim)
        if "dinh cong" in c_fold and "tinh hop phap" in c_fold:
            mismatch = conflicting_court_authority(raw_claim, non_empty_ev)
            if mismatch:
                issues.append(ClaimVerificationIssue("wrong_authority", raw_claim, mismatch, "bound_conclusion",
                              "Đối chiếu cấp tòa án với thủ tục mà người dùng đang hỏi."))
                continue
        if re.search(r"\d+ ngay\b", c_fold):
            mismatch = conflicting_deadline(raw_claim, non_empty_ev)
            if mismatch:
                issues.append(ClaimVerificationIssue("deadline_action", raw_claim, mismatch, "bound_conclusion",
                              "Nêu riêng hành vi, thời hạn và thời điểm bắt đầu tính của từng bước theo căn cứ."))
                continue
        if _WAIVES_CONSENT.search(c_fold):
            scope = c_fold
            if re.match(r"^(?:viec nay|dieu nay|truong hop nay|nhu vay|khong can)\b", c_fold):
                scope += " " + fold_vietnamese(issue_text or answer_text)
            if (not re.search(r"ngoai le|ngoai tru|tru truong hop|dieu 108|huy dong|don phuong", scope)
                    and not re.search(r"khong (?:duoc tu choi|can (?:su )?dong y)", ev_folded)
                    and any(re.search(action, scope) and any(
                        re.search(action, src) and re.search(r"khi thoa thuan voi|hai ben co the thoa thuan|"
                            r"phai duoc su dong y|khi nguoi lao dong dong y", src)
                        for src in map(fold_vietnamese, non_empty_ev)) for action in _CONSENT_ACTIONS)):
                issues.append(ClaimVerificationIssue(
                    "missing_condition", raw_claim, "Câu trả lời bỏ điều kiện phải có sự đồng ý của bên liên quan.",
                    "bound_conclusion", "Giữ yêu cầu thỏa thuận hoặc đồng ý theo điều khoản áp dụng cho hành vi đang hỏi."))
                continue
        if (_ANNUAL_ALLOWANCE.search(c_fold) and _INSURANCE_YEARS.search(c_fold)
                and re.search(r"\b(?:neu|khi|doi voi|tuy|phu thuoc|can cu|tinh theo)\b", c_fold)
                and re.search(r"che do om dau|nghi om|huong om dau", ev_folded)
                and not re.search(r"khong (?:phu thuoc|can cu|tinh theo|phai)|\bdu (?:da |la )?dong|bat ke|thoa uoc|uu dai rieng", c_fold)):
            issues.append(ClaimVerificationIssue(
                "cross_issue_citation", raw_claim,
                "Câu trả lời dùng số năm đóng BHXH để xác định ngày phép năm. Điều kiện này thuộc chế độ ốm đau.",
                "bound_conclusion", "Tra điều khoản về nghỉ hằng năm để xác định số ngày phép và trình bày riêng chế độ ốm đau.",
            ))
            continue
        # A bare prohibition can erase an exception even without saying "in every case".
        # Bind both the protected worker and the activity to this claim.
        if (re.search(r"khong (?:duoc|the) (?:phep )?(?:bo tri|su dung|xep|lam|tang ca|di cong tac)|"
                      r"nghiem cam (?:su dung|bo tri)|tuyet doi cam (?:su dung|bo tri|lam)", c_fold)
                and re.search(r"lam them|tang ca|ban dem|ca dem|cong tac xa", c_fold)
                and not re.search(r"mang thai|co thai|chua du 15 tuoi|duoi 15 tuoi", c_fold)
                and ("khuyet tat" in c_fold and "tru truong hop nguoi lao dong la nguoi khuyet tat dong y" in ev_folded
                     or "nuoi con duoi 12 thang" in c_fold and "nuoi con duoi 12 thang tuoi tru truong hop duoc nguoi lao dong dong y" in ev_folded)
                and (not re.search(r"dong y|chap thuan|tu nguyen|tu choi", full_ans_folded)
                     or re.search(r"\b(?:ke ca (?:khi |neu )?|ngay ca khi |du (?:cho |rang )?)"
                                  r"(?:nguoi lao dong|nguoi khuyet tat|ho|ban|chinh ho) (?:da )?dong y\b", c_fold))):
            issues.append(ClaimVerificationIssue(
                "dropped_exception", raw_claim,
                "Điều khoản cho phép xếp lịch nếu người lao động thuộc diện bảo vệ đồng ý.",
                "bound_conclusion", "Công ty chỉ được xếp lịch cho người lao động thuộc nhóm nêu trong điều khoản khi họ đồng ý.",
            ))
            continue
        if (re.search(r"khong (?:can |phai )?bao truoc", full_ans_folded)
                and re.search(r"(?<!khong )(?<!chua )(?<!chang )\bphai boi thuong (?:cho [\w ]{1,35}? )?nua thang", c_fold)
                and ("nua thang tien luong" not in ev_folded
                     or (re.search(r"khong (?:can |phai )?bao truoc", c_fold) and "trai phap luat" not in c_fold))):
            issues.append(ClaimVerificationIssue(
                "missing_condition", raw_claim,
                "Kết luận bồi thường nửa tháng lương chưa có căn cứ về việc đơn phương chấm dứt hợp đồng trái pháp luật.",
                "bound_conclusion",
                "Khi người lao động được nghỉ không cần báo trước theo khoản 2 Điều 35, riêng việc nghỉ ngay "
                "không làm phát sinh khoản bồi thường nửa tháng lương tại Điều 40.",
            ))
            continue
        if ("nguoi su dung lao dong phai thong bao ket qua thu viec" in ev_folded
                and re.search(r"\b(?:cong ty|doanh nghiep|nguoi su dung lao dong|nsdld) "
                              r"khong (?:can|phai|co nghia vu|bat buoc phai) thong bao (?:ve )?ket qua"
                              r"\b(?!(?: thu viec)? (?:bang|qua|truoc|som hon))", c_fold)
                and not re.search(r"khong dung khi|sai khi|khong the noi|khong co nghia la", c_fold)):
            issues.append(ClaimVerificationIssue(
                category="polarity_inversion", claim=raw_claim, resolution="bound_conclusion",
                reason="Khoản 1 Điều 27 buộc người sử dụng lao động thông báo kết quả khi kết thúc thử việc.",
                suggested_bound="Khi kết thúc thử việc, công ty phải thông báo kết quả cho người lao động.",
            ))
            continue
        negated_escalation = bool(_NEGATED_ESCALATION_RE.search(c_fold))
        if (_CLOSED_DISCIPLINE_LIST.search(c_fold)
                and any(form in c_fold for form in _DISCIPLINE_FORMS)
                and not all(form in full_ans_folded for form in _DISCIPLINE_FORMS)
                and ("dieu 124" in ev_folded or any(form in ev_folded for form in _DISCIPLINE_FORMS[:2]))
                and not re.search(r"\b(?:noi quy|truong hop nay|doi voi hanh vi|vi pham nay|vi du|chang han)\b", c_fold)):
            issues.append(ClaimVerificationIssue(
                category="incomplete_enumeration", claim=raw_claim, resolution="bound_conclusion",
                reason="Câu trả lời khẳng định danh sách hình thức kỷ luật là đầy đủ nhưng bỏ sót hình thức tại Điều 124.",
                suggested_bound="Trả lời trực tiếp hành vi đang xét. Nếu liệt kê toàn bộ, cần đối chiếu đủ bốn khoản Điều 124.",
            ))
            continue

        # 1. Modal escalation ("có thể / thỏa thuận" -> "chắc chắn / bắt buộc / đương nhiên")
        if not negated_escalation:
            if source_is_permissive_only and _STRONG_ESCALATION_RE.search(c_fold):
                issues.append(
                    ClaimVerificationIssue(
                        category="modal_escalation",
                        claim=raw_claim,
                        reason=(
                            "Nâng mức khẳng định vượt quá nguồn: điều khoản chỉ quy định 'có thể / theo thỏa thuận', "
                            "không cho phép kết luận 'chắc chắn / bắt buộc / đương nhiên'."
                        ),
                        resolution="bound_conclusion",
                        suggested_bound="Giới hạn kết luận ở mức 'có thể' hoặc phụ thuộc sự thỏa thuận của các bên theo đúng điều khoản.",
                    )
                )
                continue
            matched_targeted_modal = False
            for src_pat, clm_pat, reason in _TARGETED_MODAL_ESCALATION_RULES:
                if src_pat.search(ev_folded) and clm_pat.search(c_fold):
                    issues.append(
                        ClaimVerificationIssue(
                            category="modal_escalation",
                            claim=raw_claim,
                            reason=reason,
                            resolution="bound_conclusion",
                            suggested_bound="Nêu rõ đây là cơ chế có thể thực hiện hoặc phụ thuộc thỏa thuận/quy chế, không khẳng định bắt buộc hoặc đương nhiên.",
                        )
                    )
                    matched_targeted_modal = True
                    break
            if matched_targeted_modal:
                continue

        # 2. Dropped statutory exception ("trừ trường hợp" -> "trong mọi trường hợp / không có ngoại lệ")
        ans_without_denied_exception = re.sub(
            r"\b(?:tuyet doi\s+)?khong co (?:bat ky\s+)?ngoai le(?:\s+nao)?\b", "", full_ans_folded
        )
        if (
            source_has_exception
            and _CLAIM_UNIVERSAL_ABSOLUTE_RE.search(c_fold)
            and not _QUALIFIER_OR_EXCEPTION_RE.search(ans_without_denied_exception)
        ):
            issues.append(
                ClaimVerificationIssue(
                    category="dropped_exception",
                    claim=raw_claim,
                    reason=(
                        "Bỏ sót ngoại lệ luật định: văn bản nguồn có mệnh đề 'trừ trường hợp / ngoại trừ / không áp dụng đối với', "
                        "không được khẳng định tuyệt đối cho mọi trường hợp."
                    ),
                    resolution="bound_conclusion",
                    suggested_bound="Bổ sung đầy đủ ngoại lệ luật định ('trừ trường hợp...') và thu hẹp phạm vi kết luận.",
                )
            )
            continue

        # 3. Missing statutory condition ("khi có đủ / từ đủ ... năm" -> "đương nhiên được hưởng / không cần điều kiện")
        claim_without_condition_denial = re.sub(
            r"\b(?:ma\s+)?(?:khong can(?:\s+dap ung)?\s+dieu kien|khong phu thuoc(?:\s+vao)?\s+(?:dieu kien|thoi gian dong)|cu du tuoi|chi can nghi viec)\b",
            "",
            c_fold,
        )
        if (
            source_has_conditions
            and not negated_escalation
            and _UNCONDITIONAL_ENTITLEMENT_RE.search(c_fold)
            and not _CONDITION_MARKER_IN_CLAIM_RE.search(claim_without_condition_denial)
        ):
            issues.append(
                ClaimVerificationIssue(
                    category="missing_condition",
                    claim=raw_claim,
                    reason=(
                        "Thiếu điều kiện hưởng theo luật định: nguồn quy định điều kiện cụ thể (thời gian đóng, tỷ lệ suy giảm hoặc mốc thời hạn), "
                        "không hỗ trợ kết luận đương nhiên được hưởng vô điều kiện."
                    ),
                    resolution="request_clarification",
                    suggested_bound="Nêu rõ các điều kiện bắt buộc trong điều khoản và yêu cầu người hỏi bổ sung dữ kiện còn thiếu để đối chiếu.",
                )
            )
            continue

        # 4. Clause-level polarity / negation inversion
        if not _NEGATED_PERMISSION_BEFORE_RE.search(c_fold):
            matched_inversion = False
            for src_pat, clm_pat, reason in _PROHIBITION_INVERSION_RULES:
                if src_pat.search(ev_folded) and clm_pat.search(c_fold):
                    issues.append(
                        ClaimVerificationIssue(
                            category="polarity_inversion",
                            claim=raw_claim,
                            reason=reason,
                            resolution="bound_conclusion",
                            suggested_bound="Đính chính theo đúng chiều cấm/không áp dụng của điều khoản được viện dẫn.",
                        )
                    )
                    matched_inversion = True
                    break
            if matched_inversion:
                continue

        # 5. Subject / actor swap (employee vs employer, male vs female, voluntary vs compulsory BHXH, individual vs org fine)
        matched_swap = False
        for src_pat, clm_pat, reason in _SUBJECT_SWAP_RULES:
            if src_pat.search(ev_folded) and clm_pat.search(c_fold) and not _NEGATED_PERMISSION_BEFORE_RE.search(c_fold):
                # Note: for rule 0 ("khong duoc don phuong cham dut"), the claim itself contains "khong duoc", so check separately
                issues.append(
                    ClaimVerificationIssue(
                        category="subject_swap",
                        claim=raw_claim,
                        reason=reason,
                        resolution="bound_conclusion",
                        suggested_bound="Xác định đúng chủ thể áp dụng theo văn bản nguồn trước khi kết luận quyền hoặc nghĩa vụ.",
                    )
                )
                matched_swap = True
                break
        if matched_swap:
            continue
        # Check rule 0 explicitly when _NEGATED_PERMISSION_BEFORE_RE matched "khong duoc"
        src_p0, clm_p0, rsn_p0 = _SUBJECT_SWAP_RULES[0]
        if (
            src_p0.search(ev_folded)
            and clm_p0.search(c_fold)
            and not re.search(r"khong\s+cam\s+(?:nguoi\s+lao\s+dong|lao\s+dong\s+nu)", c_fold)
        ):
            issues.append(
                ClaimVerificationIssue(
                    category="subject_swap",
                    claim=raw_claim,
                    reason=rsn_p0,
                    resolution="bound_conclusion",
                    suggested_bound="Xác định đúng chủ thể áp dụng: điều cấm đơn phương chấm dứt tại Điều 37 áp dụng đối với người sử dụng lao động.",
                )
            )
            continue

    # 6. Cross-issue citation mismatch
    if cited_chunks:
        cross_err = check_cross_issue_citation_support(
            answer_text, cited_chunks, issue_text=issue_text
        )
        if cross_err:
            issues.append(
                ClaimVerificationIssue(
                    category="cross_issue_citation",
                    claim=claims[0] if claims else answer_text.strip(),
                    reason=cross_err,
                    resolution="bound_conclusion",
                    suggested_bound="Không dùng căn cứ của vấn đề khác để kết luận; yêu cầu truy hồi đúng điều khoản hoặc giới hạn kết luận.",
                )
            )

    return issues


def first_claim_guard_failure(
    answer_text: str,
    evidence_texts: Sequence[str],
    *,
    cited_chunks: Sequence[dict[str, Any]] | None = None,
    issue_text: str = "",
) -> ClaimVerificationIssue | None:
    """Return the first deterministic claim-verification failure, if any."""
    found = verify_answer_claims(
        answer_text,
        evidence_texts,
        cited_chunks=cited_chunks,
        issue_text=issue_text,
    )
    return found[0] if found else None


def bound_or_clarify_claim(issue: ClaimVerificationIssue) -> str:
    """Produce a safe bounded statement or clarification request when a claim fails verification."""
    if issue.resolution == "request_clarification":
        return (
            f"Chưa đủ dữ kiện để khẳng định quyền hưởng trong trường hợp này ({issue.reason}) "
            f"{issue.suggested_bound}"
        )
    return f"Giới hạn kết luận theo nguồn đã đối chiếu: {issue.reason} {issue.suggested_bound}"
