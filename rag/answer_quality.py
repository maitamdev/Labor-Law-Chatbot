"""Presentation requirements for broad legal questions, without adding legal facts."""

import re
from collections import OrderedDict
from typing import Sequence

from rag.conversational import fold_vietnamese
from rag.evidence_mapper import EvidenceBlock


def prior_completion(query: str, block: EvidenceBlock) -> str | None:
    """Answer a timing question from an explicit subject + action + prerequisite, retaining procedure."""
    q = fold_vietnamese(query)
    if not re.search(r"giua ky|truoc khi|chua (?:hoan thanh|xong|het ky)|ngay hay|doi ngay|"
                     r"(?:tu |ke tu )?khi nao|thoi diem nao|dieu chinh ngay", q):
        return None
    body = " ".join(re.sub(r"^Điều [^\n]+\n", "", block.content).split())
    match = re.search(r"(?:^|(?<=\.)\s+)Việc (.{4,150}?) (?:chỉ )?được thực hiện sau khi (.{4,220}?)\.(?:$|\s)", body)
    if not match or re.search(r"trừ trường hợp|ngoại trừ", body, re.I):
        return None
    action, condition = match.groups()
    subject = fold_vietnamese(action)
    # Match an actual object of the action, not just the generic verbs đổi or thực hiện.
    objects = [fold_vietnamese(part).removeprefix("thay doi ").split(" lam can cu")[0]
               for part in action.split(", ")]
    if not any(len(obj.split()) >= 2 and obj in q for obj in objects):
        return None
    if subject.startswith("thay doi ") and not re.search(r"\b(?:thay doi|dieu chinh|doi|chuyen sang)\b", q):
        return None
    guide = f"Việc {action} chỉ thực hiện được **sau khi {condition}**."
    if re.search(r"\bgiua ky\b", q) and "đã hoàn thành xong phương thức đóng" in condition:
        guide = ("Bạn cần hoàn thành kỳ đóng theo phương thức và mức thu nhập đã chọn. "
                 "**Bạn chỉ được áp dụng thay đổi sau khi hoàn thành kỳ đó.**")
    filing = re.search(r"\bthì (nộp [^.]+ cho [^.]+)\.", body)
    if filing:
        guide += "\n\nKhi muốn thay đổi, bạn " + filing[1] + "."
    return guide


def scoped_exclusion(query: str, content: str, article: str, clause: str) -> str | None:
    """Bind a negative conclusion to the precise subset named in the source clause."""
    rule = re.sub(r"^\s*\d+[.)]\s*", "", " ".join(content.split())).strip()
    exclusion = re.fullmatch(r"Không áp dụng (.+?) đối với (.+?) quy định tại ((?:các )?điểm [a-zđ ,và]+ "
                             r"khoản \d+) Điều này là người (.+?)[.]?", rule, re.I)
    if not exclusion:
        return None
    benefit, actor, scope, conditions = exclusion.groups()
    q = fold_vietnamese(query).replace("nguoi than", "than nhan")
    if (fold_vietnamese(actor) not in q or fold_vietnamese(benefit) not in q
            or re.search(r"khong (?:dang|con) huong|chua (?:dang )?huong|khong huong|chua duoc huong", q)):
        return None
    actor_text = q.partition(fold_vietnamese(actor))[2]
    grounds = re.split(r"\s+hoặc\s+(?=đang\b|là người\b)", conditions.rstrip("."), flags=re.I)
    # Commas often enumerate benefits sharing the same monetary threshold.
    # Preserve the complete branch and check whose status the question describes.
    matches = []
    for ground in grounds:
        lead = fold_vietnamese(ground.split(",")[0])
        before, hit, _ = actor_text.partition(lead)
        if (len(lead.split()) >= 4 and hit and len(before.split()) <= 22
                and not re.search(r"\b(?:nguoi (?:chet|mat|lao dong)|nguoi tham gia|nguoi de lai)\b", before)):
            matches.append(ground)
    if len(matches) != 1:
        return None
    condition = matches[0]
    return (f"**Khoản {clause} Điều {article} chỉ loại trừ {actor} thuộc {scope} Điều {article}.** "
            f"Đối với nhóm này, luật quy định không áp dụng {benefit} nếu họ {condition}.")


def complete_rate_basis(query: str, answer: str, block: EvidenceBlock) -> str | None:
    """Retain the averaging period that defines a quoted statutory percentage."""
    q, draft = fold_vietnamese(query), fold_vietnamese(answer)
    if not re.search(r"bao nhieu phan tram|may phan tram|cach tinh|tinh (?:theo|bang) muc nao|ty le", q):
        return None
    # Keep individual salary calculations, requests about procedures and comparisons intact.
    if re.search(r"\b(?:toi|cua em|ho so|thu tuc|so sanh|bao nhieu tien|trieu dong|tinh tong)\b", q):
        return None
    lines = re.sub(r"^\s*\d+[.)]\s*", "", block.content).strip().splitlines()
    paragraphs = [line.strip() for line in lines if line.strip()]
    if not paragraphs or len(paragraphs) > 2 or len(" ".join(paragraphs).split()) > 165:
        return None
    rule = paragraphs[0]
    rate = re.search(r"\b(\d+(?:[,.]\d+)?)\s*%", rule)
    if not rate or not re.search(r"\b" + re.escape(rate[1]) + r"\s*(?:%|phần trăm)", answer, re.I):
        return None
    if "binh quan" not in draft or "binh quan" not in fold_vietnamese(rule):
        return None
    period = re.search(r"\b0*(\d+) (thang|ngay|nam) (?:gan nhat|lien ke|lien tuc)\b", fold_vietnamese(rule))
    if not period or re.search(r"\b0*" + re.escape(period[1]) + r" " + period[2] + r"\b", draft):
        return None
    # Apply only to this one verified rule. A list or several rates may require a case distinction.
    if len(re.findall(r"\d+(?:[,.]\d+)?\s*%", " ".join(paragraphs))) != 1:
        return None
    if len(paragraphs) == 2 and not re.match(r"(?:Đối với|Nếu|Trường hợp)\b", paragraphs[1], re.I):
        return None
    compact = re.sub(r" của người lao động quy định tại các điều [\d, và]+ của Luật này(?= bằng)", "", rule)
    if len(paragraphs) == 1:
        return compact.rstrip(".") + f" [{block.evidence_id}]."
    exception = paragraphs[1]
    short_period = re.fullmatch(
        r"Đối với người lao động đóng (.+?) chưa đủ (\d+) tháng thì .+? quy định tại (?:Điều|khoản) .+? "
        r"của Luật này là (mức bình quân .+?của các tháng đã đóng)\.", exception, re.I)
    if short_period and block.clause_number and block.article_number:
        exception = (f"Nếu người lao động đóng {short_period[1]} chưa đủ {int(short_period[2])} tháng, "
                     f"chỉ những trường hợp được liệt kê riêng tại khoản {block.clause_number} Điều {block.article_number} "
                     f"mới áp dụng {short_period[3]}.")
    return f"1. {compact.rstrip('.')} [{block.evidence_id}].\n\n2. {exception.rstrip('.')} [{block.evidence_id}]."


def scoped_statutory_alternative(query: str, answer: str, block: EvidenceBlock) -> str | None:
    """Restore a qualifier when the draft quotes its consequence as a general entitlement."""
    content = re.sub(r"^\s*Điều\s+[\d\w]+\.[^\n]*\n|^\s*\d+[.)]\s*", "", block.content).strip()
    if len(content.split()) > 170 or re.search(r"\n\s*[a-zđ\d]+[.)]", content):
        return None
    parts = re.split(r"[;.]\s+(?=(?:trường hợp|nếu)\b)", content, flags=re.I)
    if len(parts) != 2 or not all(part.strip() for part in parts):
        return None
    condition, separator, outcome = fold_vietnamese(parts[1]).partition(" thi ")
    condition = re.sub(r"^(?:truong hop|neu) ", "", condition)
    response, question = fold_vietnamese(answer), fold_vietnamese(query)
    if not separator or len(condition.split()) < 2 or condition in question:
        return None
    if re.search(r"\b(?:neu|truong hop|ngoai tru|khi khong con)\b", response) or condition in response:
        return None
    # Anchor the repair to distinctive wording of the conditional outcome.
    # Boilerplate about either party alone does not warrant replacing a reply.
    outcome = re.sub(r"\b(?:nguoi su dung lao dong|nguoi lao dong|bo luat lao dong)\b", "", outcome)
    words = outcome.split()
    if not any(" ".join(words[i:i + 6]) in response for i in range(len(words) - 5)):
        return None
    return "\n\n".join(f"{i}. {part[0].upper() + part[1:].rstrip('.')} [{block.evidence_id}]."
                       for i, part in enumerate(parts, 1))


def complete_joint_entitlement(query: str, answer: str, block: EvidenceBlock) -> str | None:
    """Retain cumulative prerequisites when a short response asserts the outcome of a single clause."""
    body = re.sub(r"^\s*\d+[.)]\s*", "", " ".join(block.content.split())).strip().rstrip(".")
    if len(body.split()) > 150 or re.search(r"[:;]|\.\s+[A-ZĐ]", body):
        return None
    rule = re.fullmatch(r"(Công dân|Người lao động|Người tham gia)(.+?),\s*(?:nếu|khi) (.+?) thì "
                        r"(?:được|có quyền) (?:hưởng|nhận) (.+)", body, re.I)
    if not rule:
        return None
    group, description, condition, outcome = rule.groups()
    clauses = re.split(r"\s+(?:và|mà)\s+", condition)
    if len(clauses) < 2 or re.search(r"\bhoặc\b", condition):
        return None
    benefit = re.split(r" (?:từ |theo |quy định |tại )", outcome, maxsplit=1)[0]
    q, draft = fold_vietnamese(query), fold_vietnamese(answer)
    if (len(benefit.split()) < 2 or fold_vietnamese(benefit) not in q or fold_vietnamese(benefit) not in draft
            or not re.search(r"duoc|co quyen|co the|dieu kien", draft) or re.search(r"khong (?:duoc|the) (?:huong|nhan|lua chon)", draft)):
        return None
    if all(fold_vietnamese(part) in draft for part in clauses):
        return None
    benefit_text = re.split(r" theo quy định tại ", outcome, maxsplit=1)[0]
    condition = re.sub(r" và không bảo lưu mà có yêu cầu$",
                       ", không bảo lưu thời gian đóng bảo hiểm xã hội và có đề nghị hưởng khoản này", condition)
    condition = re.sub(r" mà có yêu cầu$", " và có đề nghị hưởng khoản này", condition)
    return (f"Bạn có thể đề nghị hưởng {benefit_text} khi đáp ứng đủ các điều kiện sau.\n\n"
            f"1. Bạn phải là {group.lower()}{description} [{block.evidence_id}].\n\n"
            f"2. Bạn {condition} [{block.evidence_id}].")


def complete_listed_condition(query: str, draft: str, cited: Sequence[EvidenceBlock],
                              available: Sequence[EvidenceBlock]) -> tuple[str, list[EvidenceBlock]] | None:
    """A qualifying point inherits its parent's prerequisites and all of its own thresholds."""
    points = [block for block in cited if block.point]
    if len(points) != 1:
        return None
    point = points[0]
    if point.point is None:
        return None
    parent_id = point.chunk_id.rsplit("-", 1)[0]
    # A second actor's clause in the same article must not override the one
    # point that the draft actually relied on. A separate article can describe
    # another issue and is outside this single-point repair.
    if any((block.document_no, block.article_number) != (point.document_no, point.article_number) for block in cited):
        return None
    # A compact point may already contain the legal lead-in when the parent
    # was not sent as a separate evidence block.
    parent = next((block for block in available if block.chunk_id == parent_id), point)
    intro = re.sub(r"^\s*\d+[.)]\s*", "", parent.content.partition(":")[0].strip())
    reading = re.fullmatch(r"(.{4,260}?)\s+(?:thì\s+)?được hưởng (.{3,65}?) nếu thuộc một trong "
                           r"(?:các|những) trường hợp sau đây", " ".join(intro.split()), re.I)
    if not reading:
        return None
    conditions, benefit = reading.groups()
    q, answer = fold_vietnamese(query), fold_vietnamese(draft)
    q = q.replace("bhxh", "bao hiem xa hoi")
    if (fold_vietnamese(benefit) not in q or not re.search(r"truong hop|dieu kien|co the|co duoc|duoc huong", q)
            or re.search(r"bao nhieu tien|cach tinh|ho so gom|khong (?:duoc|the) huong", q)):
        return None
    part = re.search(rf"(?:^|\n)\s*{re.escape(point.point)}\)\s*(.+)$", point.content, re.I)
    if not part:
        return None
    rule = part[1].strip().rstrip(";.")
    if len(rule.split()) > 150 or ";" in rule:
        return None
    limits = re.findall(r"\b(?:sau|tu du|it nhat|toi da|chua du|khong qua|duoi|tren) (\d+) (ngay|thang|nam)\b",
                        fold_vietnamese(rule))
    if len(limits) < 2:
        return None
    all_present = all(re.search(rf"\b0*{int(n)} {unit}\b", answer) for n, unit in limits)
    joined = re.search(r"\b(?:va|ma) (?:co thoi gian dong|chua du)\b", fold_vietnamese(rule))
    alternatives = re.search(r"mot trong (?:hai|cac) (?:truong hop|dieu kien)|chi can mot", answer)
    if all_present and not (joined and alternatives):
        return None
    intro = re.sub(r"^Đối tượng quy định tại", "Bạn thuộc nhóm quy định tại", conditions, flags=re.I)
    law = (parent.document_title or parent.document_no).split(" - ")[-1]
    intro = intro.replace(" của Luật này", " của " + law).replace(" mà có đề nghị", " và có đề nghị hưởng")
    intro = intro.replace(law + " đã ", law + ", đã ")
    return (f"Bạn có thể đề nghị hưởng {benefit} theo trường hợp này khi đáp ứng đủ hai nhóm điều kiện.\n\n"
            f"1. {intro} [{parent.evidence_id}].\n\n2. {rule} [{point.evidence_id}].",
            [point] if parent is point else [parent, point])


def is_overview_question(query: str) -> bool:
    text = fold_vietnamese(query)
    if re.search(r"\b(?:tom tat|ngan gon|ngan nhat|mot cau|1 cau|vai dong)\b", text):
        return False
    return bool(re.search(
        r"\b(?:quy dinh (?:phap luat )?ve|cac truong hop|cac dieu kien|tong quan|"
        r"dieu kien|cach tinh|thu tuc|doi tuong|bao nhieu ngay|toi da bao nhieu)\b", text,
    ))


def needs_overview_expansion(query: str, answer: str, evidence_count: int, *, evidence_complete: bool = True) -> bool:
    """A one-line signpost to several provisions is not a usable overview."""
    if evidence_count < 1 or not is_overview_question(query):
        return False
    if not evidence_complete or not answer.strip():
        return True
    text = fold_vietnamese(answer)
    # A short, complete factual answer does not need an outline. Expand a
    # bare reference when the reader would still have to look up the answer.
    refers_to_rule = re.search(r"\b(?:theo dieu|tai dieu|doi chieu|xem quy dinh|dung thu tuc|"
                              r"truong hop luat dinh|trinh tu luat dinh|theo quy dinh)\b", text)
    concrete_amount = re.search(r"\b\d+\s+(?:ngay|gio|thang|nam|lan|dong|phan tram)\b", text) or re.search(r"\d+\s*%", answer)
    return bool(refers_to_rule and not concrete_amount and len(text.split()) < 35)


def overview_evidence_is_complete(blocks: Sequence[EvidenceBlock], evidence_ids: Sequence[str]) -> bool:
    """Require coverage of distinct supplied provisions, not a long citation list."""
    parents = {(b.document_no, b.article_number, b.clause_number) for b in blocks if not b.point}
    mentioned = {token.strip('[]').upper() for token in evidence_ids}
    required, covered = set(), set()
    for block in blocks:
        clause = (block.document_no, block.article_number, block.clause_number)
        if block.point and clause in parents:
            # Citing a whole clause covers its points, but citing one point
            # cannot stand in for the other points of that supplied clause.
            continue
        key = clause + (block.point,)
        required.add(key)
        if block.evidence_id.upper() in mentioned:
            covered.add(key)
    return required.issubset(covered)


def grounded_overview(blocks: Sequence[EvidenceBlock]) -> str:
    """Last-resort readable outline of supplied provisions, with no invented rules.

    The caller limits blocks to the single issue's verified sources. Full
    clauses cover their already-included points; do not repeat both versions.
    """
    full_clauses: dict[tuple[str, int | str | None, int | str | None], str] = {
        (b.document_no, b.article_number, b.clause_number): b.content
        for b in blocks if not b.point and b.clause_number is not None
    }
    articles: dict[tuple, list[EvidenceBlock]] = OrderedDict()
    for block in blocks:
        parent = full_clauses.get((block.document_no, block.article_number, block.clause_number), "")
        if block.point and all(line.strip() in parent for line in block.content.splitlines() if line.strip()):
            continue
        articles.setdefault((block.document_no, block.article_number, block.article_title), []).append(block)

    sections = []
    for (_, _, title), provisions in articles.items():
        parts = [f"### {title or 'Quy định áp dụng'}"]
        for block in provisions:
            # Verbatim cross-references inside supplied statutory provisions are
            # preserved; OutputValidator/CitationSanitizer allow cross-referenced
            # articles extracted from active EvidenceBlocks.
            content = block.content
            if re.search(r"(?m)^\s*\|.*\|\s*$", content):
                # A legal schedule is tabular evidence. Collapsing rows into a
                # single bullet can pair one worker's age or amount with another's.
                body = re.sub(r"^\s*\d+[.)]\s*", "", content).strip()
                parts.append(body + f"\n\n([{block.evidence_id}]).")
                continue
            lines = re.split(r"\n(?=[a-zđ]\d*\)\s)", content)
            lead = re.sub(r"^\s*\d+[.)]\s*", "", lines[0]).strip()
            if len(lines) > 1:
                parts.append(f"**{lead}**")
                parts.extend(f"{i}. " + re.sub(r"^[a-zđ]\d*\)\s*", "", line).replace("\n", " ")
                             for i, line in enumerate(lines[1:], 1))
            else:
                parts.append("- " + lead.replace("\n", " "))
            parts[-1] += f" ([{block.evidence_id}])."
        sections.append("\n\n".join(parts))
    return "\n\n".join(sections)


OVERVIEW_EXPLANATION_INSTRUCTION = (
    "[GIẢI THÍCH ĐẦY ĐỦ CHO CÂU HỎI TỔNG QUAN]\n"
    "Câu đầu nêu kết quả. Nếu có nhiều trường hợp, đánh số 1., 2., 3. Mỗi ý nêu đối tượng, điều kiện và kết quả "
    "bằng một câu trọn nghĩa để người đọc xác định được trường hợp của mình. Chỉ nêu thủ tục và ngoại lệ liên quan. "
    "Không được thay phần liệt kê bằng câu 'thuộc các trường hợp tại Điều...' hoặc 'tuân thủ trình tự luật định'. "
    "Không thêm thời hạn, mức phạt hay tình tiết ngoài các khối căn cứ. "
    "Mỗi nhận định gắn mã [E...] sau câu; không tự ghi số Điều/Khoản/Điểm hoặc viện dẫn chéo. "
    "Mỗi nhận định cần có evidence_ids tương ứng trong finding. Giữ nguyên schema JSON."
)
