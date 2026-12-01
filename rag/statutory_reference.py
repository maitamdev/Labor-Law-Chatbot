"""Identify the named legal provision in a standalone lookup without folding point letters."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from rag.conversational import fold_vietnamese

LABOR = "VBHN_18_2026"
INSURANCE = "VBHN_58_2025"


def clean_article_title(title: str, document: str) -> str:
    # In consolidated PDFs, a superscript footnote can be extracted as digits
    # attached directly to the last word ("đình công74"). Preserve dates and B12.
    if document.startswith("VBHN_"):
        return re.sub(r"(?<=[a-zà-ỹđ][a-zà-ỹđ])\d{1,3}$", "", title.strip())
    return title.strip()


def article_title_key(title: str, document: str = "") -> str:
    return re.sub(r"\b(?:cac|nhung)\s+", "", fold_vietnamese(clean_article_title(title, document))).strip()


def index_article_titles(rows) -> dict[str, set[str]]:
    scopes: dict[str, set[str]] = {}
    for doc, number, title in {(r.get("doc_id"), r.get("article_number"), r.get("article_title"))
                               for r in rows if not r.get("scope_excluded")}:
        if doc and number and title:
            scopes.setdefault(article_title_key(title, doc), set()).add(f"{doc}#d{number}")
    return scopes


def unique_title_scope(scopes: dict[str, set[str]], key: str, document: str) -> str | None:
    hits = [cid for cid in scopes.get(key, ()) if not document or cid.partition("#")[0] == document]
    return hits[0] if len(hits) == 1 else None


def invalid_instrument(text: str) -> str:
    """Resolve the named instrument only when the question singles one out."""
    if "vo hieu" not in text:
        return ""
    contract = bool(re.search(r"\b(?:hdld|hop dong lao dong)\b", text))
    collective = bool(re.search(r"\b(?:thoa uoc|tuldtt)\b", text))
    if contract == collective:
        return ""
    return "contract" if contract else "collective"


def impairment_event(text: str) -> str:
    case = re.sub(r"(?:quy )?(?:bao hiem )?tai nan lao dong (?:va )?benh nghe nghiep", "", text)
    if (not re.search(r"suy giam|mat kha nang lao dong", case)
            or not re.search(r"bao nhieu|toi thieu|dieu kien|du (?:muc|dieu kien)|duoc huong", case)
            or re.search(r"boi thuong|luong huu|bao nhieu tien|muc tro cap|mot lan|hang thang|giam dinh", case)):
        return ""
    accident, disease = "tai nan" in case, "benh nghe nghiep" in case
    return ("tai nan lao dong" if accident else "benh nghe nghiep") if accident != disease else ""


def work_permit_attachment(text: str) -> str | None:
    """Distinguish the age of an attachment from the filing window for the permit itself."""
    if ("giay phep lao dong" not in text or re.search(r"cap lai|gia han|mien giay phep|khong thuoc dien|"
            r"hop phap hoa|le phi|co quan nao|xin o dau|truoc (?:khi|ngay).{0,25}(?:lam viec|bat dau)|"
            r"giai quyet ho so|nop ho so .{0,15}truoc|thoi han nop ho so", text)):
        return None
    items = [term for term in ("ly lich tu phap", "giay kham suc khoe", "ho chieu") if term in text]
    if len(items) == 1 and re.search(r"tu ngay cap|tinh (?:den|tu)|cach ngay|"
                                    r"bao lau|bao nhieu thang|may thang|thang truoc|thoi han|gia tri|con han|qua han", text):
        return "phieu ly lich tu phap" if items[0] == "ly lich tu phap" else items[0]
    return None


def procedural_heading(query: str) -> tuple[str, str] | None:
    """Nominate a statute heading from the instrument and the requested action."""
    text = fold_vietnamese(query)
    if (re.search(r"boi duong.{0,12}hien vat", text)
            and not re.search(r"xu phat|muc phat|khieu nai|tranh chap", text)):
        if re.search(r"doi (?:sang|thanh) tien|(?:tra|cap|nhan) (?:bang )?tien|tra vao luong|cong vao luong|to chuc", text):
            return "nguyen tac to chuc boi duong bang hien vat", "TT_24_2022"
        if re.search(r"dieu kien|doi tuong|ai duoc|truong hop nao", text):
            return "dieu kien duoc huong boi duong bang hien vat", "TT_24_2022"
        if re.search(r"bao nhieu|muc (?:tien|boi duong)|gia tri", text):
            return "muc boi duong bang hien vat", "TT_24_2022"
    if ("yeu to nguy hiem" in text and "yeu to co hai" in text and "kiem soat" in text
            and "nguyen tac" in text and not re.search(r"xu phat|boi duong", text)):
        return article_title_key("Nguyên tắc kiểm soát các yếu tố nguy hiểm, yếu tố có hại tại nơi làm việc"), "ND_39_2016"
    event = impairment_event(text)
    if event:
        return "dieu kien huong che do " + event, "L_84_2015"
    if employer_supports_union(text):
        return "trach nhiem cua nguoi su dung lao dong doi voi cong doan", "VBHN_90_2025"
    if "thong bao" in text and re.search(r"mien giay phep|khong thuoc dien cap giay phep", text) and "chuyen noi lam viec" not in text:
        return "trinh tu thu tuc cap giay xac nhan khong thuoc dien cap giay phep lao dong", "ND_219_2025"
    kind = invalid_instrument(text)
    if kind:
        instrument = "thoa uoc lao dong tap the" if kind == "collective" else "hop dong lao dong"
        if "tuyen" in text and re.search(r"\b(?:ai|co quan nao|tham quyen|toa nao)\b", text):
            return "tham quyen tuyen bo " + instrument + " vo hieu", LABOR
        if re.search(r"hau qua|xu ly|giai quyet quyen loi", text):
            return "xu ly " + instrument + " vo hieu", LABOR
        return instrument + " vo hieu", LABOR
    if "giay phep lao dong" not in text and "mien giay phep" not in text:
        return None
    if re.search(r"di lam viec o nuoc ngoai|hoat dong dich vu|dich vu viec lam|cho thue lai|so sanh|thong bao", text):
        return None
    if work_permit_attachment(text):
        return "ho so de nghi cap giay phep lao dong", "ND_219_2025"
    reissue, renew = "cap lai" in text, "gia han" in text
    if reissue and renew:
        return None
    exempt = bool(re.search(r"giay xac nhan|xac nhan (?:mien|khong thuoc dien)|mien giay phep", text))
    target = "giay xac nhan khong thuoc dien cap giay phep lao dong" if exempt else "giay phep lao dong"
    action = "cap lai" if reissue else "gia han" if renew else "cap"
    if (reissue and re.search(r"mat|hu hong|doi ten|doi ho chieu", text)
            and re.search(r"co (?:duoc|the)|truong hop nao|dieu kien", text)
            and not re.search(r"thoi han|bao lau|may ngay|nop o dau|ho so (?:gom|can giay)", text)):
        return f"truong hop cap lai {target}", "ND_219_2025"
    filing = bool(re.search(r"nop|giai quyet|xu ly ho so|nhan ket qua", text))
    if action != "cap" and (re.search(r"thoi han (?:cua |ghi tren )?(?:giay|phep)|(?:phep|giay).{0,55}thoi han|"
                                       r"(?:phep|giay).{0,40}con lai|con hieu luc (?:trong )?bao lau|"
                                       r"(?:gia han |toi da )?(?:may|bao nhieu) lan", text)
                            and not filing):
        return f"thoi han cua {target} duoc {action}", "ND_219_2025"
    if re.search(r"nop.{0,55}(?:bao lau|khoang thoi gian nao|may ngay|truoc ngay)|"
                 r"thoi han (?:giai quyet|xu ly|nop)|thu tuc|trinh tu", text):
        prefix = "trinh tu thu tuc" if action == "cap" and exempt else "trinh tu"
        return f"{prefix} {action} {target}", "ND_219_2025"
    if "ho so" in text and re.search(r"giay to|gom|chuan bi|thanh phan", text) and "lanh su" not in text:
        return f"ho so de nghi {action} {target}", "ND_219_2025"
    return None


def employer_supports_union(text: str) -> bool:
    return bool("cong doan" in text
                and re.search(r"nguoi su dung lao dong|nsdld|cong ty|doanh nghiep", text)
                and re.search(r"(?:tao|bao dam) dieu kien.{0,45}hoat dong|hoat dong cong doan.{0,35}tao dieu kien", text)
                and not re.search(r"kinh phi|doan phi|tien luong|dia diem|tai san|muc phat|xu phat|"
                                  r"phong hop|gio lam viec|luat cu|tren thuc te|khoi kien", text))


def definition_head(content: str) -> tuple[str, str] | None:
    """Read the defined expression and its actual statutory wording from a standalone passage."""
    body = re.sub(r"^(?:(?:Điều\s+\d+[\wđ]*\.[^\n]*\n)|(?:[0-9]+|[a-zđ]\d*)[.)]\s*)", "",
                  content.strip(), count=1, flags=re.I)
    before, separator, after = " ".join(body.split()).partition(" là ")
    if not separator or not after or re.search(r"[:;.?!]", before) or len(before.split()) > 28:
        return None
    key = re.sub(r"^(?:viec xac dinh|viec tinh|khai niem|thuat ngu) ", "", fold_vietnamese(before))
    return (key, after) if 2 <= len(key.split()) <= 24 else None


def requested_list_title(query: str) -> tuple[str, str] | None:
    """A list request whose entire remaining subject can be compared with a statute heading."""
    text = fold_vietnamese(query)
    overview = r" (?:duoc (?:phap luat )?quy dinh (?:nhu the nao|the nao|ra sao)|duoc quy dinh cu the (?:nhu the nao|ra sao))$"
    named_doc = ""
    for law, pattern in ((LABOR, r"(?:bo luat lao dong|blld)(?: 2019)?"),
                         (INSURANCE, r"luat (?:bao hiem xa hoi|bhxh)(?: 2024)?")):
        prefix = re.match(rf"^(?:theo )?{pattern}\s+(?:(?:quy dinh|cho biet)\s+)?", text)
        if prefix:
            named_doc, text = law, text[prefix.end():]
            break
        match = re.search(rf" (?:theo |trong |cua ){pattern}$", text)
        if match:
            named_doc, text = law, text[:match.start()]
            break
    authority = re.match(r"^(?:co quan nao|ai) (?:co|duoc giao) tham quyen (.+)$", text)
    if authority:
        return article_title_key("tham quyen " + authority[1]), named_doc
    cases = re.fullmatch(r"(?:trong )?(?:nhung |cac )?truong hop nao (.+)", text)
    if cases:
        subject = re.sub(r"\b(?:bi coi|duoc coi|duoc xem|bi xem) la ", "", cases[1])
        return article_title_key("truong hop " + subject), named_doc
    rights = re.fullmatch(r"((?:quyen|nghia vu|trach nhiem) cua (?:cac ben|nguoi lao dong|nguoi su dung lao dong).+?)"
                          r" (?:la gi|gom nhung gi|duoc quy dinh nhu the nao)", text)
    if rights:
        subject = re.sub(r"\bcac ben (?:nld|nguoi lao dong) va (?:nsdld|nguoi su dung lao dong) ", "cac ben ", rights[1])
        return article_title_key(subject.replace("ngay truoc va trong", "truoc va trong")), named_doc
    if not (re.search(r"\b(?:liet ke|ke ten|gom nhung|nhung .+ nao|cac .+ nao|co nhung)\b", text)
            or re.search(overview, text)):
        return None
    text = re.sub(r"^(?:(?:xin |vui long |hay )?(?:liet ke|ke ten|cho biet) |co nhung )", "", text)
    text = re.sub(overview, "", text)
    text = re.sub(r" (?:bao )?gom (?:nhung gi|(?:nhung|cac) (?:hinh thuc|truong hop|yeu cau|"
                  r"van de|noi dung|dieu kien|nguyen tac|buoc)(?: chinh)? nao)$", "", text)
    text = re.sub(r"\bkhi dien ra ", "khi ", text)
    title = article_title_key(re.sub(r"\bnao\b", "", text))
    return (" ".join(title.split()), named_doc) if len(title.split()) >= 3 else None


@dataclass(frozen=True)
class RequestedProvision:
    doc_id: str
    article: str
    clause: str
    point: str
    label: str

    @property
    def chunk_id(self) -> str:
        base = f"{self.doc_id}#d{self.article}"
        if self.clause:
            base += f"-k{self.clause}"
        return base + (f"-{self.point}" if self.point else "")


_POINT = r"(?:điểm|diem)\s+(?P<point>[a-zđ]\d*)\b"
_CLAUSE = r"(?:khoản|khoan)\s+(?P<clause>\d+[a-zđ]?)\b"
_ARTICLE = r"(?:điều|dieu)\s+(?P<article>\d+[a-zđ]?)\b"
_SEP = r"[\s,]+"
_UP = re.compile(rf"\b(?:{_POINT}{_SEP})?(?:{_CLAUSE}{_SEP})?{_ARTICLE}", re.I)
_DOWN = re.compile(rf"\b{_ARTICLE}{_SEP}{_CLAUSE}(?:{_SEP}{_POINT})?", re.I)
_LEAD = re.compile(r"(?:(?:cho (?:toi|minh|em) (?:xem|biet)|xem|tra cuu|trich dan|trich|noi dung) ?)?(?:nguyen van|toan van)?")
_TAIL = re.compile(r" (?:quy dinh (?:gi|the nao|nhu the nao)|noi gi|co noi dung gi|la gi)$")


def parse_requested_provision(query: str) -> RequestedProvision | None:
    text = unicodedata.normalize("NFC", query)
    if not re.search(r"\b(?:điều|dieu)\s+\d", text, re.I):
        return None
    for pattern in (_DOWN, _UP):
        match = pattern.search(text)
        if not match:
            continue
        before = fold_vietnamese(text[:match.start()])
        after = _TAIL.sub("", " " + fold_vietnamese(text[match.end():])).strip()
        if _LEAD.fullmatch(before):
            name = after.removeprefix("cua ")
        elif not after:
            name = before
        else:
            continue
        if re.fullmatch(r"(?:bo luat lao dong|blld)(?: (?:nam )?2019)?", name):
            doc_id, title = LABOR, "Bộ luật Lao động"
        elif re.fullmatch(r"luat (?:bao hiem xa hoi|bhxh)(?: (?:nam )?2024)?", name):
            doc_id, title = INSURANCE, "Luật Bảo hiểm xã hội"
        else:
            decree = re.fullmatch(r"(?:nghi dinh (?:so )?)?(\d{1,4}) (\d{4}) nd cp", name)
            if not decree:
                continue
            number, year = decree.groups()
            doc_id, title = f"ND_{int(number)}_{year}", f"Nghị định {number}/{year}/NĐ-CP"
        article, clause, point = ((match[k] or "").lower() for k in ("article", "clause", "point"))
        if point and not clause:
            return None
        return RequestedProvision(doc_id, article, clause, point, f"{match[0]} {title}")
    return None


def reference_in_fact_check(query: str) -> RequestedProvision | None:
    """Resolve a single named citation in a claim the user wants checked."""
    wording = fold_vietnamese(query)
    if not (re.search(r"\b(?:co dung|dung (?:the |vay |hay sai )?khong|kiem (?:tra|chung)|xac minh)\b", wording)
            or re.search(r"\bco (?:ghi|quy dinh|noi)\b.+\bkhong$", wording)):
        return None
    text = unicodedata.normalize("NFC", query)
    if len(list(re.finditer(_ARTICLE, text, re.I))) != 1:
        return None
    name = (r"(?:bộ luật lao động|bo luat lao dong|bllđ|blld)(?: (?:năm |nam )?2019)?|"
            r"(?:luật (?:bảo hiểm xã hội|bhxh)|luat (?:bao hiem xa hoi|bhxh))(?: (?:năm |nam )?2024)?|"
            r"(?:nghị định|nghi dinh) (?:(?:số|so) )?\d{1,4}/\d{4}/n[đd]-cp")
    for pattern in (_DOWN, _UP):
        for match in pattern.finditer(text):
            doc = re.match(rf"\s+(?:(?:của|cua) )?(?:{name})\b", text[match.end():], re.I)
            if doc:
                return parse_requested_provision(match[0] + doc[0])
    return None
