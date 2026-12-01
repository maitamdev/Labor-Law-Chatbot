"""Match the requested benefit and question to the purpose and scope of a provision."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from rag.conversational import fold_vietnamese

_BENEFITS = {
    "pension": r"luong huu|che do huu tri|nghi huu",
    "maternity": r"thai san",
    "sickness": r"om dau",
    "unemployment": r"tro cap that nghiep|bao hiem that nghiep|\bbhtn\b",
    "cashout": r"(?:bao hiem xa hoi|bhxh) (?:mot|1) lan",
    "funeral": r"tro cap mai tang|mai tang phi",
    "monthly_survivor": r"(?:tro cap |tien )?tuat (?:hang|moi) thang",
    "lump_survivor": r"(?:tro cap |tien )?tuat (?:mot|1) lan",
}
_PURPOSES = {
    "eligibility": r"dieu kien (?:de |duoc |de duoc )?huong|doi tuong (?:duoc |thuoc dien )?huong|"
                   r"(?:bao nhieu|may) (?:nam|thang) (?:dong|tham gia)|"
                   r"(?:dong|tham gia).{0,35}(?:bao nhieu|may) (?:nam|thang).{0,48}(?:duoc|de) (?:nhan|huong)|"
                   r"(?:co phai |thuoc mot trong cac )?truong hop nao (?:cung|duoc|thi)|"
                   r"truong hop nao.{0,40}(?:co the|duoc) (?:nhan|huong)|co (?:thuoc truong hop|the de nghi|duoc phep|"
                   r"(?:the )?(?:tiep tuc )?duoc (?:huong|nhan|xet huong|xem xet))",
    "amount": r"muc (?:huong|luong huu|tro cap)|ty le (?:huong|luong huu)|bao nhieu (?:phan tram|tien)|"
              r"cach tinh (?:luong huu|tien|tro cap)|so tien (?:huong|nhan)|duoc tinh (?:giong|nhu the nao|the nao|ra sao)",
    "duration": r"(?:thoi gian|so ngay) (?:nghi (?:viec )?)?huong|(?:duoc|co the) (?:nghi|huong).{0,23}(?:bao lau|may ngay|bao nhieu ngay)|"
                r"(?:huong|nhan) (?:tro cap (?:that nghiep )?)?(?:trong |toi da )?(?:bao nhieu|may) thang\b",
    "dossier": r"(?:can|nop|chuan bi|gom|thanh phan) (?:nhung )?(?:giay to|ho so)|ho so .{0,40}(?:gom|can|giay to)",
}
_ADMIN_PURPOSES = {
    "adjustment": r"\bdieu chinh\b|co dinh suot|tang theo chi so gia",
    "commencement": r"\bthoi diem (?:bat dau |tinh )?(?:huong|nhan)\b|tu (?:ngay|thang) nao|"
                    r"\b(?:bat dau|tinh|nhan|huong) (?:tinh |ke )?tu (?:ngay|thang) .{1,75}? "
                    r"(?:hay|hoac) (?:ke |tinh )?(?:tu )?(?:ngay|thang)\b|\bbat dau tu khi nao\b",
    "preservation": r"\bbao luu\b|thoi gian (?:da )?dong.{0,35}(?:bi mat|duoc giu lai)",
    "earnings_base": r"binh quan (?:tien luong|thu nhap).{0,110}(?:thoi gian nao|may nam|bao nhieu nam|"
                     r"giai doan nao|toan bo thoi gian|nhung nam nao)|"
                     r"(?:may nam cuoi|bao nhieu nam cuoi).{0,65}binh quan (?:tien luong|thu nhap)",
}
_HEADINGS = {
    "eligibility": r"dieu kien huong|doi tuong (?:va dieu kien )?huong|^cac truong hop huong",
    "amount": r"\bmuc (?:huong|luong huu|tro cap|binh quan)|cach tinh",
    "duration": r"thoi gian (?:nghi (?:viec )?)?huong",
    "dossier": r"\bho so\b",
    "adjustment": r"^dieu chinh ",
    "commencement": r"\bthoi diem (?:bat dau |tinh )?huong\b",
    "preservation": r"^bao luu ",
    "earnings_base": r"^muc binh quan (?:tien luong|thu nhap) lam can cu dong",
}
_CLAUSE_PURPOSE = {
    "amount": re.compile(r"^(?:muc (?:huong|tro cap)|tien tro cap)\b"),
    "duration": re.compile(r"^thoi gian (?:nghi (?:viec )?)?huong\b"),
    "commencement": re.compile(r"^thoi diem (?:bat dau )?huong\b"),
}
_SPECIAL_SCOPE = (r"suy giam kha nang lao dong", r"cham soc con", r"mang thai ho", r"nhan (?:nuoi|con nuoi)",
                  r"kham thai", r"say thai", r"tranh thai", r"duong suc", r"khai thac than",
                  r"(?:khong|chua) du dieu kien", r"huu tri xa hoi")


@lru_cache(maxsize=4096)
def _heading(text: str) -> str:
    return fold_vietnamese(text)


@lru_cache(maxsize=2048)
def survivor_payment_status(text: str) -> str:
    """Whose record sets the rate: the deceased contributor's or the pensioner's."""
    text = re.split(r"\b(?:tinh (?:giong|tuong tu)|so voi) (?:nhu )?(?:truong hop )?", text, maxsplit=1)[0]
    text = re.sub(r"\b(?:chua|khong) (?:dang )?(?:tam dung )?huong luong huu\b", " ", text)
    text = re.sub(r"\b(?:than nhan|nguoi than) (?:cua ho )?(?:dang |da )?huong luong huu\b", " ", text)
    contributing = bool(re.search(r"\b(?:dang (?:tham gia|dong) (?:bhxh|bao hiem xa hoi)|"
                                  r"(?:dang |con )?bao luu thoi gian dong)\b", text))
    pensioner = bool(re.search(r"\b(?:dang |da |tam dung )huong (?:hoac dang tam dung huong )?luong huu\b", text))
    if contributing == pensioner:
        return ""
    return "contributor" if contributing else "pensioner"


def _payment_scope(row, lookup):
    """Follow a point's governing clause and any explicit reference naming the deceased."""
    meta = row.get("metadata") or row
    if not re.search(_BENEFITS["lump_survivor"], _heading(meta.get("article_title") or "")):
        return {}
    if not meta.get("source_role"):
        canonical = lookup(row["chunk_id"])
        if isinstance(canonical, dict):
            row, meta = canonical, canonical.get("metadata") or canonical
    if meta.get("source_role") != "FRAMEWORK_LAW":
        return {}
    if meta.get("point"):
        parent = lookup(row["chunk_id"].rsplit("-", 1)[0])
        if not isinstance(parent, dict):
            return {}
        row = parent
    body = _heading(row.get("content") or "")
    if not re.match(r"^(?:\d+ )?muc tro cap ", body):
        return {}
    ref = re.search(r"than nhan cua doi tuong quy dinh tai diem ([a-zđ]) khoan (\d+) dieu (\d+) cua luat nay", body)
    ref_id = f"{meta['doc_id']}#d{ref[3]}-k{ref[2]}-{ref[1]}" if ref else ""
    referenced = lookup(ref_id) if ref else None
    subject = _heading(referenced["content"]) if isinstance(referenced, dict) and referenced.get("content") else body
    status = survivor_payment_status(subject)
    return {"benefit_payment_status": status, "benefit_payment_reference": ref_id} if status else {}


def index_benefit_headings(rows):
    """Index actual statute headings once per corpus revision, including their parent section."""
    index = {name: [] for name in _BENEFITS}
    index["insurance_schemes"] = []
    by_id = {r["chunk_id"]: r for r in rows}
    for row in by_id.values():
        role = row.get("source_role")
        implementing_dossier = (role in {"IMPLEMENTING_DECREE", "IMPLEMENTING_CIRCULAR"}
                                and "ho so" in _heading(row.get("article_title") or ""))
        if (role != "FRAMEWORK_LAW" and not implementing_dossier) or not row.get("article_number"):
            continue
        heading = _heading(row.get("article_title") or "") + " " + _heading(row.get("section") or "")
        if role == "FRAMEWORK_LAW" and "che do bao hiem xa hoi" in heading:
            index["insurance_schemes"].append(row)
        for name, pattern in _BENEFITS.items():
            if re.search(pattern, heading):
                scope = _payment_scope(row, by_id.get) if name == "lump_survivor" else {}
                index[name].append(dict(row, **scope) if scope else row)
    return index


def _actor_opening(content: str) -> str:
    line = re.match(r"(?:[\wđ]+[.)]\s*)?(?:Đối với )?lao động (nam|nữ)\b", content, re.I)
    return line[1].lower() if line else ""


def insurance_schemes(text: str) -> set[str]:
    # "Có bắt buộc phải nhận?" asks about an obligation; it does not state
    # participation in compulsory insurance. Require the modifier's actual head.
    named = set(re.findall(r"\b(?:bao hiem xa hoi|bhxh|bao hiem|dong|tham gia|che do|chuong trinh)"
                           r" (bat buoc|tu nguyen)\b", text))
    if named:
        pair = re.search(r"\b(bat buoc|tu nguyen) (?:va|hoac|hay|lan|voi) (bat buoc|tu nguyen)\b", text)
        if pair and pair[1] in named:
            named.add(pair[2])
    if named:
        return named
    return {s for s, basis in (("bat buoc", "binh quan tien luong"), ("tu nguyen", "binh quan thu nhap"))
            if basis in text}


def worker_sexes(query: str) -> set[str]:
    # Keep the accents: the duration "15 năm" does not specify a male worker.
    text = re.sub(r"\b(?:việt|miền|phía|hà) nam\b", " ", query.lower())
    focused = re.search(r"(?:trường hợp|đối với) (?:lao động )?(nam|nữ) (?:của tôi|của em|thì sao)", text)
    if focused:
        return {focused[1]}
    if re.search(r"[à-ỹ]", text):
        return set(re.findall(r"\b(nam|nữ)\b", text))
    return {"nữ" if value == "nu" else "nam"
            for value in re.findall(r"(?:lao dong|gioi tinh|toi la|doi voi) (nam|nu)\b", text)}


@dataclass(frozen=True)
class BenefitRequest:
    benefit: str
    purpose: str
    scheme: str
    question: str
    sex: str

    def compatibility(self, chunk: dict) -> int:
        meta = chunk.get("metadata") or chunk
        title = _heading(meta.get("article_title") or "")
        section = _heading(meta.get("section") or "")
        if self.benefit == "insurance_schemes":
            if "che do bao hiem xa hoi" not in title:
                return 0
            text = _heading(chunk.get("content") or "")
            scheme = re.match(r"^(?:\d+ )?bao hiem xa hoi (bat buoc|tu nguyen) co cac che do", text)
            return int(bool(scheme and (not self.scheme or self.scheme == scheme[1])))
        if not re.search(_BENEFITS[self.benefit], title + " " + section):
            return 0
        if any(re.search(term, title) and not re.search(term, self.question) for term in _SPECIAL_SCOPE):
            return -1
        chapter = _heading(meta.get("chapter") or "")
        if self.scheme and any(s in chapter for s in ("tu nguyen", "bat buoc")) and self.scheme not in chapter:
            return -1
        if self.purpose == "adjustment" and not re.search(_BENEFITS[self.benefit], title):
            # A wage base and a pension in payment can both be adjusted.
            return -1
        content = str(chunk.get("content") or meta.get("content") or "")
        if self.benefit == "lump_survivor" and self.purpose == "amount":
            wanted = survivor_payment_status(self.question)
            actual = meta.get("benefit_payment_status") or survivor_payment_status(_heading(content[:220]))
            if wanted and actual and actual != wanted:
                return -1
            if wanted and actual == wanted and meta.get("benefit_payment_status"):
                return 1
        operative = _heading(re.sub(r"^\s*(?:\d+|[a-zđ])[.)]\s*", "", content.strip())[:150])
        if self.purpose == "dossier" and "ho so" in title:
            if re.search(r"^(?:ho so|thanh phan ho so).{0,100}\b(?:bao gom|gom|giam dinh gom)\b", operative):
                return 1
            if not meta.get("point") and re.match(r"muc huong|thoi gian huong|thoi diem huong|nop ho so|chinh phu quy dinh", operative):
                return -1
        if names_commencement(operative):
            # Individual clauses can set a start date even inside an amount article.
            return 1 if self.purpose == "commencement" else -1
        if self.purpose == "recipients":
            opening = _heading(content)
            if not content.rstrip().endswith(":") or not re.search(r"bao gom|sau day", opening):
                return -1
            subject = opening.partition("duoc huong")[0]
            if re.search(r"nguoi than|than nhan", self.question):
                return 1 if re.match(r"(?:\d+ )?than nhan\b", subject) else -1
            return 1 if re.match(r"(?:\d+ )?(?:nhung )?(?:doi tuong|nguoi lao dong|lao dong nu)\b", subject) else -1
        if self.sex:
            actor = _actor_opening(content)
            if actor and actor != self.sex and len(worker_sexes(content)) == 1:
                return -1
        purposes = {key for key, pattern in _HEADINGS.items() if re.search(pattern, title)}
        if len(purposes) > 1 and self.purpose in _CLAUSE_PURPOSE:
            # A shared article title can name several entitlements. Within it,
            # rank the clause that actually states the requested rule.
            for purpose, opening in _CLAUSE_PURPOSE.items():
                if opening.search(operative):
                    return 1 if purpose == self.purpose else -1
            if not meta.get("point"):
                return 0
        if not purposes and re.search(_BENEFITS[self.benefit], title):
            # When multiple questions share a statute title, the operative clause determines its purpose.
            text = _heading(content[:350])
            if re.search(r"duoc huong.{0,60}(?:khi |neu )?thuoc mot trong|(?:co quyen|duoc) de nghi.{0,65}(?:khi|neu)", text):
                purposes.add("eligibility")
            if content.rstrip().endswith(":") and re.search(r"sau day khi chet thi .{0,70}duoc nhan", text):
                purposes.add("eligibility")
            if re.search(r"^(?:\d+ )?(?:muc huong|muc tro cap)", text):
                purposes.add("amount")
        if not purposes and re.fullmatch(r"tro cap .+", title) and re.search(
                r"(?:mức trợ cấp|trợ cấp [\w ]+ một tháng).{0,110}(?:đồng|bằng|%)", " ".join(content.split()), re.I):
            purposes.add("amount")
        if self.purpose in purposes:
            return 1
        return -1 if purposes else 0

    def heading_candidates(self, rows, limit):
        """Keep the governing clause, or the worker's own point, plus a few alternatives."""
        matches = []
        question_scopes = [p for p in _SPECIAL_SCOPE if re.search(p, self.question)]
        monthly = bool(re.search(r"(?:hang|mot|moi) thang|phan tram", self.question))
        payment_status = survivor_payment_status(self.question) if self.benefit == "lump_survivor" and self.purpose == "amount" else ""
        for row in rows:
            if self.purpose != "dossier" and row.get("source_role") in {"IMPLEMENTING_DECREE", "IMPLEMENTING_CIRCULAR"}:
                continue
            if self.compatibility(row) != 1:
                continue
            title = _heading(row["article_title"])
            content = row.get("content") or ""
            point = row.get("point") or ""
            actor_match = bool(self.sex and point and _actor_opening(content) == self.sex)
            if point and not actor_match:
                continue
            specificity = sum(bool(re.search(p, title)) for p in question_scopes)
            period_match = self.purpose == "amount" and monthly and bool(re.search(r"(?:hằng|một|mỗi) tháng|\d+%", content, re.I))
            lead = str(row.get("clause_number") or "") in {"", "1"}
            subject_match = bool(payment_status and row.get("benefit_payment_status") == payment_status)
            lists_documents = (self.purpose == "dossier" and bool(re.match(
                r"(?:\d+ )?(?:ho so|thanh phan ho so).{0,100}\b(?:bao gom|gom)\b", _heading(content[:170]))))
            matches.append(((specificity, lists_documents, actor_match, subject_match, period_match, lead), row))
        matches.sort(key=lambda pair: pair[0], reverse=True)
        # Sample across articles before adding the second or third clause of one article.
        chosen, rest, seen = [], [], set()
        for _, row in matches:
            article = (row["doc_id"], row["article_number"])
            (rest if article in seen else chosen).append(row)
            seen.add(article)
        return (chosen + rest)[:limit]

    def order(self, rows: list[dict], lookup=None) -> list[dict]:
        if (callable(lookup) and self.benefit == "lump_survivor" and self.purpose == "amount"
                and survivor_payment_status(self.question)):
            scoped = []
            for row in rows:
                meta = row.get("metadata") or {}
                scope = {} if meta.get("benefit_payment_status") else _payment_scope(row, lookup)
                scoped.append(dict(row, metadata={**meta, **scope}) if scope else row)
            rows = scoped
        # Reserve a single matched framework provision. Preserve neural ordering
        # among the remaining compatible passages, including implementing decrees.
        anchors = [row for row in rows if row.get("benefit_heading_rank") and self.compatibility(row) == 1]
        anchors.sort(key=lambda row: row["benefit_heading_rank"])
        reserved = anchors[:2] if self.benefit == "insurance_schemes" and not self.scheme else anchors[:1]
        if reserved and not self.scheme and self.purpose == "eligibility":
            first = reserved[0].get("metadata") or reserved[0]
            scheme = insurance_schemes(_heading(first.get("chapter") or ""))
            if len(scheme) == 1:
                for row in anchors[1:]:
                    meta = row.get("metadata") or row
                    other = insurance_schemes(_heading(meta.get("chapter") or ""))
                    if (len(other) == 1 and scheme != other
                            and meta.get("article_title") == first.get("article_title")
                            and meta.get("doc_id") == first.get("doc_id")):
                        reserved.append(row)
                        break
        rated = [(row, self.compatibility(row)) for row in rows]
        if not any(n > 0 for _, n in rated):
            return rows
        reserved_ids = {r["chunk_id"] for r in reserved}
        return reserved + [r for r, n in rated if r.get("chunk_id") not in reserved_ids and n >= 0] + [r for r, n in rated if n < 0]


def names_commencement(folded_text: str) -> bool:
    return bool(re.match(_HEADINGS["commencement"], folded_text))


def named_benefits(folded_text: str) -> tuple[str, ...]:
    return tuple(key for key, pattern in _BENEFITS.items() if re.search(pattern, folded_text))


def benefit_request(query: str) -> BenefitRequest | None:
    text = fold_vietnamese(query)
    insurance = r"(?:bhxh|bao hiem xa hoi)(?: (?:bat buoc|tu nguyen)(?: (?:va|lan|hay) (?:bat buoc|tu nguyen))?)?"
    if re.fullmatch(r"(?:(?:xin |hay )?(?:liet ke|cho biet|ke ten) )?"
                    rf"(?:(?:(?:cac|nhung) )?che do (?:cua )?{insurance}(?: (?:bao )?gom nhung (?:gi|che do nao))?"
                    rf"|{insurance} (?:bao gom|gom|co) (?:nhung|cac) che do(?: nao)?)", text):
        schemes = insurance_schemes(text)
        return BenefitRequest("insurance_schemes", "list", next(iter(schemes)) if len(schemes) == 1 else "", text, "")
    subjects = list(named_benefits(text))
    if len(subjects) > 1:
        # A benefit can be a fact about the worker while the request concerns
        # a different right of their relative. Bind the explicit requested object.
        request_verb = r"(?:co (?:the )?(?:tiep tuc )?(?:duoc )?(?:nhan|huong|xet huong|xem xet(?: huong)?)|co quyen (?:nhan|huong)|" \
                       r"dieu kien (?:de )?huong|muc(?: huong)?|cach tinh|ho so (?:de )?huong|de nghi huong) "
        focus_text = re.sub(r"\b(?:khong|chua) (?:du|dap ung|thoa man) dieu kien (?:de )?(?:duoc )?huong\b", " ", text)
        focused = [key for key in subjects if re.search(request_verb + r"(?:che do )?(?:" + _BENEFITS[key] + ")", focus_text)
                   or re.search(r"(?:" + _BENEFITS[key] + r")(?: cho (?:than nhan|gia dinh))? (?:co )?duoc tinh\b", focus_text)]
        joined = any(re.search(r"\b(?:va|hoac|hay|voi) (?:(?:muc |che do |duoc |nhan |huong ){0,3})(?:" +
                               _BENEFITS[key] + ")", text) for key in subjects)
        if len(focused) == 1 and not joined and not re.search(r"so sanh|lua chon|chon giua", text):
            subjects = focused
    purposes = [k for k, pattern in _PURPOSES.items() if re.search(pattern, text)]
    if ("amount" in purposes and "eligibility" in purposes and
            re.search(r"(?:luong|thu nhap).{0,32}(?:bao nhieu|may) thang (?:da )?dong", text)
            and not re.search(r"dieu kien huong|va (?:phai |can )?dong", text)):
        purposes.remove("eligibility")
    if (not set(purposes) - {"eligibility"} and re.search(
            r"\b(?:nhung |cac )?(?:nguoi than|than nhan|doi tuong|nhom nguoi|nguoi lao dong) nao\b"
            r"|\b(?:nhung ai|ai) (?:co the )?duoc (?:nhan|huong)\b", text)):
        purposes = ["recipients"]
    administrative_text = re.sub(r"\b(?:dang|da|con|trong thoi gian) bao luu\b", " ", text) if purposes else text
    administrative = [k for k, pattern in _ADMIN_PURPOSES.items() if re.search(pattern, administrative_text)]
    if administrative:
        # A benefit amount or eligibility condition may be named as a premise
        # of an inquiry about adjustment, commencement or preservation.
        if re.search(r"\bva (?:muc huong|dieu kien huong|(?:can |chuan bi )?ho so|cach tinh)\b", text):
            return None
        purposes = administrative
        if purposes == ["preservation"] and "pension" in subjects:
            subjects = ["pension"]
    if "cashout" in subjects and not administrative:
        # Retirement age can be a condition of a different benefit the user requests.
        if re.search(r"(?:huong|nhan|rut) (?:bhxh|bao hiem xa hoi) (?:mot|1) lan", text) and not re.search(
                r"(?:khong muon|chua|khong) (?:rut|huong|nhan)|(?:chon|lua chon|so sanh)|"
                r"\b(?:hay|va) (?:nhan |huong )?luong huu|(?:muc|tinh) luong huu", text):
            subjects = ["cashout"]
            if not purposes and re.search(r"\b(?:duoc|co the|co thuoc).{0,75}\bkhong\b", text):
                purposes = ["eligibility"]
    if len(subjects) != 1 or len(purposes) != 1:
        return None
    schemes = insurance_schemes(text)
    sexes = worker_sexes(query)
    return BenefitRequest(subjects[0], purposes[0], next(iter(schemes)) if len(schemes) == 1 else "", text,
                          next(iter(sexes)) if len(sexes) == 1 else "")


def asks_remaining_benefit_cases(first: str, second: str) -> bool:
    """Keep a request for the other statutory grounds with the entitlement it qualifies."""
    if not re.match(r"(?:con )?(?:nhung |cac )?truong hop nao (?:khac |con )?(?:duoc |co the )?(?:nhan|huong)\b",
                    fold_vietnamese(second)):
        return False
    previous, extension = benefit_request(first), benefit_request(second)
    return bool(previous and extension and previous.purpose == extension.purpose == "eligibility"
                and previous.benefit == extension.benefit
                and (not extension.scheme or extension.scheme == previous.scheme)
                and (not extension.sex or extension.sex == previous.sex))


def asks_amount_limit(query: str) -> bool:
    return bool(re.fullmatch(r"(?:(?:co|con|va) )?(?:quy dinh )?(?:ve )?(?:muc |gioi han )"
                             r"(?:toi thieu|toi da|thap nhat|cao nhat)(?: (?:la |bang )?(?:bao nhieu|the nao|ra sao|hay khong|khong))?",
                             fold_vietnamese(query)))


def continues_payment_question(first: str, second: str) -> bool:
    extension = fold_vietnamese(second).partition(" boi canh ")[0]
    hypothetical = re.fullmatch(r"(?:neu|truong hop) (?:nguoi (?:do|nay)|ho) .{2,140}? thi muc (?:tro cap|huong)"
                                r"(?: nay| do)? (?:duoc )?(?:tinh )?(?:the nao|nhu the nao|ra sao|bao nhieu)", extension)
    if not (hypothetical or asks_amount_limit(extension)):
        return False
    main = benefit_request(first)
    return bool(main and main.purpose == "amount"
                and set(named_benefits(extension)) <= set(named_benefits(fold_vietnamese(first))))


def pension_amount_requested(query: str, facts: dict) -> bool:
    """A monetary formula needs a question about the pension amount, not merely age, sex or years."""
    q = fold_vietnamese(query)
    if not re.search(_BENEFITS["pension"], q) and not facts.get("years_early"):
        return False
    if any(re.search(pattern, q) for pattern in _ADMIN_PURPOSES.values()):
        return False
    if re.search(r"tro cap (?:thoi viec|mot lan)|bhxh mot lan", q):
        return False
    if re.search(r"(?:phan tram|ty le huong)", q) and not re.search(r"(?:bao nhieu|so) (?:tien|dong)", q):
        return False
    return bool(re.search(r"(?:tinh|uoc tinh|tien|so tien) (?:muc )?luong huu|"
                          r"(?:luong huu|nghi huu|linh|huong|nhan).{0,55}(?:bao nhieu|may trieu)"
                          r"(?! (?:nam|thang dong|tuoi|ngay|phan tram))", q)
                or (re.search(r"tinh (?:giup|gium|cho) (?:toi|em|minh)|uoc tinh so tien", q)
                    and facts.get("avg_salary") and facts.get("contribution_years") and facts.get("gender")))
