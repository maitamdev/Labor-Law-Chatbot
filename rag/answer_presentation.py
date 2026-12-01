"""Format issue headings and keep repeated questions out of the displayed answer."""
from __future__ import annotations

import re
import unicodedata

from rag.conversational import fold_vietnamese

_WORD = re.compile(r"\w+")
_INLINE_REFERENCE = (r"(?:\[\s*E\d+\s*\]|(?:điểm [a-zđ]\s+)?(?:khoản \d+\s+)?điều \d+[a-zđ]?"
                     r"(?:\s+bộ luật lao động(?: năm)?(?: \d{4})?)?)")
_REFERENCE_GROUP = re.compile(r"\(\s*(?:căn cứ\s*:\s*)?" + _INLINE_REFERENCE
                              + r"(?:\s*[,;]\s*" + _INLINE_REFERENCE + r")*\s*\)", re.I)
_END_INSTRUMENT = re.compile(r"\s+theo (?:quy định (?:tại|của) )?(?:nghị định|thông tư|nghị quyết) "
                             r"(?:số )?\d+(?:\.\d+)?/\d{4}/[\wĐđ-]+$", re.I)


def claim_wording(text: str) -> str:
    """Compare the actual claim without stripping qualifications or legal amounts."""
    plain = _REFERENCE_GROUP.sub("", text)
    plain = re.sub(r"\[\s*E\d+\s*\]|\(\s*E\d+\s*\)|\*+", "", plain, flags=re.I)
    # A list introducer is optional. Keep temporal qualifiers such as “sau 12 tháng”.
    plain = re.sub(r"\b(yêu cầu|nguyên tắc|điều kiện|trường hợp|chế độ)\s+sau(?: đây)?\s*:\s*(?=\S)",
                   r"\1 ", plain, flags=re.I)
    return " ".join(plain.split()).rstrip(" .").casefold()


def _merge_adjacent_repeated_claims(answer: str) -> str:
    paragraphs = re.split(r"\n\s*\n", answer)
    if len(paragraphs) < 2:
        return answer
    kept = []
    last = ""
    for paragraph in paragraphs:
        bare = re.sub(r"^[-*] ", "", paragraph.strip(), count=1)
        if kept and re.fullmatch(r"(?:theo|căn cứ(?: vào)?)\s+" + _INLINE_REFERENCE
                                 + r"(?:\s*[,;]\s*\(?" + _INLINE_REFERENCE + r"\)?)*[\s.,;]*", bare, re.I):
            # This is an unfinished source attribution, with no predicate or legal claim.
            # Keep the citations attached to the preceding answer.
            references = list(dict.fromkeys(re.findall(_INLINE_REFERENCE, bare, re.I)))
            kept[-1] = kept[-1].rstrip().removesuffix(".") + " (" + ", ".join(references) + ")."
            continue
        if kept and "\n" not in bare and len(bare.split()) >= 6:
            previous = re.sub(r"^[-*] ", "", kept[-1].strip(), count=1)
            # The model sometimes repeats the exact conclusion and citation
            # as a bullet immediately after a sentence naming the statute.
            attributed = re.fullmatch(r"Theo (?:Bộ luật|Luật|Nghị định|Thông tư|Nghị quyết) [^,\n]{2,75},\s*(.+)",
                                      previous, re.I)
            if attributed and attributed[1].casefold() == bare.casefold():
                continue
            # A citation at the end of the first statement is often omitted in its repeated bullet.
            # Compare the entire remainder, retaining different amounts, subjects and exceptions.
            previous_claim = claim_wording(previous)
            candidate = claim_wording(bare)
            # A yes/no opener can precede the same complete sentence in a bullet.
            # Compare the entire remainder, including conditions and citations.
            prev_text, next_text = previous.casefold(), bare.casefold()
            next_opener = re.match(r"^(?:có|không),\s+", next_text)
            if next_opener and next_text[next_opener.end():] == prev_text:
                kept[-1] = bare
                last = candidate
                continue
            prev_opener = re.match(r"^(?:có|không),\s+", prev_text)
            if prev_opener and prev_text[prev_opener.end():] == next_text:
                continue
            if _END_INSTRUMENT.search(previous_claim) and _END_INSTRUMENT.sub("", previous_claim) == candidate:
                continue
            if _END_INSTRUMENT.search(candidate) and _END_INSTRUMENT.sub("", candidate) == previous_claim:
                kept[-1] = bare
                last = candidate
                continue
        key = claim_wording(bare)
        key = re.sub(r"\s+theo quy định của pháp luật(?: lao động)?$", "", key)
        if ("\n" in bare or re.match(r"^(?:\d+[.)]|[>#`])", bare)
                or len(key.split()) < 5):
            key = ""
        if last and key:
            first, *tail = re.split(r"(?<=[.!?])\s+", bare, maxsplit=1)
            if tail and claim_wording(first) == last:
                # The later paragraph repeats the complete conclusion before giving a reason.
                # Preserve any separate attribution and every word of the new explanation.
                if not _REFERENCE_GROUP.search(first) and not re.search(r"\[E\d+\]", first):
                    kept.append(tail[0])
                    last = claim_wording(tail[0])
                    continue
        if key and key == last:
            refs = _REFERENCE_GROUP.findall(bare) + re.findall(r"\[E\d+\]", bare)
            previous = _REFERENCE_GROUP.findall(kept[-1]) + re.findall(r"\[E\d+\]", kept[-1])
            if refs and previous and refs != previous:
                kept.append(paragraph)
                continue
            if refs and not previous:
                kept[-1] = bare
            continue
        kept.append(paragraph)
        last = key
    return "\n\n".join(kept) if kept != paragraphs else answer


_QUESTION_LABEL = re.compile(r"^[\s#>*_]*(?:câu hỏi(?: của bạn)?|bạn hỏi)\s*[*_]*:\s*", re.I)
_ANSWER_LABEL = re.compile(r"^[\s#>*_]*(?:trả lời|câu trả lời)\s*[*_]*:[*_]*\s*", re.I)
_GUIDE_HEADING = re.compile(
    r"\A[ \t\r\n]*(?:#{1,6}[ \t]+)?(?:\*\*)?Cách đọc và áp dụng(?:\*\*)?:?[ \t]*\r?\n\s*(?=\S)", re.I,
)


def requests_verbatim(question: str) -> bool:
    text = fold_vietnamese(question)
    if re.search(r"\b(?:khong|khoi|dung) (?:can |muon |phai )?(?:trich |chep |in |dan |ghi |nhac )*(?:nguyen van|toan van|dieu luat)\b", text):
        return False
    return bool(re.search(r"\b(?:nguyen van|toan van|trich (?:dan )?(?:khoan|dieu) \d+)\b", text))


def issue_heading(number: int, label: str | None) -> str:
    title = (label or "").strip().lstrip("#").strip()
    title = re.sub(r"^(?:Vấn đề\s+\d+(?:\s*[:.\-]\s*|$)|\d+[.)](?:\s+|$))", "", title, flags=re.I)
    title = re.sub(r"^(?:(?:pháp luật|bộ luật|luật)(?: lao động)? )?quy định (?:như )?thế nào về (.+?)\??$",
                   r"Quy định về \1", title, flags=re.I)
    # Decomposed subquestions sometimes lose their terminal question mark.
    # A section number is sufficient when the only label is the question itself.
    question_wording = re.search(r"\b(?:bao nhieu|bao lau|may (?:ngay|gio|thang|nam)|nhu the nao|"
                                 r"tai sao|vi sao|lam the nao|the nao|ra sao|hay khong)\b|"
                                 r"\b(?:toi|em|minh|cong ty|nguoi lao dong)\b.+\bkhong$",
                                 fold_vietnamese(title))
    if not title or len(title) > 96 or "\n" in title or title.endswith("?") or question_wording:
        return f"### {number}."
    return f"### {number}. {title}"


def number_finding_sections(answer: str, findings: list[dict]) -> str:
    """Add issue markers to existing prose without replacing claims or quotations."""
    if len(findings) < 2 or not all(isinstance(f, dict) for f in findings):
        return answer
    prose, separator, appendix = answer.partition("\n### Nguyên văn")
    headings = list(re.finditer(r"(?m)^### ([^\n]+)$", prose))
    if len(headings) == len(findings):
        for idx, match in reversed(list(enumerate(headings, 1))):
            title = match[1]
            if title.startswith(("Điều ", "Lưu ý ", "Căn cứ ", "Nguyên văn")):
                return answer
            prose = prose[:match.start()] + issue_heading(idx, title) + prose[match.end():]
        return prose + separator + appendix
    if headings:
        return answer
    # Some answers have a lead-in, followed by findings in plain text or bullets.
    # Insert headings at the matched bodies while retaining surrounding explanation.
    blocks = []
    consumed = 0
    for idx, finding in enumerate(findings, 1):
        words = (finding.get("text") or "").split()
        if not words:
            return answer
        match = re.search(r"(?m)^(?:[-*] )?" + r"\s+".join(map(re.escape, words))
                          + r"(?=\s|$)", prose[consumed:])
        if not match:
            return answer
        before = prose[consumed:consumed + match.start()].strip()
        if before:
            blocks.append(before)
        body = re.sub(r"^[-*] ", "", match[0], count=1)
        blocks.append(issue_heading(idx, finding.get("issue")) + "\n\n" + body)
        consumed += match.end()
    return "\n\n".join(blocks) + prose[consumed:] + separator + appendix


def present_answer(answer: str, question: str, findings: list[dict] | None = None) -> str:
    """Clean known wrappers, including answers saved before the change."""
    text = _GUIDE_HEADING.sub("", answer, count=1)
    text = _GUIDE_HEADING.sub("", without_question_echo(text, question), count=1)
    if not requests_verbatim(question):
        text = _merge_adjacent_repeated_claims(text)
    return number_finding_sections(text, findings) if findings else text


def is_only_question_echo(answer: str, question: str) -> bool:
    """Catch an unchanged question presented as a conclusion, even with a citation."""
    if not answer or not question:
        return False
    body = re.split(r"(?mi)^\s*(?:#{1,5}\s*|\*\*)?(?:căn cứ pháp lý|nguyên văn điều khoản)\b", answer, maxsplit=1)[0]
    body = _ANSWER_LABEL.sub("", _QUESTION_LABEL.sub("", body.strip()))
    body = re.sub(r"\s*(?:\[(?:E\d+|SOURCE:[^\]]+)\]|\((?:điểm|khoản|điều|theo (?:điểm|khoản|điều)) "
                  r"[^()\n]{1,180}\))[\s*.!?,;]*$", "", body, flags=re.I)
    # A paraphrased heading followed only by a chain of citations still has no answer.
    # Match the whole attribution so a substantive final sentence cannot disappear.
    introduction, colon, source_only = body.partition(":")
    if colon and re.fullmatch(r"(?:\s*(?:theo|căn cứ(?: vào)?|và|[,().;*]|" + _INLINE_REFERENCE + r"))+\s*",
                              source_only, re.I):
        subject = fold_vietnamese(introduction)
        subject = re.sub(r" (?:duoc )?(?:xac dinh |quy dinh )?(?:dua tren |theo )?(?:cac |nhung )?"
                         r"(?:quy dinh |diem |noi dung )?(?:cu the )?(?:nhu )?sau(?: day)?$", "", subject)
        asked_subject = re.sub(r" (?:duoc )?(?:phap luat )?(?:xac dinh |quy dinh )?(?:nhu the nao|the nao|ra sao)$",
                               "", fold_vietnamese(question))
        if subject == asked_subject and len(subject.split()) >= 3:
            return True
    normalized = fold_vietnamese(body)
    asked = fold_vietnamese(question)
    return len(asked.split()) >= 4 and normalized.replace("hdld", "hop dong lao dong") == asked.replace("hdld", "hop dong lao dong")


def without_question_echo(answer: str, question: str) -> str:
    """Remove a repeated opening question, preserving the substantive answer and quotations."""
    if not answer or not question:
        return answer
    prompt = unicodedata.normalize("NFC", question)
    text = _QUESTION_LABEL.sub("", unicodedata.normalize("NFC", answer), count=1)
    # A scenario may end with a separate question after a factual narrative.
    candidates = [prompt]
    last = re.split(r"(?:[.!?]\s+|\n+|\bxin hỏi[, :]\s*)", prompt.strip().rstrip("?"), flags=re.I)[-1]
    if len(last.split()) >= 5 and last != prompt:
        candidates.append(last)
    for candidate in candidates:
        words = _WORD.findall(candidate.casefold())
        if not words:
            continue
        matches = _WORD.finditer(text)
        end = 0
        for expected in words:
            match = next(matches, None)
            if match is None or match[0].casefold() != expected:
                break
            end = match.end()
        else:
            # A shared subject ("Lương thử việc là ...") is a valid opening.
            if len(words) < 3 and not (text.lstrip().startswith("#") or
                                       re.match(r"\s*[?？]", text[end:]) or _QUESTION_LABEL.match(answer)):
                continue
            boundary = re.match(r'[^\w\n]*?(?:[?？:。！!]|\r?\n|\.(?=\s))', text[end:])
            if boundary:
                remainder = text[end + boundary.end():]
                if not boundary[0].endswith("\n"):
                    remainder = re.sub(r'^[*_”"»]+(?=\s|$)', "", remainder)
                remainder = _ANSWER_LABEL.sub("", remainder.lstrip(), count=1)
                if remainder.strip():
                    return remainder.strip()
    return answer
