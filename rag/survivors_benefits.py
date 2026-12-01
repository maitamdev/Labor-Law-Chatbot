"""Apply alternative grounds in a retrieved survivor-benefit clause to the facts supplied."""
from __future__ import annotations

import re
from dataclasses import replace

from rag.benefit_evidence import insurance_schemes
from rag.calculation_inputs import contribution_years
from rag.conversational import fold_vietnamese
from rag.statutory_lookup import LookupTopic, complete_topic_context


def survivor_payment(query, builder, candidates, request) -> LookupTopic | None:
    from rag.benefit_evidence import survivor_payment_status
    from rag.evidence_mapper import enumerated_clause_points
    status = survivor_payment_status(request.question)
    if not status or re.search(r"\d+(?:[.,]\d+)? (?:trieu|nghin|dong|nam dong|thang dong)|"
                               r"(?:dong|huong) (?:duoc |da )?\d+ (?:thang|nam)|tai nan lao dong|benh nghe nghiep", request.question):
        return None
    wanted = {c["chunk_id"] for c in candidates}
    headings = builder._corpus_cache["benefit_headings"][request.benefit]
    applicable = [r for r in headings if r["chunk_id"] in wanted and r.get("benefit_payment_status") == status]
    if len(applicable) != 1 and (request.scheme or status != "pensioner"):
        return None
    if not applicable or (not request.scheme and status == "contributor"):
        return None
    ids = [r["chunk_id"] for r in applicable]
    ids.extend(r["benefit_payment_reference"] for r in applicable if r.get("benefit_payment_reference"))
    comparison = []
    if status == "pensioner" and re.search(r"(?:tinh giong|so voi) (?:truong hop )?nguoi dang (?:tham gia|dong)", request.question):
        comparison = [r for r in headings if r.get("benefit_payment_status") == "contributor"
                      and (not request.scheme or insurance_schemes(fold_vietnamese(r.get("chapter") or "")) == {request.scheme})]
        if not comparison:
            return None
        ids.extend(r["chunk_id"] for r in comparison)
    row = applicable[0]
    mixed_floor = None
    if request.scheme == "tu nguyen" and status == "contributor" and re.search(r"toi thieu|thap nhat", request.question):
        siblings = builder._corpus_cache["by_article"][(row["doc_id"], str(row["article_number"]))]
        mixed_floor = next((r for r in siblings if not r.get("point") and
                            re.search(r"có cả thời gian đóng.+bắt buộc.+tự nguyện.+tối thiểu", r["content"])), None)
        if not mixed_floor:
            return None
        ids.append(mixed_floor["chunk_id"])
    topic = LookupTopic("survivor_payment", "", (), "", applicability_query=query, exact_chunk_ids=tuple(ids))
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    blocks = {b.chunk_id: b.content for b in context.evidence_blocks}
    points = enumerated_clause_points(blocks[row["chunk_id"]])
    if not points or any(enumerated_clause_points(blocks[r["chunk_id"]]) != points for r in applicable[1:]):
        return None
    if status == "pensioner":
        lead = "Khi người đang hưởng hoặc tạm dừng hưởng lương hưu qua đời, trợ cấp tuất một lần phụ thuộc vào thời gian người đó đã hưởng lương hưu."
        if comparison:
            if not all("số năm" in blocks[r["chunk_id"]] for r in comparison):
                return None
            lead = "Hai trường hợp có cách tính khác nhau. Với người đang đóng BHXH, số năm đóng là căn cứ tính trợ cấp. " + lead
        return replace(topic, guide=lead + "\n\n" + "\n\n".join(f"{n}. {s}." for n, s in enumerate(points, 1)))
    basis = re.search(r"mức bình quân (tiền lương|thu nhập) làm căn cứ đóng bảo hiểm xã hội", blocks[row["chunk_id"]])
    if not basis:
        return None
    lead = f"Trợ cấp tuất một lần cho thân nhân được tính theo số năm người mất đã đóng BHXH và mức bình quân {basis[1]} làm căn cứ đóng."
    rules = []
    carry = ""
    for point in points:
        first, _, rest = point.partition(". Trường hợp ")
        amount = re.fullmatch(r"Bằng ([\d,]+) (tháng|lần) (?:của )?mức bình quân (?:tiền lương|thu nhập) "
                              r"làm căn cứ đóng bảo hiểm xã hội (?:cho|đối với) (?:các|những) năm đóng bảo hiểm xã hội (.+)", first)
        if amount:
            rules.append(f"Với mỗi năm đóng {amount[3]}, thân nhân được tính **{amount[1].lstrip('0') or '0'} "
                         f"{amount[2]} mức bình quân {basis[1]}**.")
        else:
            rules.append(first + ".")
        if rest:
            carry = "Trường hợp " + rest + "."
    floor = re.search(r"không thấp hơn (\d+) tháng mức bình quân (tiền lương|thu nhập)", row["content"])
    if floor:
        rules.append(f"Tổng trợ cấp tối thiểu bằng **{int(floor[1])} tháng mức bình quân {floor[2]}** làm căn cứ đóng BHXH.")
    if mixed_floor:
        rules.append(re.sub(r"^\d+\.\s*", "", " ".join(mixed_floor["content"].split())))
    guide = lead + "\n\n" + "\n\n".join(f"{i}. {rule}" for i, rule in enumerate(rules, 1))
    if carry:
        guide += "\n\n" + carry
    if "tính đến thời điểm dừng đóng" in row["content"]:
        guide += f" Mức bình quân {basis[1]} được xác định đến thời điểm dừng đóng BHXH."
    return replace(topic, guide=guide)


def _stated_months(query: str) -> int | None:
    # A duration must qualify contributions. The deceased's age, the age of a
    # dependant and a statutory threshold suggested by the question are not facts.
    q = query.lower()
    duration = r"(\d+)\s*(tháng|năm)(?:\s+(\d+)\s+tháng)?\b"
    matches = re.findall(r"\b(?:đóng|tham gia)(?: (?:bhxh|bảo hiểm xã hội)(?: bắt buộc| tự nguyện)?)?"
                         r"(?: (?:tổng cộng|được|mới|đã))?\s+" + duration, q)
    if len(matches) != 1:
        return None
    value, unit, extra = matches[0]
    if extra and (unit != "năm" or int(extra) >= 12):
        return None
    return int(value) * (12 if unit == "năm" else 1) + int(extra or 0)


def funeral_eligibility(query, builder, candidates, request) -> LookupTopic | None:
    """Read the selected insurance scheme's complete list before applying a threshold."""
    if not request.scheme or re.search(r"tuat|toa an|tuyen bo|boi thuong|ho so|thu tuc|muc tro cap|"
                                       r"bao nhieu tien|tu choi chi tra|cham (?:tra|giai quyet)", request.question):
        return None
    # Retrieval puts the ID outside metadata, while the corpus index stores flat rows.
    parents = {}
    for candidate in candidates:
        row = builder._get_chunk_by_id(candidate["chunk_id"])
        if (row and row.get("clause_number") and not row.get("point")
                and insurance_schemes(fold_vietnamese(row.get("chapter") or "")) == {request.scheme}):
            parents[row["chunk_id"]] = row
    if len(parents) != 1:
        return None
    parent = next(iter(parents.values()))
    lead = fold_vietnamese(parent["content"])
    if not re.search(r"sau day khi chet thi to chuc ca nhan lo mai tang duoc nhan mot lan tro cap mai tang", lead):
        return None
    key = (parent["doc_id"], str(parent["article_number"]), str(parent["clause_number"]))
    children = [r for r in builder._corpus_cache["by_clause"].get(key, ()) if r.get("point")]
    by_id = {r["chunk_id"]: fold_vietnamese(r["content"]) for r in children}
    threshold = next((m for text in by_id.values() if (m := re.search(
        r"thoi gian dong bao hiem xa hoi(?: bat buoc)? tu du (\d+) thang tro len$", text))), None)
    injury = [r for r in children if "chet do tai nan lao dong benh nghe nghiep" in by_id[r["chunk_id"]]]
    pension = [r for r in children if "huong luong huu" in by_id[r["chunk_id"]]]
    if not threshold or len(pension) != 1 or len(children) != 2 + len(injury):
        return None
    topic = LookupTopic("funeral_eligibility", "", (), "", applicability_query=query,
                        exact_chunk_ids=(parent["chunk_id"], *(r["chunk_id"] for r in children)),
                        required_clause_points=((parent["chunk_id"], "".join(r["point"] for r in children)),))
    if not complete_topic_context(builder, topic, query):
        return None
    scheme = "bắt buộc" if request.scheme == "bat buoc" else "tự nguyện"
    minimum = int(threshold[1])
    months = _stated_months(query)
    source = f"khoản {key[2]} Điều {key[1]} Luật Bảo hiểm xã hội"
    if months is not None and months < minimum:
        first = (f"Người đã đóng BHXH {scheme} **{months} tháng** chưa đủ **{minimum} tháng**. "
                 "Nếu chỉ xét thời gian đóng, tổ chức hoặc cá nhân lo mai táng chưa được nhận trợ cấp.")
    elif months is not None:
        first = (f"Người đã đóng BHXH {scheme} **{months} tháng** đáp ứng mốc **{minimum} tháng**. "
                 "Tổ chức hoặc cá nhân lo mai táng được nhận trợ cấp một lần khi người này mất.")
    else:
        first = (f"Khi người tham gia BHXH {scheme} đã đóng **từ đủ {minimum} tháng** và qua đời, "
                 "tổ chức hoặc cá nhân lo mai táng được nhận trợ cấp một lần.")
    answers = [first]
    if injury:
        answers.append("Nếu người lao động **chết do tai nạn lao động hoặc bệnh nghề nghiệp**, người lo mai táng "
                       f"được nhận trợ cấp ngay cả khi người lao động đóng chưa đủ {minimum} tháng. "
                       "Nguyên nhân tử vong là một căn cứ hưởng riêng.")
    pension_rule = re.sub(r"^[a-zđ]+\)\s*", "", " ".join(pension[0]["content"].split())).rstrip(".;")
    if not injury and re.search(r"tai nan lao dong|benh nghe nghiep", request.question):
        answers.append(f"Với người chỉ tham gia BHXH tự nguyện, tai nạn lao động không thay thế điều kiện "
                       f"{minimum} tháng. Người lo mai táng vẫn được nhận trợ cấp nếu người mất đang hưởng "
                       "hoặc đang tạm dừng hưởng lương hưu.")
    elif months is None or re.search(r"luong huu|dang huong|tam dung|truong hop nao", request.question):
        answers.append("Người lo mai táng cũng được nhận trợ cấp nếu người mất thuộc nhóm sau. " + pension_rule + ".")
    guide = "\n\n".join(f"{i}. {answer}" for i, answer in enumerate(answers, 1))
    return replace(topic, guide=guide + f"\n\nCăn cứ vào {source}.")


def survivor_grounds(query, builder, candidates, request) -> LookupTopic | None:
    """Read the deceased's alternative grounds and the distinct qualifying clause for relatives."""
    from rag.evidence_mapper import enumerated_clause_points
    q = request.question
    if (request.scheme == "tu nguyen" or not re.search(r"\b(?:than nhan|gia dinh)\b", q)
            or re.search(r"\b(?:cha|me|vo|chong|con|em) (?:ruot |de |toi |duoi |du )?\d+ tuoi|"
                         r"than nhan nao|nhung ai|muc huong|muc tro cap|bao nhieu tien|ho so|giam dinh|bao nhieu tuoi", q)):
        return None
    for candidate in candidates:
        cid = candidate["chunk_id"]
        parent = builder._get_chunk_by_id(cid)
        if not parent or parent.get("point") or not parent.get("clause_number"):
            continue
        lead = fold_vietnamese(parent["content"])
        match = re.search(r"thuoc mot trong cac truong hop sau day thi than nhan quy dinh tai khoan (\d+) dieu nay", lead)
        if not match or "khi chet" not in lead:
            continue
        article = parent["article_number"]
        relative = f"{parent['doc_id']}#d{article}-k{match[1]}"
        topic = LookupTopic("survivor_eligibility", "", (), "", applicability_query=query, exact_chunk_ids=(cid, relative))
        context = complete_topic_context(builder, topic, query)
        if not context:
            continue
        blocks = {b.chunk_id: b.content for b in context.evidence_blocks}
        grounds = enumerated_clause_points(blocks[cid])
        if not grounds or not enumerated_clause_points(blocks[relative]):
            continue
        threshold = re.search(r"thoi gian dong bao hiem xa hoi bat buoc tu du (\d+) nam tro len", fold_vietnamese(grounds[0]))
        if not threshold:
            continue
        years = contribution_years(query)
        minimum = int(threshold[1])
        if years is None:
            first = (f"Nếu người lao động thuộc khoản 1 Điều 2 Luật Bảo hiểm xã hội đã đóng BHXH bắt buộc "
                     f"từ đủ **{minimum} năm**, khi họ mất, thân nhân thuộc diện hưởng có thể nhận trợ cấp tuất hằng tháng.")
        elif years < minimum:
            first = (f"Với **{years:g} năm** đóng BHXH bắt buộc, người mất chưa đạt mốc **{minimum} năm**. "
                     "Thân nhân vẫn có thể được hưởng nếu người mất thuộc một trong các trường hợp còn lại.")
        else:
            first = (f"Có. **{years:g} năm đóng BHXH bắt buộc** đã đạt mốc **{minimum} năm**. Khi người lao động "
                     "thuộc khoản 1 Điều 2 qua đời, thân nhân thuộc diện hưởng có thể nhận trợ cấp tuất hằng tháng.")
        items = [g.replace("Chết do ", "Người lao động tử vong do ", 1) if g.startswith("Chết do ")
                 else "Khi qua đời, người lao động " + g[:1].lower() + g[1:] for g in grounds[1:]]
        rest = "\n".join(f"{i}. {item}." for i, item in enumerate(items, 1))
        guide = (first + f"\n\nNgoài thời gian đóng, khoản {parent['clause_number']} Điều {article} còn quy định các trường hợp sau.\n\n"
                 + rest + f"\n\nQuyền của từng thân nhân còn phụ thuộc vào điều kiện riêng tại khoản {match[1]} Điều {article}.")
        return replace(topic, guide=guide)
    return None
