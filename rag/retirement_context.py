"""Keep a negated pension status from becoming an elderly-worker fact."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from decimal import Decimal
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

from rag.conversational import fold_vietnamese

if TYPE_CHECKING:
    from rag.context_builder import ContextBuilder
    from rag.statutory_lookup import LookupTopic


def affirmative_retirement_text(query: str) -> str:
    text = unicodedata.normalize("NFC", query).lower()
    return re.sub(
        r"\b(?:chưa|không)(?:\s+(?:phải|là|đang|được|đã|từng|đủ|đến)){0,3}\s+"
        r"(?:người\s+)?(?:lao động cao tuổi|cao tuổi|(?:hưởng|nhận) lương hưu|nghỉ hưu|tuổi nghỉ hưu)\b",
        " ", text,
    )


def continued_work_retirement_question(query: str) -> bool:
    q = fold_vietnamese(query)
    return bool(re.search(r"\b(?:tiep tuc |van )(?:lam viec|di lam|lam)\b|\blam tiep\b", q)
                and re.search(r"(?:du|den|qua) tuoi (?:nghi )?huu", q)
                and re.search(r"thoi diem nghi huu|ngay nghi huu|nghi huu (?:tu|vao|khi|ngay) .{0,20}nao", q)
                and not re.search(r"khong (?:con |muon )?tiep tuc|chua (?:du|den) tuoi|"
                                  r"ky (?:may|bao nhieu|nhieu) lan|luong huu|ho so|thu tuc|nghi huu som", q))


def retirement_timing_topic(query: str, builder: ContextBuilder) -> LookupTopic | None:
    from rag.legal_time import query_event_time
    from rag.retirement_age import retirement_direction
    from rag.statutory_lookup import LookupTopic, _has_separate_requests, complete_topic_context
    q = fold_vietnamese(query)
    if (retirement_direction(query) == "late" and re.search(r"tiep tuc lam|lam tiep|lam viec tiep|thoa thuan|dong y", q)
            and not re.search(r"luong huu|bao nhieu|may nam|toi da|bao hiem|(?:cham dut|loai|thoi han) hop dong|"
                              r"nghi phep|thai san|thu tuc|suy giam|tien luong|cong chuc|vien chuc", q)):
        rule = builder._get_chunk_by_id("ND_135_2020#d6-k1") or {}
        if "khi thỏa thuận với người sử dụng lao động tiếp tục làm việc" in rule.get("content", ""):
            return LookupTopic("later_retirement_agreement", "", (),
                               "**Có, nếu hai bên cùng đồng ý.** Khi đã đủ tuổi nghỉ hưu thông thường, bạn có thể "
                               "thỏa thuận với doanh nghiệp để tiếp tục làm việc và nghỉ hưu ở tuổi cao hơn. "
                               "Khoản 1 Điều 6 Nghị định 135/2020/NĐ-CP quy định điều kiện này.",
                               applicability_query=query, exact_chunk_ids=(rule["chunk_id"],))
    if not re.search(r"nghi huu|che do huu tri|luong huu", q) or _has_separate_requests(query):
        return None
    continued = continued_work_retirement_question(query)
    if not continued and re.search(
        r"truy linh|dong bu|"
        r"muc huong|ty le|bao nhieu tien|suy giam|nghi (?:huu )?som|nuoc ngoai|luc luong vu trang|"
        r"dieu kien (?:de )?(?:duoc )?huong|tro cap|dieu chinh luong huu|dinh chinh|da mat",
        re.sub(r"\b(?:nghi dinh (?:so )?135 2020(?: nd cp)?|khoan [123] dieu 3|dieu 3)\b", "", q)
    ):
        return None
    record = ("ho so" in q and "nam sinh" in q and re.search(r"chi (?:co|ghi|xac dinh duoc|biet)", q)
              and re.search(r"(?:khong|thieu).{0,32}(?:ngay|thang) sinh|khong.{0,32}ngay (?:va )?thang sinh", q))
    benefit = re.search(r"(?:huong|nhan) (?:che do huu tri|luong huu)", q) and re.search(
        r"thoi diem|bat dau|ngay nao|khi nao|tu (?:ngay|thang)|thang (?:tiep theo|lien ke)", q)
    retire = (re.search(r"(?:thoi diem|ngay) nghi huu|nghi huu vao (?:ngay|luc|thoi diem)", q)
              and re.search(r"khi nao|ngay nao|thoi diem nao|duoc (?:xac dinh|tinh)|ngay cuoi|dau thang", q))
    if not (record or continued or benefit or retire):
        return None
    if not record and re.search(r"ho so|ngay sinh|thang sinh|thu tuc|tuoi nghi huu (?:la )?bao nhieu", q):
        return None
    numbers = re.sub(r"\b(?:nghi dinh (?:so )?135 2020(?: nd cp)?|khoan [123] dieu 3|dieu 3)\b", "", q)
    ongoing = bool(re.search(r"tiep tuc lam|van (?:di )?lam|lam tiep", q) and "hop dong" in q)
    if re.search(r"\d", numbers) and not (record or continued or benefit and ongoing or query_event_time(query).explicit):
        return None
    # Clause 1 defines the retirement date. Clause 2 uses that date to start the benefit.
    if record:
        clauses = (3,)
    elif benefit:
        clauses = (1, 2) if re.search(r"thang du tuoi|tiep tuc lam|van lam|ngay cuoi", q) else (2,)
    else:
        clauses = (1,)
    topic = LookupTopic("retirement_timing", "", (("ND_135_2020", 3, clauses),), "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        # Clause 2 of Article 3 ceased to apply on 1 July 2025. The operative
        # sources now distinguish the insurance scheme and whether work continued.
        pension = _pension_start_by_scheme(query, builder) if benefit else None
        if pension and retire and ongoing:
            timing = builder._get_chunk_by_id("ND_135_2020#d3-k1") or {}
            if "thời điểm chấm dứt hợp đồng lao động" not in timing.get("content", ""):
                return None
            return replace(pension, exact_chunk_ids=("ND_135_2020#d3-k1", *pension.exact_chunk_ids),
                           guide="1. **Thời điểm nghỉ hưu.** Vì bạn tiếp tục làm việc sau khi đủ tuổi, "
                           "bạn nghỉ hưu vào thời điểm chấm dứt hợp đồng lao động theo khoản 1 Điều 3 Nghị định 135/2020/NĐ-CP."
                           "\n\n2. **Thời điểm hưởng lương hưu.** " + pension.guide)
        return pension
    rules = {b.chunk_id: b.content for b in context.evidence_blocks}
    if record:
        date = re.search(r"thì lấy (ngày \d+ tháng \d+ của năm sinh)", rules.get("ND_135_2020#d3-k3", ""))
        if not date:
            return None
        return replace(topic, guide=f"Khi hồ sơ chỉ xác định được năm sinh, cơ quan có thẩm quyền lấy **{date[1]}** "
                       "làm căn cứ xác định thời điểm nghỉ hưu và thời điểm hưởng chế độ hưu trí "
                       "(khoản 3 Điều 3 Nghị định 135/2020/NĐ-CP).")
    parts = []
    if 2 in clauses:
        start = re.search(r"là bắt đầu ([^.]+)\.", rules.get("ND_135_2020#d3-k2", ""))
        if not start:
            return None
        parts.append(f"Người lao động bắt đầu hưởng chế độ hưu trí từ **{start[1]}** "
                     "(khoản 2 Điều 3 Nghị định 135/2020/NĐ-CP).")
    if 1 in clauses:
        rule = rules.get("ND_135_2020#d3-k1", "")
        ordinary = re.search(r"Thời điểm nghỉ hưu là ([^.]+)\.", rule)
        exception = re.search(r"tiếp tục làm việc sau khi đã đủ tuổi nghỉ hưu[^.]*? thì thời điểm nghỉ hưu là ([^.]+)\.", rule)
        if not ordinary or not exception:
            return None
        if continued and not benefit:
            parts.append(f"**Bạn nghỉ hưu vào {exception[1]}.** Khoản 1 Điều 3 Nghị định 135/2020/NĐ-CP "
                         "áp dụng mốc này khi bạn tiếp tục làm việc sau khi đã đủ tuổi nghỉ hưu.")
        else:
            parts.append(f"Theo khoản 1 Điều 3 Nghị định 135/2020/NĐ-CP, thời điểm nghỉ hưu thông thường là "
                         f"{ordinary[1]}. Nếu bạn tiếp tục làm việc sau khi đã đủ tuổi nghỉ hưu, "
                         f"thời điểm nghỉ hưu là {exception[1]}.")
    return replace(topic, guide="\n\n".join(parts))


def _pension_start_by_scheme(query: str, builder: ContextBuilder) -> LookupTopic | None:
    from rag.benefit_evidence import insurance_schemes
    from rag.statutory_lookup import INSURANCE, LookupTopic, complete_topic_context
    text = fold_vietnamese(query)
    schemes = insurance_schemes(text)
    preserved = "bao luu" in text and schemes != {"tu nguyen"}
    compulsory = schemes != {"tu nguyen"}
    contract = "hop dong" in text and re.search(r"tiep tuc lam|van (?:di )?lam|lam tiep", text)
    voluntary = schemes != {"bat buoc"} and not preserved and (not contract or "tu nguyen" in schemes)
    ids = []
    if compulsory:
        ids.extend((f"{INSURANCE}#d69-k2",) if preserved else (f"{INSURANCE}#d69-k1", "TT_12_2025#d15-k1"))
    if voluntary:
        ids.extend((f"{INSURANCE}#d101-k1", f"{INSURANCE}#d101-k2"))
    topic = LookupTopic("pension_start", "", (), "", exact_chunk_ids=tuple(ids), applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rules = {b.chunk_id: " ".join(b.content.split()) for b in context.evidence_blocks}
    parts = []
    if compulsory and preserved:
        rule = rules.get(f"{INSURANCE}#d69-k2", "")
        if "được ghi trong văn bản đề nghị của người lao động" not in rule:
            return None
        parts.append("Khi bạn đang bảo lưu thời gian đóng BHXH, thời điểm hưởng lương hưu là thời điểm bạn "
                     "đủ điều kiện hưởng theo quy định và được ghi trong văn bản đề nghị của bạn "
                     "(khoản 2 Điều 69 Luật BHXH).")
    elif compulsory:
        rule = rules.get("TT_12_2025#d15-k1", "")
        if ("tháng liền kề sau tháng đủ tuổi nghỉ hưu" not in rule
                or "tháng liền kề sau tháng chấm dứt hợp đồng lao động hoặc chấm dứt làm việc" not in rule):
            return None
        parts.append("**Nếu bạn đang đóng BHXH bắt buộc theo hợp đồng**, khi bạn nghỉ việc và đã đủ thời gian "
                     "đóng theo quy định, bạn bắt đầu hưởng lương hưu **từ tháng liền kề sau tháng đủ tuổi nghỉ hưu**. "
                     "Nếu bạn đã đủ cả tuổi lẫn thời gian đóng nhưng vẫn làm việc và tiếp tục đóng BHXH bắt buộc, "
                     "bạn hưởng từ tháng liền kề sau tháng chấm dứt hợp đồng hoặc chấm dứt làm việc "
                     "(khoản 1 Điều 69 Luật BHXH và khoản 1 Điều 15 Thông tư 12/2025/TT-BNV).")
    if voluntary:
        if ("ngày đầu tiên của tháng liền kề sau tháng đủ điều kiện" not in rules.get(f"{INSURANCE}#d101-k1", "")
                or "sau tháng dừng đóng và có yêu cầu hưởng" not in rules.get(f"{INSURANCE}#d101-k2", "")):
            return None
        parts.append("**Nếu bạn tham gia BHXH tự nguyện**, bạn bắt đầu hưởng từ ngày đầu tiên của tháng liền kề "
                     "sau tháng đủ điều kiện hưởng lương hưu. Nếu bạn vẫn đóng tiếp sau khi đã đủ điều kiện, "
                     "bạn hưởng từ ngày đầu tiên của tháng liền kề sau tháng dừng đóng và có yêu cầu hưởng "
                     "(khoản 1 và khoản 2 Điều 101 Luật BHXH).")
    guide = "\n\n".join(f"{i}. {part}" for i, part in enumerate(parts, 1)) if len(parts) > 1 else parts[0]
    return replace(topic, guide=guide)


def pensioner_contribution_question(query: str) -> bool:
    """Keep an existing pension as a coverage fact when the requested right is social insurance."""
    text = fold_vietnamese(affirmative_retirement_text(query))
    return bool(
        re.search(r"\b(?:dang (?:duoc )?(?:huong|nhan)|nguoi huong) luong huu\b", text)
        and re.search(r"\b(?:(?:dong|tham gia) (?:lai |tiep |them )?|(?:khoan tien |so tien |tien )?tuong duong "
                      r"(?:voi )?(?:phan |muc )?(?:dong )?)(?:bhxh|bao hiem xa hoi)\b", text)
        and not re.search(r"\b(?:bao nhieu lan|may lan|nhieu lan|tu nguyen|dieu kien huong|muc luong huu|"
                          r"ty le huong|bhxh mot lan|ngung huong|tam dung|moi du dinh|"
                          r"truoc (?:day|kia)|tuong lai|(?:con trai|con gai|bo|me) toi)\b", text))


def _early_schedule(query: str, builder: ContextBuilder, year: int) -> LookupTopic | None:
    """Read the age for the requested year and attribute distinct statutory exceptions."""
    from rag.retirement_age import schedule_ages
    from rag.statutory_lookup import INSURANCE, LookupTopic, complete_topic_context
    q = fold_vietnamese(query)
    if re.search(r"sinh|giam kha nang|ham lo|nang nhoc|kho khan|ty le|duoc huong|ho so|luong huu", q):
        return None
    ids = ("ND_135_2020#d5-k2", "ND_135_2020#d5-k1", "ND_135_2020#d4-k2")
    topic = LookupTopic("early_retirement_schedule", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rules = {b.chunk_id: b.content for b in context.evidence_blocks}
    minimum, ordinary = (schedule_ages(rules[k], year) for k in (ids[0], ids[2]))
    if set(minimum) != {"nam", "nữ"} or set(ordinary) != set(minimum):
        return None
    sexes = set(re.findall(r"\b(?:lao dong|nguoi|gioi tinh) (nam|nu)\b", q))
    if re.search(r"\b(?:nam va nu|nam nu|nu va nam)\b", q):
        sexes = {"nam", "nu"}
    selected = [sex for sex in ordinary if not sexes or fold_vietnamese(sex) in sexes]
    lines = [f"Năm {year}, lao động {sex} thuộc khoản 1 Điều 5 Nghị định 135/2020/NĐ-CP có thể nghỉ hưu "
             f"sớm nhất ở **{minimum[sex]}**. Tuổi nghỉ hưu thông thường cùng năm là {ordinary[sex]}."
             for sex in selected]
    lines.append("Mốc nghỉ sớm này nằm trong bảng tại khoản 2 Điều 5 và chỉ áp dụng cho các trường hợp thuộc khoản 1.")
    # Read the operative insurance provisions before describing any further reduction.
    additional = (f"{INSURANCE}#d64-k1-c", f"{INSURANCE}#d65-k1-b")
    extended = replace(topic, exact_chunk_ids=ids + additional)
    extra = complete_topic_context(builder, extended, query)
    if extra:
        content = {b.chunk_id: " ".join(b.content.split()) for b in extra.evidence_blocks}
        mining, impairment = (content[k] for k in additional)
        offset = re.search(r"thấp hơn tối đa (\d+) tuổi", mining)
        if (offset and offset[0] in impairment and "từ đủ 15 năm" in mining and "khai thác than trong hầm lò" in mining
                and "từ đủ 20 năm" in impairment and "từ 81% trở lên" in impairment):
            ages = []
            for sex in selected:
                age = re.fullmatch(r"(\d+) tuổi( \d+ tháng)?", ordinary[sex])
                if not age:
                    return None
                ages.append(f"**{int(age[1]) - int(offset[1])} tuổi{age[2] or ''}** đối với {sex}")
            lines.append(f"Luật BHXH còn cho phép một số người nghỉ sớm tối đa {offset[1]} tuổi "
                         f"({', '.join(ages)} năm {year}). Khi nghỉ việc, người thuộc điểm c khoản 1 Điều 64 "
                         "cần đủ 15 năm đóng BHXH bắt buộc và đủ 15 năm khai thác than trong hầm lò theo quy định. "
                         "Người thuộc điểm b khoản 1 Điều 65 cần đủ 20 năm đóng BHXH bắt buộc và suy giảm khả năng "
                         "lao động từ 81% trở lên, khi đó mức lương hưu được tính theo diện suy giảm.")
            topic = extended
    return replace(topic, guide="\n\n".join(lines))


def earlier_retirement_topic(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Choose the governing age-offset provision by occupation or impairment, retaining its prerequisites."""
    from rag.retirement_age import retirement_direction
    from rag.statutory_lookup import INSURANCE, LABOR, LookupTopic, _has_separate_requests, complete_topic_context
    q = fold_vietnamese(query)
    if ("huu" not in q or retirement_direction(query) != "early"
            or re.search(r"ty le huong|bi tru|giam tru|muc luong huu|bao nhieu tien|thu tuc|ho so|"
                         r"cong an|quan (?:doi|nhan)|vu trang|co yeu|tu nguyen|nam sinh|sinh nam|hiv|"
                         r"\b(?:khong|chua) (?:du|bi suy giam|thuoc danh muc)", q)
            or _has_separate_requests(query)):
        return None
    years = set(re.findall(r"\b(?:nam|thang) (20\d\d)\b", q))
    if years:
        return _early_schedule(query, builder, int(next(iter(years)))) if len(years) == 1 else None
    heavy = bool(re.search(r"nang nhoc|doc hai|nguy hiem", q))
    region = bool(re.search(r"vung.{0,55}dac biet kho khan", q))
    mining = "than" in q and "ham lo" in q
    impairment = "suy giam kha nang lao dong" in q
    if mining and (impairment or heavy or region):
        return None
    point = None
    if impairment:
        # Preserve decimal assessments at statutory thresholds (e.g. 80,81% < 81%).
        percentages = [Decimal(number.replace(",", ".")) for number in
                       re.findall(r"(?<![\d.,-])(\d+(?:[.,]\d+)?)\s*%", query)]
        if percentages != [61, 81] and (len(percentages) != 1 or not 61 <= percentages[0] <= 100):
            return None
        if percentages == [61, 81] and "den duoi 81" not in q:
            return None
        if re.search(r"(?:khong qua|toi da|duoi|it hon|chua toi|gan) \d+\b", q) and percentages != [61, 81]:
            return None
        if re.search(r"\d+(?:[,.]\d+)?\s*%?\s*[-–—]\s*\d+", query):
            return None
        if heavy or region:
            if not ("dac biet nang nhoc" in q and "15 nam" in q and not region):
                return None
            point = "c"
        else:
            point = "b" if percentages[0] >= 81 else "a"
        cid = f"{INSURANCE}#d65-k1-{point}"
    elif mining:
        cid = f"{INSURANCE}#d64-k1-c"
    elif heavy or region:
        cid = "ND_135_2020#d5-k1-" + ("a" if heavy else "b")
    else:
        return None
    ids = [cid]
    if cid.startswith("ND_135_2020"):
        if heavy and region:
            ids.extend(["ND_135_2020#d5-k1-b", "ND_135_2020#d5-k1-d"])
        ids.append(f"{LABOR}#d169-k3")
    topic = LookupTopic("early_retirement_ground", "", (), "", applicability_query=query, exact_chunk_ids=tuple(ids))
    context = complete_topic_context(builder, topic, query)
    if not context or context.evidence_blocks[0].chunk_id != cid:
        return None
    rule = " ".join(context.evidence_blocks[0].content.split())
    limit = re.search(r"(?:thấp hơn tối đa|không quá) (\d+) tuổi", rule, re.I)
    if point is not None:
        contribution = re.search(r"đóng bảo hiểm xã hội bắt buộc từ đủ (\d+) năm", rule)
        if not contribution:
            return None
        conditions = (f"Người lao động thuộc khoản 1 Điều 65 Luật Bảo hiểm xã hội phải nghỉ việc, có từ đủ "
                      f"**{int(contribution[1])} năm đóng BHXH bắt buộc** và đáp ứng điều kiện về mức suy giảm khả năng lao động.")
        if point == "c":
            if "từ đủ 15 năm trở lên" not in rule or "từ 61%" not in rule:
                return None
            opening = ("**Có, nếu đáp ứng đủ các điều kiện.** Điểm c không ấn định tuổi tối thiểu cho người có "
                       "từ đủ 15 năm làm nghề, công việc đặc biệt nặng nhọc, độc hại, nguy hiểm thuộc danh mục "
                       "và suy giảm khả năng lao động từ 61% trở lên.")
        elif limit:
            band = re.search(r"suy giảm khả năng lao động (từ \d+% (?:đến dưới \d+%|trở lên))", rule)
            if not band:
                return None
            opening = (f"Nếu mức suy giảm khả năng lao động {band[1]}, người lao động có thể nghỉ hưu "
                       f"**sớm hơn tối đa {int(limit[1])} tuổi** so với tuổi nghỉ hưu thông thường tại thời điểm nghỉ.")
        else:
            return None
        guide = f"{opening}\n\n{conditions} Khi nghỉ theo điểm {point} khoản này, người lao động hưởng lương hưu với mức thấp hơn theo luật."
    elif limit:
        opening = (f"Người lao động có thể nghỉ hưu **sớm hơn tối đa {int(limit[1])} tuổi** so với tuổi nghỉ hưu "
                   "thông thường tại thời điểm nghỉ.")
        if mining:
            guide = (opening + " Theo điểm c khoản 1 Điều 64 Luật Bảo hiểm xã hội, khi nghỉ việc, người lao động "
                     "thuộc nhóm này phải có từ đủ 15 năm đóng BHXH bắt buộc và từ đủ 15 năm làm công việc khai thác than trong hầm lò theo quy định.")
        else:
            groups = [name for applies, name in ((heavy, "nghề, công việc nặng nhọc, độc hại, nguy hiểm thuộc danh mục"),
                                                 (region, "vùng có điều kiện kinh tế - xã hội đặc biệt khó khăn")) if applies]
            guide = (opening + " Theo khoản 1 Điều 5 Nghị định 135/2020/NĐ-CP, người lao động phải có từ đủ "
                     "15 năm làm việc trong " + " hoặc ".join(groups) + ".")
            if heavy and region:
                guide += " Nếu có thời gian thuộc cả hai nhóm, người lao động có thể cộng các thời gian làm việc đủ điều kiện để xét mốc 15 năm."
    else:
        return None
    return replace(topic, guide=guide)


def pension_deduction_rule(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """A question about a statutory reduction needs no salary. Read the rate and exception for the event date."""
    from rag.legal_time import assess_source, query_event_time
    from rag.statutory_lookup import INSURANCE, LookupTopic, _has_separate_requests, complete_topic_context
    q = fold_vietnamese(query)
    if (not re.search(r"luong huu|ty le huong huu", q) or not re.search(r"truoc tuoi|nghi huu som|tuoi thap hon", q)
            or not re.search(r"(?:bi |co |muc |cach )?giam|bi tru|khau tru", q)
            or re.search(r"bao nhieu tien|bao nhieu dong|\d+ trieu|so tien cu the|con (?:lai )?bao nhieu|"
                         r"dong them|ho so|thu tuc|tu nguyen|cong an|quan doi|tro cap mot lan|"
                         r"som (?:hon )?\d+|truoc tuoi \d+", q) or _has_separate_requests(query)):
        return None
    event = query_event_time(query)
    main, exception = f"{INSURANCE}#d66-k3", f"{INSURANCE}#d66-k3a"
    # The amended exception did not exist before its provision's commencement date.
    extra = builder._get_chunk_by_id(exception)
    if not extra or event.error or (event.start.year < 2026 <= event.end.year):
        return None
    ids = (main, exception) if assess_source(extra, event)[0] else (main,)
    topic = LookupTopic("early_pension_rate_reduction", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rule = next((b.content for b in context.evidence_blocks if b.chunk_id == main), "")
    yearly = re.search(r"mỗi năm nghỉ hưu trước tuổi quy định thì giảm (\d+)%", rule)
    fraction = re.search(r"dưới (\d+) tháng thì không giảm.+?từ đủ (\d+) tháng đến dưới (\d+) tháng thì giảm (\d+)%", rule, re.S)
    if not yearly or not fraction or int(fraction[1]) != int(fraction[2]):
        return None
    guide = (f"Nếu người lao động nghỉ hưu trước tuổi **theo Điều 65**, mỗi năm nghỉ sớm làm giảm "
             f"**{int(yearly[1])} điểm phần trăm** của tỷ lệ hưởng lương hưu đã tính theo số năm đóng BHXH. "
             f"Nếu còn tháng lẻ, dưới {int(fraction[1])} tháng thì giữ nguyên tỷ lệ, còn từ đủ {int(fraction[2])} "
             f"đến dưới {int(fraction[3])} tháng thì giảm thêm **{int(fraction[4])} điểm phần trăm** "
             "(khoản 3 Điều 66 Luật Bảo hiểm xã hội).")
    if exception in ids:
        wording = next((b.content for b in context.evidence_blocks if b.chunk_id == exception), "")
        if "không giảm tỷ lệ" not in wording or "khoản 2 Điều 26 của Luật Nhà giáo" not in wording:
            return None
        guide += ("\n\nNhà giáo thuộc khoản 2 Điều 26 Luật Nhà giáo được áp dụng quy định riêng. Việc nghỉ ở tuổi thấp hơn "
                  "không làm giảm tỷ lệ hưởng của họ theo khoản 3a Điều 66 Luật Bảo hiểm xã hội.")
    return replace(topic, guide=guide)


def retirement_lump_sum(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Apply the contribution threshold, retaining both periods if the query does not allocate the years."""
    from rag.benefit_evidence import insurance_schemes, worker_sexes
    from rag.calculation_inputs import contribution_years
    from rag.statutory_lookup import INSURANCE, LookupTopic, _has_separate_requests, complete_topic_context
    q = fold_vietnamese(query)
    if (not re.search(r"tro cap (?:mot|1) lan", q) or not re.search(r"luong huu|nghi huu", q)
            or not re.search(r"(?:nam|dong|thoi gian).{0,18}(?:vuot|cao hon)|ngoai luong huu|khi nghi huu", q)
            or re.search(r"tai nan|tu tuat|sinh con|mat viec|thoi viec|ho so|thu tuc|bao hiem xa hoi mot lan|"
                         r"bhxh mot lan|tong cong bao nhieu tien|trieu dong", q) or _has_separate_requests(query)):
        return None
    schemes = insurance_schemes(q)
    articles = [n for name, n in (("bat buoc", 68), ("tu nguyen", 100)) if not schemes or name in schemes]
    topic = LookupTopic("retirement_lump_sum", "", tuple((INSURANCE, n, (1, 2)) for n in articles), "")
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    cutoffs, rates, bases = {}, set(), []
    for article in articles:
        blocks = {b.chunk_id: " ".join(b.content.split()) for b in context.evidence_blocks}
        first = blocks.get(f"{INSURANCE}#d{article}-k1", "")
        second = blocks.get(f"{INSURANCE}#d{article}-k2", "")
        thresholds = dict(re.findall(r"lao động (nam|nữ)[^,]*?cao hơn (\d+) năm", first.lower()))
        multipliers = re.findall(r"bằng ([\d,]+) lần của mức bình quân", second)
        basis = re.search(r"mức bình quân (tiền lương|thu nhập) làm căn cứ đóng", second)
        if len(thresholds) != 2 or len(multipliers) != 2 or not basis or (cutoffs and thresholds != cutoffs):
            return None
        cutoffs = thresholds
        rates.add(tuple(n.lstrip("0") if "," not in n else n for n in multipliers))
        bases.append(f"Điều {article} áp dụng mức bình quân {basis[1]} làm căn cứ đóng BHXH "
                     f"{'bắt buộc' if article == 68 else 'tự nguyện'}.")
    if len(rates) != 1:
        return None
    before, after = rates.pop()
    sexes = worker_sexes(query)
    years = contribution_years(query)
    lead = (f"Khi nghỉ hưu, lao động nam có trên **{cutoffs['nam']} năm** đóng BHXH hoặc lao động nữ có trên "
            f"**{cutoffs['nữ']} năm** đóng BHXH được nhận trợ cấp một lần ngoài lương hưu.")
    if len(sexes) == 1 and years is not None and years.is_integer():
        sex = next(iter(sexes))
        threshold = int(cutoffs[sex])
        if years > threshold:
            lead = (f"**Có.** Với {years:g} năm đóng BHXH, lao động {sex} vượt mốc {threshold} năm "
                    f"**{years - threshold:g} năm**. Khi nghỉ hưu, người này được nhận trợ cấp một lần ngoài lương hưu.")
        else:
            lead = (f"Với {years:g} năm đóng BHXH, lao động {sex} chưa vượt mốc {threshold} năm. "
                    "Người này chưa có năm đóng vượt để nhận khoản trợ cấp một lần khi nghỉ hưu.")
    guide = (lead + "\n\n1. Mỗi năm đóng vượt tính đến tuổi nghỉ hưu theo luật được hưởng **" + before
             + " lần** mức bình quân làm căn cứ đóng BHXH.\n2. Nếu đã đủ điều kiện hưởng lương hưu mà tiếp tục đóng, "
             f"mỗi năm đóng vượt trong khoảng từ sau thời điểm đủ tuổi nghỉ hưu đến khi thực tế nghỉ được hưởng **{after} lần** mức bình quân."
             + "\n\n" + " ".join(bases))
    return replace(topic, guide=guide, applicability_query=query)


def pension_earnings_period(query: str, builder: ContextBuilder, article: str) -> LookupTopic | None:
    """Read the employer/state/mixed salary rule and select the actual statutory date band."""
    from rag.statutory_lookup import INSURANCE, LookupTopic, complete_topic_context
    q = fold_vietnamese(query)
    public = bool(re.search(r"nha nuoc (?:quy dinh|quyet dinh)|luong nha nuoc", q))
    private = bool(re.search(r"(?:nguoi su dung lao dong|doanh nghiep|cong ty) (?:tu )?(?:quyet dinh|quy dinh)", q))
    if article == "104":
        if public or private:
            return None
        clauses = (1, 2)
        ids = tuple(f"{INSURANCE}#d104-k{n}" for n in clauses)
    elif article == "72" and (public or private):
        if public and private and not re.search(r"vua|ket hop|ca hai", q):
            return None
        clause = 3 if public and private else 2 if private else 1
        cid = f"{INSURANCE}#d72-k{clause}"
        ids = (cid,)
        if clause == 2:
            ids += (f"{INSURANCE}#d73-k2",)
        if clause == 1:
            start = re.search(r"bat dau (?:tham gia|dong) (?:bhxh|bao hiem xa hoi)"
                              r"(?: (?:bat buoc|tu|vao|nam|ngay|\d{1,2}))* ((?:19|20)\d{2})\b", q)
            if not start:
                return None
            year = int(start[1])
            end_year = 9999 if re.match(r" tro di", q[start.end():]) else year
            rows = (builder._corpus_cache or {}).get("by_clause", {}).get((INSURANCE, article, str(clause)), ())
            match = []
            for row in rows:
                if not row.get("point"):
                    continue
                content = row.get("content") or ""
                dates = [int(n) for n in re.findall(r"năm ((?:19|20)\d{2})", content)]
                if len(dates) == 2:
                    lower, upper = dates
                elif len(dates) == 1 and "trước ngày" in content:
                    lower, upper = 0, dates[0] - 1
                elif len(dates) == 1 and "trở đi" in content:
                    lower, upper = dates[0], 9999
                else:
                    continue
                if lower <= year <= end_year <= upper:
                    match.append(row["chunk_id"])
            if len(match) != 1:
                return None
            ids = tuple(match)
    else:
        return None
    topic = LookupTopic("pension_earnings_period", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    texts = [re.sub(r"^\s*\d+\.\s*", "", " ".join(b.content.split())) for b in context.evidence_blocks]
    if article == "72" and public and not private:
        point = re.search(r"[a-zđ]\) Bắt đầu tham gia (.+?) thì tính bình quân (.+)", texts[0], flags=re.I)
        if not point:
            return None
        texts = [f"Nếu toàn bộ thời gian đóng theo chế độ tiền lương do Nhà nước quy định và người lao động "
                 f"bắt đầu tham gia {point[1]}, mức bình quân được tính trên "
                 + point[2].split("của ", 1)[-1].rstrip("; .") + "."]
    return replace(topic, guide=" ".join(texts))


def _cashout_transition(query: str, builder: ContextBuilder, points: dict[str, tuple[int, int, bool]]) -> LookupTopic | None:
    from rag.statutory_lookup import LookupTopic, complete_topic_context
    # Read the amounts from the matched operative points, and the cutoff
    # from the statute's effective-date clause. All three conditions apply.
    limits = {(months, years) for months, years, _ in points.values()}
    if len(limits) != 1:
        return None
    months, years = limits.pop()
    effective_id = "VBHN_58_2025#d140-k1"
    topic = LookupTopic("cashout_transition_conditions", "", (), "", applicability_query=query,
                        exact_chunk_ids=(*points, effective_id))
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    law = next((block.content for block in context.evidence_blocks if block.chunk_id == effective_id), "")
    date = re.search(r"có hiệu lực thi hành từ ngày (\d+) tháng (\d+) năm (\d{4})", law)
    if not date:
        return None
    since = f"{int(date[1]):02d}/{int(date[2]):02d}/{date[3]}"
    guide = (f"Bạn có thể đề nghị hưởng BHXH một lần theo quy định chuyển tiếp khi đáp ứng đồng thời các điều kiện sau.\n\n"
             f"1. Bạn đã có thời gian đóng BHXH **trước ngày {since}**.\n\n")
    mandatory = any(both for _, _, both in points.values())
    if mandatory:
        guide += (f"2. Sau khi dừng tham gia, bạn đã có **{months} tháng** không thuộc đối tượng tham gia BHXH "
                  "bắt buộc và cũng không đóng BHXH tự nguyện.\n\n")
    else:
        guide += f"2. Bạn đã có **{months} tháng** không tiếp tục đóng BHXH.\n\n"
    guide += (f"3. Tổng thời gian bạn đã đóng BHXH phải **chưa đủ {years} năm**. Bạn cần có đề nghị hưởng BHXH một lần.")
    return replace(topic, guide=guide)


def _foreign_cashout_ground(query: str, builder: ContextBuilder, grounds: list[tuple[int, dict]]) -> LookupTopic | None:
    from rag.statutory_lookup import LookupTopic, complete_topic_context
    grounds.sort(key=lambda pair: pair[0], reverse=True)
    length, child = grounds[0]
    if any(n == length and row["chunk_id"] != child["chunk_id"] for n, row in grounds[1:]):
        return None
    topic = LookupTopic("cashout_qualifying_condition", "", (), "", applicability_query=query,
                        exact_chunk_ids=(child["chunk_id"],))
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    evidence = context.evidence_blocks[0].content
    prefix = evidence.partition(":")[0]
    if "đã chấm dứt tham gia bảo hiểm xã hội mà có đề nghị" not in prefix:
        return None
    condition = re.sub(r"^[a-zđ]\)\s*", "", child["content"]).strip().rstrip(".;")
    guide = ("Đối với người lao động nước ngoài thuộc khoản 2 Điều 2 Luật Bảo hiểm xã hội, "
             "bạn chỉ có thể đề nghị hưởng BHXH một lần sau khi đã chấm dứt tham gia BHXH. "
             "Nếu bạn vẫn đang tham gia, bạn chưa đủ điều kiện nhận khoản này.\n\n"
             f"Trường hợp áp dụng theo điểm {child['point']} khoản {child['clause_number']} Điều {child['article_number']} là "
             + condition[:1].lower() + condition[1:] + ".")
    return replace(topic, guide=guide)


def cashout_eligibility_point(query: str, builder: ContextBuilder, candidates: list[dict]) -> LookupTopic | None:
    """Match a concrete condition within the eligible parent clauses returned by retrieval."""
    from rag.benefit_evidence import insurance_schemes
    from rag.calculation_inputs import contribution_years
    from rag.statutory_lookup import LookupTopic, complete_topic_context
    q = fold_vietnamese(query)
    # Completing immigration formalities states a qualifying fact. A request
    # for the insurance application procedure is a different legal question.
    intent = re.sub(r"\b(?:lam|hoan tat|hoan thanh) thu tuc (?=(?:ra nuoc ngoai|dinh cu))", "", q)
    if re.search(r"so sanh|bao lau|ho so|thu tuc|bao nhieu tien|thoi diem|khong muon|"
                 r"(?:khong|chua) (?:ra nuoc ngoai|mac|bi suy giam|dinh cu)|nuoc ngoai den viet nam|"
                 r"than nhan|vo toi|chong toi|tam soat|nghi ngo|kham sang loc", intent):
        return None
    years = contribution_years(query)
    full_age = bool(re.search(r"(?:da )?du tuoi (?:nghi huu|huong luong huu)", q)
                    and not re.search(r"(?:khong|chua) du tuoi", q))
    foreign = bool(re.search(r"(?:cong dan|nguoi lao dong|nguoi) nuoc ngoai|quoc tich nuoc ngoai", q))
    transitional = bool(re.search(r"chuyen tiep|(?:dong|tham gia) (?:bhxh|bao hiem xa hoi)"
                                  r"(?: bat buoc| tu nguyen)? truoc (?:ngay|thang|nam|\d)", q))
    hits = []
    transition_points = {}
    literal_grounds = []
    question_tokens = q.split()
    for hit in candidates:
        meta = hit.get("metadata") or hit
        parent = builder._get_chunk_by_id(hit["chunk_id"]) or {}
        is_foreign_group = bool(re.search(r"^2\. Đối tượng quy định tại khoản 2 Điều 2", parent.get("content", "")))
        if is_foreign_group != foreign or not parent.get("clause_number") or parent.get("point"):
            continue
        children = (builder._corpus_cache or {}).get("by_clause", {}).get(
            (meta["doc_id"], str(meta["article_number"]), str(meta["clause_number"])), ())
        for child in children:
            if not child.get("point"):
                continue
            rule = fold_vietnamese(child["content"])
            if foreign and not any(ch.isdigit() for ch in rule):
                # Match a distinctive expression from the actual point. Drop
                # boilerplate shared by pension and cash-out provisions before
                # scoring. Report the whole ground conditionally even when a
                # user mentions just one prerequisite or denies another.
                terms = re.sub(r"nguoi lao dong|theo quy dinh|du dieu kien huong luong huu|"
                               r"bao hiem xa hoi|(?:^| )mot trong nhung benh", " ", rule).split()
                longest = SequenceMatcher(None, question_tokens, terms[1:], autojunk=False).find_longest_match()
                if longest.size >= 5:
                    literal_grounds.append((longest.size, child))
            subject, _, _ = rule.partition(" truong hop ")
            if ("phuc vien xuat ngu thoi viec" in rule and re.search(r"\b(?:phuc vien|xuat ngu|thoi viec)\b", q)
                    and re.search(r"\b(?:si quan|quan nhan|binh si|dan quan|luc luong vu trang|chien si)\b", q)):
                wording = re.sub(r"^[a-zđ]\)\s*Trường hợp quy định tại ", "", child["content"]).strip().rstrip(".")
                scope, sep, requirements = wording.partition(" khi phục viên, xuất ngũ, thôi việc ")
                if not sep or "không đủ điều kiện" not in requirements:
                    continue
                topic = LookupTopic("cashout_service_discharge", "", (), "", applicability_query=query,
                                    exact_chunk_ids=(child["chunk_id"],))
                if complete_topic_context(builder, topic, query):
                    guide = (f"Có. Người thuộc {scope.replace('của Luật này', 'Luật Bảo hiểm xã hội')} khi phục viên, xuất ngũ hoặc thôi việc "
                             "có thể đề nghị hưởng BHXH một lần khi đáp ứng đủ các điều kiện sau.\n\n"
                             + "\n".join(f"{i}. Người lao động {part}." for i, part in enumerate(
                                 re.split(r" mà cũng | và (?=không đủ điều kiện)", requirements), 1)))
                    return replace(topic, guide=guide)
            if transitional and "truoc ngay luat nay co hieu luc" in rule:
                waiting = re.search(r"\bsau (\d+) thang\b", rule)
                ceiling = re.search(r"\bchua du (\d+) nam\b", rule)
                stops_both = "bat buoc" in rule and "tu nguyen" in rule
                if waiting and ceiling and (stops_both or "khong tiep tuc dong" in rule):
                    transition_points[child["chunk_id"]] = (int(waiting[1]), int(ceiling[1]), stops_both)
                continue
            threshold = re.search(r"chua du (\d+) nam", subject)
            if full_age and years is not None and threshold and "tuoi" in subject:
                if years < int(threshold[1]):
                    lead = (f"Nếu đã đủ tuổi nghỉ hưu, {years:g} năm đóng BHXH vẫn thấp hơn mốc {int(threshold[1])} năm. "
                            "Bạn có thể đề nghị hưởng BHXH một lần")
                else:
                    lead = (f"Với {years:g} năm đóng BHXH, bạn không thuộc trường hợp đủ tuổi nghỉ hưu nhưng chưa đủ "
                            f"{int(threshold[1])} năm đóng. Các căn cứ khác để hưởng BHXH một lần phải được xét riêng.")
            elif "ra nuoc ngoai de dinh cu" in subject and re.search(r"ra nuoc ngoai (?:de )?dinh cu", q):
                lead = "Người ra nước ngoài để định cư có thể đề nghị hưởng BHXH một lần"
            elif "mot trong nhung benh" in subject and re.search(r"\b(?:mac|bi|chan doan)\b", q):
                diseases = re.split(r"một trong (?:những|các) bệnh ", child["content"], maxsplit=1, flags=re.I)[-1].strip("; .")
                names = [name for name in re.split(r",\s*|\s+hoặc\s+", diseases) if fold_vietnamese(name) in q]
                if not names:
                    continue
                lead = "Người đang mắc " + " hoặc ".join(names) + " có thể đề nghị hưởng BHXH một lần"
            elif "suy giam kha nang lao dong" in subject and "suy giam kha nang lao dong" in q:
                bound = re.search(r"từ (\d+)\s*% trở lên", child["content"], re.I)
                amount = re.search(r"suy giảm khả năng lao động (?:từ |là )?(\d+)\s*%", query, re.I)
                if (not bound or not amount or re.search(r"duoi|it hon|toi da|khong qua", q)
                        or int(amount[1]) < int(bound[1]) or int(amount[1]) > 100):
                    continue
                lead = f"Người bị suy giảm khả năng lao động từ {int(bound[1])}% trở lên có thể đề nghị hưởng BHXH một lần"
            else:
                continue
            hits.append((child, lead))
    if transition_points and not hits:
        return _cashout_transition(query, builder, transition_points)
    if not hits and literal_grounds:
        return _foreign_cashout_ground(query, builder, literal_grounds)
    if not hits:
        return None
    main, lead = hits[0]
    # Never apply a lone scheme when the question leaves it open. Both statutes may confirm the same ground.
    ids = tuple(dict.fromkeys(child["chunk_id"] for child, reading in hits if reading == lead))
    if len({reading for _, reading in hits}) != 1:
        return None
    mandatory = any("#d70-" in cid for cid in ids)
    voluntary = any("#d102-" in cid for cid in ids)
    if not insurance_schemes(q) and not foreign and mandatory != voluntary:
        return None
    topic = LookupTopic("cashout_eligibility_ground", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    if lead.endswith("."):
        return replace(topic, guide=lead)
    guide = lead + " nếu đáp ứng điều kiện của chế độ đang tham gia."
    if mandatory:
        guide += " Với BHXH bắt buộc, người lao động phải đã chấm dứt tham gia và có đề nghị hưởng."
    if voluntary:
        guide += " Với BHXH tự nguyện, người tham gia phải có yêu cầu hưởng."
        if full_age:
            guide += " Khi xét theo căn cứ đủ tuổi nhưng thiếu năm đóng, người tham gia BHXH tự nguyện phải không tiếp tục tham gia."
    if full_age and "tro cap hang thang" in fold_vietnamese(main["content"]):
        guide += " Nếu không nhận BHXH một lần, bạn có thể xem xét phương án trợ cấp hằng tháng khi đủ điều kiện tại Điều 23."
    return replace(topic, guide=guide)
