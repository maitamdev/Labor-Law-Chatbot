"""Resolve maternity benefits from the provisions for the claimant and event date."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from rag.birth_leave_intent import (
    FAMILY_BENEFIT_ARTICLES,
    birth_leave_subject,
    family_benefit_role,
    is_birth_leave_question,
)
from rag.calculation_inputs import asks_formula_only, parse_salary, reference_salary_rule
from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.evidence_mapper import enumerated_clause_points
from rag.legal_time import query_event_time
from rag.statutory_lookup import INSURANCE, LookupTopic, complete_topic_context


@dataclass(frozen=True)
class BirthLeaveAssessment:
    topic: LookupTopic | None = None
    clarification: str = ""


def family_benefit_period(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    mother_died = re.search(r"\b(?:me|vo)\b.{0,80}\b(?:qua doi|tu vong|chet|mat sau khi sinh|mat sau sinh)\b", q)
    if (mother_died and re.search(r"sau (?:khi )?sinh|sinh con", q) and "thai san" in q
            and re.search(r"\b(?:cha|bo|chong)\b|truc tiep nuoi duong", q)
            and not re.search(r"truoc (?:khi )?sinh|(?:con|em be|thai nhi) (?:da )?(?:mat|chet|tu vong|qua doi)\b|"
                              r"tu tuat|mai tang|tu nguyen|dieu kien ho so|nop ho so|mang thai ho", q)
            and query_event_time(query).start >= date(2025, 7, 1)):
        if re.search(r"chi (?:co )?(?:cha|bo|chong) (?:co |dang )?(?:dong|tham gia)", q):
            guide = ("Nếu chỉ người cha tham gia BHXH bắt buộc và người mẹ qua đời sau khi sinh, người cha "
                     "**được nghỉ hưởng chế độ thai sản đến khi con đủ 6 tháng tuổi** theo khoản 7 Điều 53 Luật Bảo hiểm xã hội.")
            clause = 7
        elif "khong nghi viec" in q:
            guide = ("Nếu người cha hoặc người trực tiếp nuôi dưỡng thuộc trường hợp ở khoản 5 Điều 53 và vẫn đi làm, "
                     "họ được nhận tiền lương và trợ cấp thai sản cho phần thời gian còn lại của người mẹ. Theo khoản 6 "
                     "Điều 53 Luật Bảo hiểm xã hội, thời gian hưởng trợ cấp tính từ ngày liền sau ngày người mẹ qua đời.")
            return LookupTopic("surviving_carer_at_work", "", (), guide, applicability_query=query,
                               exact_chunk_ids=(f"{INSURANCE}#d53-k5", f"{INSURANCE}#d53-k6"))
        else:
            guide = ("**Người cha hoặc người trực tiếp nuôi dưỡng có thể nghỉ hưởng chế độ thai sản để chăm con.** "
                     "Khoản 5 Điều 53 Luật Bảo hiểm xã hội phân biệt hai trường hợp khi người mẹ tham gia BHXH bắt buộc "
                     "và qua đời sau khi sinh.\n\n"
                     "1. Nếu mẹ đủ điều kiện hưởng thai sản, người chăm con được nghỉ **phần thời gian thai sản còn lại của mẹ**.\n\n"
                     "2. Nếu mẹ có tham gia nhưng chưa đủ điều kiện tại khoản 2, 3 hoặc 5 Điều 50, người chăm con được "
                     "nghỉ **đến khi con đủ 6 tháng tuổi**.")
            clause = 5
        guide += "\n\nThời gian nghỉ tính cả ngày lễ, Tết và ngày nghỉ hằng tuần theo khoản 9 Điều 53."
        return LookupTopic("surviving_carer_maternity_leave", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{INSURANCE}#d53-k{clause}", f"{INSURANCE}#d53-k9"))
    role = family_benefit_role(query)
    if (not role or not re.search(r"thai san|huong che do|duoc nghi", q)
            or not re.search(r"bao nhieu ngay|may ngay|thoi (?:diem|gian)|khi nao|duoc nghi|khong nghi viec|it nhat", q)
            or re.search(r"tu nguyen|tu vong|chet|qua doi|duong suc|ho so|thu tuc|khieu nai|sa thai|"
                         r"tinh tien|muc dong|tien luong|muc tro cap|bao nhieu tien|\d+ trieu", q)
            or query_event_time(query).start < date(2025, 7, 1)):
        return None
    article = FAMILY_BENEFIT_ARTICLES[role]
    if role == "SURROGATE_BIRTH_BENEFIT":
        if not re.search(r"sau (?:khi )?sinh|giao (?:dua )?(?:tre|con)|ke tu ngay sinh", q):
            return None
        ids = (f"{INSURANCE}#d54-k3-a", f"{INSURANCE}#d53-k1")
        topic = LookupTopic("surrogate_handover", "", (), "", applicability_query=query, exact_chunk_ids=ids)
        context = complete_topic_context(builder, topic, query)
        if not context:
            return None
        source = next(b.content for b in context.evidence_blocks if b.chunk_id == ids[0])
        minimum = re.search(r"cho đến khi đủ (\d+) ngày tính cả ngày nghỉ lễ, tết, ngày nghỉ hằng tuần", " ".join(source.split()))
        if not minimum:
            return None
        guide = ("Nếu đủ điều kiện, người mang thai hộ được nghỉ đến thời điểm giao trẻ ghi trong văn bản xác nhận "
                 "của hai bên, trong giới hạn thời gian nghỉ sinh tại khoản 1 Điều 53 Luật Bảo hiểm xã hội. "
                 f"Nếu giao trẻ khi chưa đủ {int(minimum[1])} ngày kể từ ngày sinh, người mang thai hộ vẫn được nghỉ "
                 f"**cho đủ {int(minimum[1])} ngày kể từ ngày sinh**, tính cả ngày lễ, Tết và ngày nghỉ hằng tuần "
                 "(điểm a khoản 3 Điều 54).")
        return LookupTopic(topic.key, "", (), guide, exact_chunk_ids=ids, applicability_query=query)
    if role == "ADOPTIVE_PARENT_BENEFIT":
        if (not re.search(r"duoi 0?6 thang|chua du 0?6 thang", q)
                or re.search(r"tu du 0?6 thang|tren 0?6 thang|so sanh", q)):
            return None
        clause = 2 if "khong nghi viec" in q else 1
    else:
        clause = 1
    # The statute states the starting event, end and exceptions in the same clause.
    # Keep the exact actors and their conditions when formatting that text.
    clauses = (1, 2) if role == "CONTRACEPTION_LEAVE" else (clause,)
    topic = LookupTopic(role.lower(), "", ((INSURANCE, article, clauses),), "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    statements = []
    for block in context.evidence_blocks:
        body = re.sub(r"^\d+\.\s*", "", " ".join(block.content.split())).rstrip(" ;.")
        if role == "INTENDED_MOTHER_BENEFIT":
            body = "Nếu đã đủ điều kiện đóng BHXH, người mẹ nhờ mang thai hộ " + body[:1].lower() + body[1:]
        statements.extend(re.split(r"(?<=\.)\s+(?=Trường hợp|Nếu cả)", body + "."))
    guide = (statements[0] if len(statements) == 1 else "\n\n".join(f"{i}. {s}" for i, s in enumerate(statements, 1)))
    guide += f" Căn cứ là Điều {article} Luật Bảo hiểm xã hội."
    return LookupTopic(topic.key, "", topic.provisions, guide, applicability_query=query)


def pregnancy_medical_leave(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (not re.search(r"kham thai|say thai|pha thai|thai chet|thai ngoai tu cung", q)
            or re.search(r"tu nguyen|ho so|thu tuc|tien luong|bao nhieu tien|muc huong|nghi bu|"
                         r"ky luat|sa thai|cham dut|boi thuong|tranh chap|bao hiem y te|bhyt", q)
            or query_event_time(query).start < date(2025, 7, 1)):
        return None
    examination = "kham thai" in q
    pregnancy_loss = bool(re.search(r"say thai|pha thai|thai chet|thai ngoai tu cung", q))
    if examination == pregnancy_loss or not re.search(r"bao nhieu|may (?:ngay|lan)|duoc nghi|"
                                                     r"thoi gian|quyen nghi|cuoi tuan|ngay le", q):
        return None
    if examination:
        topic = LookupTopic("prenatal_examination_days", "", ((INSURANCE, 51, (1, 2)),), "", applicability_query=query)
        context = complete_topic_context(builder, topic, query)
        if not context:
            return None
        source = " ".join(context.evidence_blocks[0].content.split())
        counts = re.search(r"tối đa (\d+) lần, mỗi lần không quá (\d+) ngày", source)
        if not counts:
            return None
        guide = (f"Trong thời gian mang thai, bạn được nghỉ hưởng chế độ thai sản để đi khám thai **tối đa {int(counts[1])} lần, "
                 f"mỗi lần không quá {int(counts[2])} ngày làm việc**. Ngày lễ, Tết và ngày nghỉ hằng tuần không tính "
                 "vào số ngày nghỉ này (khoản 1 và 2 Điều 51 Luật Bảo hiểm xã hội).")
        return LookupTopic(topic.key, "", topic.provisions, guide, applicability_query=query)
    article = f"{INSURANCE}#d52"
    if (re.search(r"(?:tu du |it nhat )22 tuan|2[2-9] tuan|3\d tuan", q)
            and not re.search(r"duoi|chua du|khong du|thai ngoai tu cung|chua ro", q)
            and re.search(r"(?:da |neu )?du dieu kien", q)):
        guide = ("Nếu thai từ đủ 22 tuần tuổi và người mẹ đã đủ điều kiện tại khoản 2, 3 hoặc 5 Điều 50, "
            "thì khi sảy thai, phá thai, thai chết trong tử cung hoặc trong khi chuyển dạ, **người mẹ và người chồng "
            "được nghỉ hưởng chế độ thai sản như khi người mẹ sinh con** theo khoản 2 Điều 52. "
            "Đối với người chồng, quyền nghỉ khi vợ sinh con áp dụng cho người đang tham gia BHXH bắt buộc.")
        ids = (article + "-k2", f"{INSURANCE}#d53-k2")
        if query_event_time(query).start >= date(2026, 7, 1):
            guide += ("\n\nKhoản 2 Điều 2 Nghị định 168/2026/NĐ-CP loại trừ trường hợp này khỏi chính sách nghỉ "
                      "tăng thêm khi sinh con thứ hai. Hai vợ chồng vẫn hưởng thời gian nghỉ theo chế độ thông thường.")
            ids += ("ND_168_2026#d2-k2",)
        return LookupTopic("pregnancy_loss_birth_regime", "", (), guide, applicability_query=query, exact_chunk_ids=ids)
    # One explicitly stated gestational age or statutory age band, with no second regime assumed.
    age = re.search(r"\bthai (duoi |chua du |duoc )?(\d+) tuan\b", q)
    if not age or re.search(r"\b(?:hoac|khoang|hon|den duoi)\b|\d+ tuan (?:va |le )?\d+ ngay", q):
        return None
    weeks = int(age[2])
    if not 0 < weeks < 22:
        return None
    topic = LookupTopic("pregnancy_loss_days", "", ((INSURANCE, 52, (1, 3)),), "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    for point in enumerated_clause_points(context.evidence_blocks[0].content):
        rule = re.fullmatch(r"(\d+) ngày nếu thai (?:dưới (\d+) tuần tuổi|từ đủ (\d+) tuần tuổi đến dưới (\d+) tuần tuổi)", point, re.I)
        if not rule:
            continue
        low, high = int(rule[3] or 0), int(rule[2] or rule[4])
        start, end = (0, weeks) if age[1] in {"duoi ", "chua du "} else (weeks, weeks + 1)
        if low <= start and end <= high:
            guide = (f"Trong trường hợp bạn nêu, người hành nghề khám bệnh, chữa bệnh tại cơ sở khám bệnh, chữa bệnh "
                     f"chỉ định thời gian nghỉ, tối đa **{int(rule[1])} ngày**. Thời gian này tính cả ngày lễ, Tết "
                     "và ngày nghỉ hằng tuần (khoản 1 và 3 Điều 52 Luật Bảo hiểm xã hội).")
            return LookupTopic(topic.key, "", topic.provisions, guide, applicability_query=query)
    return None


def maternal_contribution_condition(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (not re.search(r"lao dong nu|nguoi me|toi (?:mang thai|sinh con)", q)
            or not re.search(r"sinh con|truoc (?:khi |ngay )?sinh", q)
            or not re.search(r"thai san|nghi (?:viec )?(?:de )?(?:dieu tri vo sinh|duong thai)", q)
            or not re.search(r"dieu kien|dong.{0,16}(?:bao nhieu|may) thang", q)
            or re.search(r"nhan nuoi|mang thai ho|vo sinh doi|nguoi cha|lao dong nam|nguoi chong|ca vo va chong|"
                         r"tu nguyen|thu tuc|ho so|bao nhieu (?:tien|ngay)|muc huong|tro cap mot lan|"
                         r"sa thai|trai (?:phap )?luat|nghi som|khieu nai", q)):
        return None
    death_or_loss = re.search(r"say thai|thai chet|qua doi|tu vong|mat con", q)
    if death_or_loss or query_event_time(query).start < date(2025, 7, 1):
        return None
    ended = re.search(r"cham dut hop dong|thoi viec|da nghi viec (?:han |tai cong ty )?truoc", q)
    if ended and "du dieu kien" in q:
        return LookupTopic("mother_eligible_before_termination", "", ((INSURANCE, 50, (4,)),),
            "Nếu bạn đã đáp ứng điều kiện tại khoản 2, 3 hoặc 5 Điều 50, bạn **vẫn được hưởng chế độ thai sản khi sinh con** "
            "dù đã chấm dứt hợp đồng trước ngày sinh. Theo khoản 4 Điều 50 Luật Bảo hiểm xã hội, thời gian hưởng thai sản "
            "trong trường hợp này không được tính là thời gian đóng BHXH.", applicability_query=query)
    if ended:
        return None
    rest = "duong thai" in q
    treatment = "dieu tri vo sinh" in q
    if rest and treatment:
        return None
    clause = 5 if treatment else 3 if rest else 2
    clauses = [clause]
    if clause != 2 and re.search(r"thong thuong|so sanh|khac gi|khac voi", q):
        clauses.append(2)
    prior_year = bool(treatment and re.search(r"(?:tu du |du |tong cong )?12 thang tro len|tong (?:cong )?12 thang", q))
    evidence_clauses = (*clauses, 3) if prior_year else tuple(clauses)
    topic = LookupTopic("mother_contribution_period", "", ((INSURANCE, 50, evidence_clauses),), "", applicability_query=query)
    source = complete_topic_context(builder, topic, query)
    if not source:
        return None
    passages = {str(b.clause_number): " ".join(b.content.split()) for b in source.evidence_blocks}
    sections = []
    for number in clauses:
        passage = passages.get(str(number), "")
        window = re.search(r"từ đủ (\d+) tháng trở lên trong thời gian (\d+) tháng liền kề trước khi sinh con", passage)
        if not window:
            return None
        rule = f"đã đóng BHXH bắt buộc **từ đủ {int(window[1])} tháng trong {int(window[2])} tháng liền kề trước khi sinh con**"
        if number == 5:
            description = "Nếu bạn phải nghỉ việc để điều trị vô sinh, bạn đủ điều kiện về thời gian đóng khi " + rule
        elif number == 3:
            total = re.search(r"đã đóng bảo hiểm xã hội bắt buộc từ đủ (\d+) tháng trở lên mà khi mang thai", passage)
            if not total:
                return None
            description = (f"Nếu phải nghỉ dưỡng thai theo chỉ định của người hành nghề tại cơ sở khám bệnh, chữa bệnh, bạn "
                           f"cần đã đóng BHXH bắt buộc tổng cộng từ đủ {int(total[1])} tháng và " + rule)
        else:
            description = "Trong trường hợp sinh con thông thường, người mẹ đủ điều kiện về thời gian đóng khi " + rule
        sections.append(f"{description} (khoản {number} Điều 50 Luật Bảo hiểm xã hội).")
    guide = sections[0] if len(sections) == 1 else "\n\n".join(f"{i}. {part}" for i, part in enumerate(sections, 1))
    if prior_year:
        guide += ("\n\nMốc đã đóng tổng cộng từ đủ 12 tháng thuộc trường hợp phải nghỉ dưỡng thai theo chỉ định "
                  "ở khoản 3. Khoản 5 về điều trị vô sinh chỉ xét số tháng đóng trong khoảng thời gian trước sinh nêu trên.")
    return LookupTopic(topic.key, "", topic.provisions, guide, applicability_query=query)


def maternity_daily_formula(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (not re.search(r"thai san|kham thai", q) or not re.search(r"(?:mot|1|moi) ngay|theo ngay", q)
            or not asks_formula_only(query, {})
            or re.search(r"tu nguyen|duong suc|tro cap mot lan|om dau|tai nan|dieu kien|ho so|thu tuc", q)):
        return None
    event = query_event_time(query)
    if event.error or event.start < date(2025, 7, 1):
        return None
    exam = "kham thai" in q
    father = bool(re.search(r"\b(?:vo sinh|chong|lao dong nam|nguoi cha)\b", q))
    if father and re.search(r"mang thai ho|nhan (?:nuoi|con nuoi)", q):
        return None
    other = bool(re.search(r"ngay le\b|say thai|pha thai|thai chet|thai ngoai tu cung|triet san|tranh thai", q))
    # “ngày lễ” and “ngày lẻ” are different facts; only odd remaining days use clause 3.
    if "ngay le" in q and not re.search(r"ngày lẻ|ngay le con lai", query, re.I):
        return None
    clauses = []
    if exam or father or not other:
        clauses.append(2)
    if other or not (exam or father):
        clauses.append(3)
    topic = LookupTopic("maternity_daily_formula", "", ((INSURANCE, 59, tuple(clauses)),), "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    statements = []
    for block in context.evidence_blocks:
        match = re.search(r"trợ cấp thai sản một tháng chia cho (\d+) ngày", " ".join(block.content.split()))
        if not match:
            return None
        cases = ("Khi người lao động nghỉ khám thai hoặc người chồng nghỉ khi vợ sinh con"
                 if str(block.clause_number) == "2" else
                 "Khi kỳ nghỉ sinh hoặc nhận con có ngày lẻ, hoặc khi nghỉ theo Điều 52 hay Điều 57")
        statements.append(f"{cases}, trợ cấp cho một ngày bằng **trợ cấp thai sản một tháng chia cho {int(match[1])}** "
                          f"(khoản {block.clause_number} Điều 59 Luật Bảo hiểm xã hội).")
    guide = statements[0] if len(statements) == 1 else "\n\n".join(f"{i}. {s}" for i, s in enumerate(statements, 1))
    return LookupTopic(topic.key, "", topic.provisions, guide, applicability_query=query)


def _birth_grant(query: str, q: str, builder: ContextBuilder) -> BirthLeaveAssessment | None:
    family_event = re.search(r"mang thai ho|nhan (?:nuoi (?:con|tre)|con nuoi)", q)
    recipient = re.search(r"\bai (?:se |duoc |co quyen )?(?:huong|nhan)|(?:chong|cha) (?:co )?duoc (?:huong|nhan)", q)
    event = query_event_time(query)
    if event.error or event.start < date(2025, 7, 1):
        return None
    if (recipient and "sinh con" in q and not family_event
            and not re.search(r"tu nguyen|bao nhieu|may lan|ho so|thu tuc|mat|tu vong|qua doi|duoc nghi", q)):
        topic = LookupTopic("birth_grant_recipient", "", ((INSURANCE, 58, (1,)), (INSURANCE, 50, (2,))), "", applicability_query=query)
        context = complete_topic_context(builder, topic, query)
        if context is None:
            return None
        by_id = {b.chunk_id: " ".join(b.content.split()) for b in context.evidence_blocks}
        mother = by_id.get(f"{INSURANCE}#d58-k1", "")
        period = re.search(r"từ đủ (\d+) tháng trở lên trong thời gian (\d+) tháng", by_id.get(f"{INSURANCE}#d50-k2", ""))
        if "thì người chồng được trợ cấp một lần" not in mother or not period:
            return None
        fallback = (f"Nếu người mẹ không đủ điều kiện, **người chồng được nhận trợ cấp một lần khi sinh con** "
                    f"khi đã đóng BHXH bắt buộc từ đủ {int(period[1])} tháng trong {int(period[2])} tháng liền kề trước khi sinh.")
        guide = fallback if "khong du dieu kien" in q else (
            "Người mẹ đủ điều kiện được hưởng trợ cấp một lần khi sinh con. " + fallback)
        return BirthLeaveAssessment(topic=LookupTopic(topic.key, "", topic.provisions, guide +
            " Căn cứ là khoản 1 Điều 58 và khoản 2 Điều 50 Luật Bảo hiểm xã hội.", applicability_query=query))
    if not ("tro cap mot lan" in q and ("sinh con" in q or family_event)
            and re.search(r"muc tham chieu|may lan|bao nhieu|tinh (?:theo|bang) muc nao", q)):
        return None
    if re.search(r"nguoi cha|nguoi chong|\bvo\b|lao dong nam|tu nguyen|"
                 r"dieu kien (?:gi|nao)|(?:co du|co dap ung) dieu kien|luong huu|that nghiep|"
                 r"dong (?:bhxh )?(?:duoc )?\d+ thang|thu tuc|ho so|bao nhieu (?:ngay|thang)|may thang|nghi bao lau", q):
        return None
    if family_event and (re.search(r"dieu kien|ai (?:duoc|huong)|co duoc|co quyen|uu tien|bao nhieu (?:dong|tien)|tong tien", q)
                         or event.explicit):
        return None
    provisions = ((INSURANCE, 58, (4,)),) if family_event else ((INSURANCE, 58, (1, 4)), (INSURANCE, 141, (13,)))
    topic = LookupTopic("birth_grant", "", provisions, "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    text = " ".join(" ".join(b.content.split()) for b in context.evidence_blocks)
    factor = re.search(r"cho mỗi con.{0,90}bằng (\d+) lần mức tham chiếu tại tháng", text)
    if not factor:
        return None
    multiplier = int(factor[1])
    if family_event:
        guide = (f"Khi người lao động đủ điều kiện, mức trợ cấp một lần **cho mỗi con bằng {multiplier} lần mức tham chiếu**. "
                 "Mức tham chiếu được lấy tại tháng sinh con, tháng nhận con do nhờ mang thai hộ hoặc tháng nhận nuôi "
                 "con nuôi, tùy trường hợp (khoản 4 Điều 58 Luật Bảo hiểm xã hội).")
        return BirthLeaveAssessment(topic=LookupTopic(topic.key, "", provisions, guide, applicability_query=query))
    if "bằng mức lương cơ sở" not in text:
        return None
    guide = (f"Nếu người mẹ đủ điều kiện hưởng chế độ thai sản khi sinh con, tiền trợ cấp một lần "
             f"**cho mỗi con bằng {multiplier} lần mức tham chiếu của tháng sinh** (khoản 1 và khoản 4 Điều 58 Luật Bảo hiểm xã hội).")
    rate = reference_salary_rule(event.start, builder._get_chunk_by_id)
    followup = ""
    rate_ids = ()
    if rate and rate == reference_salary_rule(event.end, builder._get_chunk_by_id) and event.explicit:
        value, doc, url, rate_cid = rate
        rate_ids = (rate_cid,)
        monthly = format(value, ",").replace(",", ".")
        grant = format(value * multiplier, ",").replace(",", ".")
        guide += (f"\n\nỞ thời điểm bạn nêu, mức tham chiếu bằng mức lương cơ sở theo khoản 13 Điều 141. "
                  f"Với mức **{monthly} đồng/tháng**, người mẹ được **{grant} đồng cho mỗi con**. "
                  f"[Văn bản của Chính phủ về mức lương cơ sở ({doc})]({url})")
    elif re.search(r"muc tham chieu.{0,50}bao nhieu|bao nhieu (?:tien|dong)|so tien cu the", q):
        when = f"tháng sinh trong năm {event.start.year}" if event.explicit and event.start.year == event.end.year else "tháng và năm sinh con"
        followup = f"Bạn cho biết {when} để tính số tiền cụ thể được không?"
        guide += " " + followup
    return BirthLeaveAssessment(topic=LookupTopic(topic.key, "", topic.provisions, guide, applicability_query=query, exact_chunk_ids=rate_ids),
                               clarification=followup)


def _prior_living_children(q: str) -> int | None:
    counts = {"mot": 1, "1": 1, "hai": 2, "2": 2, "ba": 3, "3": 3}
    explicit = re.search(r"\b(mot|1|hai|2|ba|3) con (?:de )?(?:van )?con song", q)
    if explicit:
        return counts[explicit[1]]
    first = r"con (?:dau tien|dau|thu nhat|thu 1)"
    if re.search(first + r".{0,20}(?:da mat|da chet|khong con song)", q):
        return 0
    if re.search(first + r".{0,20}(?:con song|dang song)", q):
        return 1
    return None


def maternity_total(query: str, builder: ContextBuilder | None = None) -> LookupTopic | None:
    """Compute both components for the mother only when the period and salary are established."""
    q = fold_vietnamese(query)
    if not (re.search(r"tong (?:so )?tien.{0,30}thai san|tong (?:muc|so tien) (?:huong|che do) thai san", q)
            and re.search(r"sinh (?:mot|0?1) con|sinh con dau|mot con|0?1 con", q)
            and re.search(r"du dieu kien|dong du 12 thang|dong.{0,15}du 0?6 thang trong 12 thang", q)):
        return None
    if re.search(r"lao dong nam|nguoi chong|chong toi|vo sinh|cham vo|mang thai ho|sinh doi|sinh ba|con chet|"
                 r"tu nguyen|di lam som|khieu nai|boi thuong|duong suc|sinh non|chua du dieu kien|khong du dieu kien", q):
        return None
    event = query_event_time(query)
    if not event.explicit or event.error or event.start < date(2025, 7, 1):
        return None
    builder = builder or ContextBuilder()
    rate = reference_salary_rule(event.start, builder._get_chunk_by_id)
    if not rate or rate != reference_salary_rule(event.end, builder._get_chunk_by_id):
        return None
    value, doc, url, rate_cid = rate
    salary = parse_salary(query.lower()) if re.search(r"(?:binh quan|trung binh).{0,45}(?:luong|dong bhxh)|luong.{0,28}(?:binh quan|trung binh)", q) else None
    duration = re.search(r"nghi (?:thai san )?(0?[67]) thang", q)
    months = int(duration[1]) if duration else 6 if "sinh con dau" in q or event.end < date(2026, 7, 1) else None
    if months == 7 and (event.start < date(2026, 7, 1) or _prior_living_children(q) != 1):
        return None
    def money(v: float) -> str:
        return f"{v:,.0f}".replace(",", ".")
    provisions = ((INSURANCE, 50, (2,)), (INSURANCE, 53, (1,)), (INSURANCE, 58, (1, 4)),
                  (INSURANCE, 59, (1,)), (INSURANCE, 141, (13,)))
    if months == 7:
        provisions += (("ND_168_2026", 2, (1,)),)
    items = (f"1. Mỗi tháng nghỉ, người mẹ hưởng 100% mức bình quân tiền lương đóng BHXH bắt buộc của "
             f"6 tháng gần nhất trước khi nghỉ.\n\n2. Với một con, trợ cấp một lần bằng 2 × {money(value)} = "
             f"**{money(2 * value)} đồng** theo mức tham chiếu của tháng sinh.")
    missing = []
    if salary is None:
        missing.append("mức bình quân tiền lương đóng BHXH của 6 tháng gần nhất trước khi nghỉ")
    if months is None:
        missing.append("số tháng nghỉ thai sản được hưởng")
    if salary is None or months is None:
        ask = "Bạn cho biết " + " và ".join(missing) + " để tính tổng tiền được không?"
    else:
        from rag.legal_calculator import BenefitCalculator
        result = BenefitCalculator.calculate_maternity(salary, leave_months=months, children_count=1,
                                                        reference_salary=value, benefit_date=event.start)
        if result.needs_clarification or not result.is_eligible:
            return None
        total = money(result.total_amount)
        items = (f"Nếu hưởng đủ {months} tháng như dữ kiện đã nêu, người mẹ nhận tổng cộng **{total} đồng**.\n\n"
                 f"1. Người mẹ hưởng 100% mức bình quân tiền lương đóng BHXH. Tiền thai sản cho {months} tháng là {money(salary)} × {months} = **{money(result.variables['monthly_benefit'])} đồng** "
                 f"(khoản 1 Điều 59).\n\n2. Trợ cấp một lần khi sinh một con là 2 × {money(value)} = "
                 f"**{money(result.variables['lump_sum_allowance'])} đồng** (khoản 4 Điều 58).")
        ask = ""
    return LookupTopic("maternity_total", "", provisions, items + f" [Mức lương cơ sở theo Nghị định {doc}]({url})",
                       applicability_query=query, clarification=ask, exact_chunk_ids=(rate_cid,))


def reference_level_lookup(query: str, builder: ContextBuilder | None = None) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if not (re.search(r"muc luong co so|muc tham chieu", q) and re.search(r"bao nhieu|may (?:dong|trieu)", q)):
        return None
    if re.search(r"tro cap|sinh con|tang bao nhieu|huu tri|dong bhxh|tien luong toi thieu|ho khau|bao nhieu lan|xu phat", q):
        return None
    event = query_event_time(query)
    if event.error or event.start < date(2025, 7, 1):
        return None
    builder = builder or ContextBuilder()
    rate = reference_salary_rule(event.start, builder._get_chunk_by_id)
    if not rate or rate != reference_salary_rule(event.end, builder._get_chunk_by_id):
        return None
    value, doc, url, rate_cid = rate
    amount = f"{value:,}".replace(",", ".")
    guide = (f"Mức lương cơ sở tại thời điểm bạn hỏi là **{amount} đồng/tháng** theo khoản 2 Điều 3 Nghị định {doc}. "
             "Khi chưa bãi bỏ mức lương cơ sở, mức tham chiếu trong Luật Bảo hiểm xã hội bằng mức lương cơ sở "
             "(khoản 13 Điều 141).")
    named = re.findall(r"\bngh[iị] [dđ][iị]nh (?:(?:số|so) )?(\d+/\d{4})", query, re.I)
    if len(named) == 1 and not doc.startswith(named[0] + "/"):
        guide = "Bạn đang viện dẫn một nghị định khác với văn bản ấn định mức lương cơ sở cho thời điểm này. " + guide
    return LookupTopic("reference_level", "", ((INSURANCE, 141, (13,)),),
                       guide + f" [Văn bản của Chính phủ về mức lương cơ sở]({url})", applicability_query=query, exact_chunk_ids=(rate_cid,))


def birth_leave_duration(query: str, builder: ContextBuilder) -> BirthLeaveAssessment | None:
    q = fold_vietnamese(query)
    if "tro cap mot lan" in q:
        return _birth_grant(query, q, builder)
    if not is_birth_leave_question(query):
        return None
    multiple_birth = r"(?:doi|hai|ba|tu|bon|[2-9])(?: (?:con|be))?"
    open_count = bool(re.search(
        rf"\bsinh (?:(?:tu|it nhat) {multiple_birth}|{multiple_birth} (?:tro len|hoac nhieu hon))\b", q))
    if re.search(r"mang thai ho|nhan nuoi|say thai|duong suc|kham thai|thai chet|con chet|me chet|"
                 r"di lam som|tro lai lam viec|di lam lai|muc huong|sa thai|cham dut|"
                 r"thu tuc|ho so|khieu nai|da nghi|nghi duoc \d+ (?:ngay|thang)|con lai|tro cap mot lan|muc tham chieu", q) or re.search(r"\btiền\b", query.lower()):
        return None
    subject = birth_leave_subject(query)
    both = subject == "both"
    father, mother = subject == "father", subject == "mother"
    if subject == "ambiguous":
        return BirthLeaveAssessment(clarification="Bạn đang hỏi thời gian nghỉ của người mẹ hay người cha? Hai chế độ áp dụng khác nhau.")
    # A general question gets the mother's and father's separate schedules;
    # do not silently assume a father because a retrieved passage mentions him.
    if not father and not mother and not both:
        return BirthLeaveAssessment(clarification="Bạn hỏi thời gian nghỉ sinh của lao động nữ hay nghỉ của lao động nam khi vợ sinh con?")
    if re.search(r"khong (?:biet|ro)|chua (?:biet|ro)|khong (?:phai )?(?:sinh )?(?:doi|con thu (?:hai|2))", q):
        return BirthLeaveAssessment(clarification="Cần làm rõ số con sinh trong lần này và thứ tự sinh con; hệ thống không suy đoán dữ kiện đang bị phủ định hoặc chưa rõ.")
    if both:
        provisions: tuple[tuple[str, int | str, tuple[int | str, ...]], ...] = (
            ("VBHN_18_2026", 139, (1,)),
            ("VBHN_58_2025", 53, (2, 3)),
        )
    elif father:
        provisions = (("VBHN_58_2025", 53, (2, 3)),)
    else:
        provisions = (("VBHN_18_2026", 139, (1,)),)
    topic = LookupTopic("birth_leave_duration", "", provisions, "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if context is None:
        return BirthLeaveAssessment(clarification="Chưa xác định được đầy đủ phiên bản điều luật về thời gian nghỉ sinh cho thời điểm này. Cần ngày sinh cụ thể và nguồn luật có hiệu lực tại ngày đó.")
    blocks = context.evidence_blocks
    father_window = ""
    if father or both:
        # Under the 2014 law the window is in the last sentence of clause 2.
        # The 2024 law has a separate clause governing the last instalment.
        window_block = next((b for b in blocks if str(b.clause_number) == "3"
                             and "kể từ ngày vợ sinh con" in b.content), None)
        if window_block:
            days = re.search(r"trong khoảng thời gian (\d+) ngày kể từ ngày vợ sinh con", window_block.content)
            if days and "lần cuối cùng" in window_block.content:
                father_window = (
                    f"Người cha đang tham gia BHXH bắt buộc phải bắt đầu nghỉ trong **{int(days[1])} ngày kể từ ngày vợ sinh con**. "
                    f"Nếu chia thành nhiều đợt, đợt cuối cũng phải bắt đầu trong thời hạn đó. Tổng số ngày nghỉ "
                    f"vẫn theo khoản 2 Điều {window_block.article_number} Luật Bảo hiểm xã hội."
                )
                if father and re.search(r"(?:thoi gian|ngay|thoi diem) bat dau nghi|chia .{0,45}nhieu dot|"
                                        r"nghi (?:lam |thanh )?nhieu dot|nghi lien tuc mot lan", q) and not re.search(
                    r"bao nhieu ngay lam viec|may ngay lam viec|va (?:so ngay|thoi gian) (?:duoc )?nghi", q
                ):
                    return BirthLeaveAssessment(topic=LookupTopic(topic.key, "", (),
                        father_window + f" Thời hạn bắt đầu nghỉ được quy định tại khoản 3 Điều {window_block.article_number}.",
                        applicability_query=query, exact_chunk_ids=(window_block.chunk_id,)))
    exact_ids: tuple[str, ...] = ()
    is_second = bool(re.search(r"\bcon thu (?:hai|2)\b", q))
    prior_alive = _prior_living_children(q)
    if re.search(r"sinh (?:mo |thuong )?con (?:dau(?: tien| long)?|thu nhat|thu 1)\b", q):
        # A living newborn in the first birth is not a previously living child.
        prior_alive = 0
    second_policy = any("sinh con thứ hai" in " ".join(b.content.lower().split()) for b in blocks)
    condition_note = ""
    eligibility_question = ""
    if second_policy:
        policy_provisions = (("ND_168_2026", 2, (1, 2)),)
        policy_topic = LookupTopic("second_birth_conditions", "", policy_provisions, "")
        policy = complete_topic_context(builder, policy_topic, query)
        policy_text = " ".join(" ".join(b.content.split()) for b in policy.evidence_blocks) if policy else ""
        if not policy or "một con đẻ còn sống" not in policy_text or "đủ điều kiện hưởng chế độ thai sản" not in policy_text:
            return BirthLeaveAssessment(clarification="Thiếu căn cứ đầy đủ về điều kiện áp dụng chế độ sinh con thứ hai; chưa thể kết luận mức nghỉ tăng thêm.")
        provisions += policy_provisions
        personal_case = (re.search(r"\b(?:toi|minh|em) (?:la |dang |se |da |vua |duoc |co |sinh|nghi)|"
                                   r"\b(?:vo|chong|truong hop cua|gia dinh) (?:toi|minh|em)\b", q)
                         or re.search(r"\b(?:[Cc]hị|[Aa]nh)\s+[A-ZÀ-ỸĐ][a-zà-ỹđ]+\b", query))
        if is_second and prior_alive is None and not both and personal_case:
            eligibility_question = "Ngay trước lần sinh này, người mẹ có đúng một con đẻ còn sống không?"
        condition_note = (
            "Chế độ sinh con thứ hai chỉ áp dụng khi tại thời điểm sinh người mẹ có một con đẻ còn sống "
            "và người hưởng đủ điều kiện thai sản theo pháp luật BHXH, theo khoản 1 Điều 2 Nghị định 168/2026. "
            "Khoản 2 Điều này còn loại trừ trường hợp dẫn chiếu khoản 2 Điều 52 Luật BHXH. "
        )
    if both:
        mother_blk = next((b for b in blocks if str(b.article_number) == "139" and str(b.clause_number) == "1"), None)
        father_blk = next((b for b in blocks if str(b.clause_number) == "2" and str(b.article_number) in {"53", "34"}), None)
        if mother_blk is None or father_blk is None:
            return BirthLeaveAssessment(clarification="Thiếu toàn văn điều khoản nghỉ thai sản của người mẹ hoặc người cha.")
        m_text = " ".join(mother_blk.content.split())
        base_m = re.search(r"trước và sau khi sinh con là\s+(\d+)\s+tháng", m_text)
        sec_m = re.search(r"trường hợp sinh con thứ hai[^;]+?là\s+(\d+)\s+tháng", m_text)
        ext_m = re.search(r"nghỉ thêm\s+(\d+)\s+tháng", m_text)
        bef_m = re.search(r"nghỉ trước khi sinh không quá\s+(\d+)\s+tháng", m_text)
        f_text = " ".join(father_blk.content.split())
        f_art = str(father_blk.article_number)
        if father_blk.chunk_id.startswith("L_58_2014#"):
            closing = re.search(r"Thời gian nghỉ việc hưởng chế độ thai sản quy định tại khoản này.*$", f_text)
            if not closing or "30 ngày đầu" not in closing[0]:
                return BirthLeaveAssessment(clarification="Thiếu đoạn quy định thời hạn nghỉ 30 ngày của phiên bản Luật BHXH 2014.")
            f_text = f_text[:closing.start()].strip()
            father_window = closing[0]
        f_points = {m[1]: m[2].strip() for m in re.finditer(r"(?:^|\s)([a-d])\)\s*(.*?)(?=\s[a-d]\)|$)", f_text)}
        f_days = {p: re.search(r"(\d+)\s+ngày làm việc", body) for p, body in f_points.items()}
        if not base_m or not ext_m or not bef_m or set(f_points) != {"a", "b", "c", "d"} or not all(f_days.values()):
            return BirthLeaveAssessment(clarification="Chưa đọc được đầy đủ mức nghỉ của người mẹ và người cha từ văn bản gốc.")
        n_f = {p: int(match[1]) for p, match in f_days.items() if match}
        multiple = re.search(r"sinh (doi|ba|tu|bon|[2-9])\b", q)
        count = {"doi": 2, "ba": 3, "tu": 4, "bon": 4}.get(multiple[1], 0) if multiple else 1
        if multiple and not count:
            count = int(multiple[1])
        inc_m = max(0, count - 1) * int(ext_m[1])
        twins = count == 2
        no_surgery = bool(re.search(r"khong (?:phai )?(?:phau thuat|mo)|sinh thuong", q))
        surgery = not no_surgery and bool(re.search(r"phau thuat|sinh mo", q))

        if sec_m and is_second and prior_alive is None:
            m_norm = int(base_m[1]) + inc_m
            m_sec = int(sec_m[1]) + inc_m
            mother_part = (
                f"**1. Thời gian nghỉ thai sản của người mẹ (khoản 1 Điều 139 Bộ luật Lao động):** "
                f"**{m_sec:02d} tháng ({m_sec} tháng)** nếu tại thời điểm sinh có đúng một con đẻ còn sống và đủ điều kiện hưởng chế độ thai sản theo pháp luật BHXH "
                f"(theo khoản 1 Điều 2 Nghị định 168/2026/NĐ-CP); trường hợp không đáp ứng điều kiện sinh con thứ hai nêu trên thì thời gian nghỉ thông thường là "
                f"**{m_norm:02d} tháng ({m_norm} tháng)**. Thời gian nghỉ trước khi sinh không quá {int(bef_m[1])} tháng."
            )
            exact_ids = (f"{father_blk.chunk_id}-c",)
            alt_pt = "d" if (twins and surgery) else "c" if twins else "b" if surgery else "a"
            father_part = (
                f"**2. Thời gian nghỉ hưởng chế độ thai sản của người chồng (khoản 2, khoản 3 Điều {f_art} Luật Bảo hiểm xã hội):** "
                f"nếu người chồng đang tham gia BHXH bắt buộc và đáp ứng điều kiện vợ sinh con thứ hai có một con đẻ còn sống tại thời điểm sinh thì được nghỉ "
                f"**{n_f['c']} ngày làm việc** (theo **điểm c khoản 2 Điều {f_art}**); trường hợp không thuộc diện sinh con thứ hai đủ điều kiện nêu trên thì áp dụng mức "
                f"**{n_f[alt_pt]} ngày làm việc** (theo **điểm {alt_pt} khoản 2 Điều {f_art}**)."
            )
        else:
            qual_sec = sec_m is not None and prior_alive == 1
            m_months = (int(sec_m[1]) if sec_m and qual_sec else int(base_m[1])) + inc_m
            mother_part = (
                f"**1. Thời gian nghỉ thai sản của người mẹ (khoản 1 Điều 139 Bộ luật Lao động):** "
                f"**{m_months:02d} tháng ({m_months} tháng)** tổng cộng trước và sau khi sinh "
                f"(nghỉ trước sinh không quá {int(bef_m[1])} tháng)."
            )
            if twins and (surgery or no_surgery):
                f_pt = "d" if surgery else "c"
            elif sec_m and is_second and prior_alive == 1:
                f_pt = "c"
            elif surgery or no_surgery:
                f_pt = "b" if surgery else "a"
            else:
                f_pt = ""
            if f_pt:
                exact_ids = (f"{father_blk.chunk_id}-{f_pt}",)
                father_part = (
                    f"**2. Thời gian nghỉ hưởng chế độ thai sản của người chồng (điểm {f_pt} khoản 2 Điều {f_art} Luật Bảo hiểm xã hội):** "
                    f"**{n_f[f_pt]} ngày làm việc** (áp dụng khi người chồng đang tham gia BHXH bắt buộc)."
                )
            else:
                father_part = (
                    f"**2. Thời gian nghỉ của người chồng (khoản 2 Điều {f_art} Luật Bảo hiểm xã hội, khi đang tham gia BHXH bắt buộc):**\n\n"
                    + "\n".join(f"- **Điểm {p}:** {body}" for p, body in f_points.items())
                )
        if open_count:
            mother_part = ("**1. Người mẹ** được nghỉ thêm "
                           f"{int(ext_m[1])} tháng cho mỗi con từ con thứ hai trong cùng lần sinh, "
                           f"ngoài thời gian nghỉ cơ bản {int(base_m[1])} tháng"
                           + (f" hoặc {int(sec_m[1])} tháng nếu đủ điều kiện chế độ sinh con thứ hai" if sec_m else "")
                           + " (khoản 1 Điều 139).")
            father_part = (f"**2. Người cha** đang tham gia BHXH bắt buộc áp dụng khoản 2 Điều {f_art}.\n\n"
                           + "\n".join(f"- Điểm {p}) {f_points[p]}" for p in ("c", "d")))
            exact_ids = ()
        guide = mother_part + "\n\n" + father_part
        if condition_note:
            guide += "\n\n" + condition_note
        if father_window:
            guide += "\n\n" + father_window
        return BirthLeaveAssessment(
            topic=LookupTopic(topic.key, "", provisions, guide, applicability_query=query, exact_chunk_ids=exact_ids)
        )
    if mother:
        text = " ".join(blocks[0].content.split())
        base = re.search(r"trước và sau khi sinh con là\s+(\d+)\s+tháng", text)
        second = re.search(r"trường hợp sinh con thứ hai[^;]+?là\s+(\d+)\s+tháng", text)
        extra = re.search(r"nghỉ thêm\s+(\d+)\s+tháng", text)
        before = re.search(r"nghỉ trước khi sinh không quá\s+(\d+)\s+tháng", text)
        if not base or not extra or not before:
            return BirthLeaveAssessment(clarification="Nguồn điều luật về thời gian nghỉ sinh chưa đủ rõ để tính số tháng an toàn.")
        multiple = re.search(r"sinh (doi|ba|tu|bon|[2-9])\b", q)
        count = {"doi": 2, "ba": 3, "tu": 4, "bon": 4}.get(multiple[1], 0) if multiple else 1
        if multiple and not count:
            count = int(multiple[1])
        no_insurance_eligibility = bool(re.search(r"(?:khong|chua) du dieu kien.*(?:bhxh|thai san)", q))
        qualifies_second = second is not None and prior_alive == 1 and not no_insurance_eligibility
        increment = max(0, count - 1) * int(extra[1])
        months = (int(second[1]) if second and qualifies_second else int(base[1])) + increment
        qualifier = (", nếu tại thời điểm sinh có một con đẻ còn sống và đủ điều kiện hưởng thai sản theo pháp luật BHXH"
                     if qualifies_second else "")
        guide = f"**Thời gian nghỉ thai sản của người mẹ: {months} tháng{qualifier}, tính tổng trước và sau sinh.** "
        provision = context.chunk_metadata_registry.get(blocks[0].chunk_id, {})
        effective_from = str(provision.get("provision_effective_from") or "")
        if second and re.fullmatch(r"\d{4}-\d{2}-\d{2}", effective_from):
            year, month, day = effective_from.split("-")
            guide += f"Mức nghỉ theo diện sinh con thứ hai áp dụng từ {day}/{month}/{year} theo khoản 1 Điều 139. "
        else:
            guide += "Thời gian nghỉ được quy định tại khoản 1 Điều 139 Bộ luật Lao động. "
        if is_second and not second:
            guide += "Phiên bản này chưa có quy định tăng thời gian nghỉ riêng khi sinh con thứ hai. "
        if second and prior_alive is not None and not qualifies_second:
            guide += "Dữ kiện đã nêu không đáp ứng điều kiện để tự áp dụng mức nghỉ tăng thêm do sinh con thứ hai. "
        guide += condition_note
        guide += (f"Thời gian nghỉ trước sinh không quá {int(before[1])} tháng. "
                  f"Nếu sinh từ hai con trong cùng một lần, từ con thứ hai mỗi con được nghỉ thêm {int(extra[1])} tháng. "
                  "Thời gian nghỉ và điều kiện nhận tiền BHXH là hai nội dung cần xét riêng.")
        if second and prior_alive is None and not no_insurance_eligibility:
            guide = (f"Người mẹ được nghỉ **{int(base[1]) + increment} tháng** theo chế độ thông thường. "
                     f"Nếu đủ điều kiện hưởng chế độ sinh con thứ hai, người mẹ được nghỉ **{int(second[1]) + increment} tháng**. "
                     + guide.split("** ", 1)[1])
        claimed_months = re.search(r"\bco\b.{0,55}\b(\d+) thang.{0,15}\bkhong\b", q)
        explicit_single = bool(re.search(r"(?:mot|1) con|chi (?:mot|1) (?:em )?be", q))
        if open_count:
            guide = (f"Khi sinh nhiều con trong cùng một lần, người mẹ được **nghỉ thêm {int(extra[1])} tháng "
                     f"cho mỗi con từ con thứ hai** (khoản 1 Điều 139 Bộ luật Lao động).\n\n"
                     f"1. Thời gian nghỉ cơ bản là {int(base[1])} tháng"
                     + (f", hoặc {int(second[1])} tháng nếu đủ điều kiện hưởng chế độ sinh con thứ hai" if second else "")
                     + f".\n\n2. Nếu sinh đôi, người mẹ cộng thêm {int(extra[1])} tháng vào thời gian cơ bản. "
                     f"Nếu sinh ba, người mẹ cộng thêm {2 * int(extra[1])} tháng.")
            if condition_note:
                guide += "\n\n" + condition_note.strip()
        elif claimed_months and (multiple or explicit_single or "mac nhien" in q) and (not second or prior_alive is not None):
            if int(claimed_months[1]) != months:
                guide = "Không. Với dữ kiện đã nêu, mức thời gian đó không áp dụng. " + guide
            elif qualifies_second:
                guide = "Có, nếu đáp ứng đủ điều kiện hưởng chế độ sinh con thứ hai nêu dưới đây. " + guide
            else:
                guide = "Có. " + guide
    else:
        parent = next((b for b in blocks if str(b.clause_number) == "2"), None)
        if parent is None:
            return BirthLeaveAssessment(clarification="Thiếu khoản quy định thời gian nghỉ của người cha.")
        text = " ".join(parent.content.split())
        article = str(parent.article_number)
        old_window = ""
        if parent.chunk_id.startswith("L_58_2014#"):
            closing = re.search(r"Thời gian nghỉ việc hưởng chế độ thai sản quy định tại khoản này.*$", text)
            if not closing or "30 ngày đầu" not in closing[0]:
                return BirthLeaveAssessment(clarification="Thiếu đoạn quy định thời hạn nghỉ 30 ngày của phiên bản Luật BHXH 2014.")
            old_window = closing[0]
            text = text[:closing.start()].strip()
        points = {m[1]: m[2].strip() for m in re.finditer(r"(?:^|\s)([a-d])\)\s*(.*?)(?=\s[a-d]\)|$)", text)}
        days = {p: re.search(r"(\d+)\s+ngày làm việc", body) for p, body in points.items()}
        if set(points) != {"a", "b", "c", "d"} or not all(days.values()):
            return BirthLeaveAssessment(clarification="Chưa đọc được đầy đủ các mức nghỉ của người cha từ văn bản gốc.")
        n = {p: int(match[1]) for p, match in days.items() if match}
        alternatives = re.search(r"(?:sinh (?:mot|1) (?:con|be)|sinh thuong).{0,150}\b(?:neu|con khi|so voi|hay)\b.{0,55}"
                                 r"(?:sinh doi|sinh mo|phau thuat|sinh ba)|sinh doi (?:hoac|hay) (?:phai )?phau thuat", q)
        if alternatives:
            guide = (f"Nếu người cha đang tham gia BHXH bắt buộc khi vợ sinh, khoản 2 Điều {article} "
                     "Luật Bảo hiểm xã hội xác định số ngày nghỉ theo từng trường hợp.\n\n"
                     f"1. Vợ sinh một con theo diện thông thường, không phải phẫu thuật và con từ đủ 32 tuần tuổi, "
                     f"người cha được nghỉ **{n['a']} ngày làm việc**.\n\n"
                     f"2. Nếu vợ sinh một con phải phẫu thuật hoặc con dưới 32 tuần tuổi, người cha được nghỉ **{n['b']} ngày làm việc**.\n\n"
                     f"3. Nếu vợ sinh đôi, người cha được nghỉ **{n['c']} ngày làm việc**. Nếu sinh đôi phải phẫu thuật, "
                     f"thời gian nghỉ là **{n['d']} ngày làm việc**.")
            extra = re.search(r"thêm (\d+) ngày làm việc cho mỗi con", points["c"])
            if extra:
                guide += f" Khi vợ sinh từ ba con trở lên, người cha được nghỉ thêm {int(extra[1])} ngày làm việc cho mỗi con từ con thứ ba."
            if condition_note:
                guide += f"\n\n4. Nếu thuộc chính sách sinh con thứ hai, người cha được nghỉ {n['c']} ngày làm việc. " + condition_note
            if old_window or father_window:
                guide += "\n\n" + (old_window or father_window)
            return BirthLeaveAssessment(topic=LookupTopic(topic.key, "", provisions, guide, applicability_query=query))
        twins = not open_count and bool(re.search(r"sinh doi", q))
        no_surgery = bool(re.search(r"khong (?:phai )?(?:phau thuat|mo)|sinh thuong", q))
        surgery = not no_surgery and bool(re.search(r"phau thuat|sinh mo", q))
        guide = "**Chế độ dưới đây chỉ áp dụng nếu người cha đang tham gia BHXH bắt buộc khi vợ sinh con.** "
        if not open_count and twins and (surgery or no_surgery):
            point = "d" if surgery else "c"
            exact_ids = (f"{parent.chunk_id}-{point}",)
            guide += f"Với dữ kiện vợ sinh đôi {'phải' if surgery else 'không'} phẫu thuật, thời gian nghỉ là **{n[point]} ngày làm việc**, theo điểm {point} khoản 2 Điều {article}.\n\n"
        elif not open_count and second_policy and is_second and prior_alive == 1:
            exact_ids = (f"{parent.chunk_id}-c",)
            guide += f"Nếu đủ điều kiện chế độ sinh con thứ hai dưới đây, thời gian nghỉ là **{n['c']} ngày làm việc**, theo điểm c khoản 2 Điều {article}.\n\n"
        elif second_policy and is_second and prior_alive is None:
            guide += (f"Nếu đáp ứng điều kiện của chế độ sinh con thứ hai, người cha được nghỉ **{n['c']} ngày làm việc**. "
                      "Cần kiểm tra điều kiện này trước khi chốt số ngày nghỉ.\n\n")
            exact_ids = (f"{parent.chunk_id}-c",)
        elif not open_count and re.search(r"(?:5|nam) ngay (?:lam viec )?hay (?:7|bay) ngay", q) and not twins:
            followup_question = ""
            weeks = re.search(r"(?:sinh (?:o |duoc )?(?:tuan(?: thu)? )?(\d+) tuan|sinh (?:o )?tuan (?:thu )?(\d+))", q)
            gestation = int(weeks[1] or weeks[2]) if weeks else None
            premature = bool(re.search(r"sinh (?:non )?duoi 32 tuan", q)) or (gestation is not None and gestation < 32)
            singleton = "sinh mot con" in q or "sinh 1 con" in q
            if singleton and (surgery or premature or (no_surgery and gestation is not None)):
                point = "b" if surgery or premature else "a"
                guide += f"Với dữ kiện bạn nêu, bạn được nghỉ **{n[point]} ngày làm việc** theo điểm {point} khoản 2 Điều {article}."
            else:
                guide += (f"Nếu vợ sinh một con, sinh thường và con từ đủ 32 tuần tuổi, bạn được nghỉ **{n['a']} ngày làm việc**. "
                          f"Nếu chỉ sinh một con nhưng phải phẫu thuật hoặc con sinh dưới 32 tuần tuổi, bạn được nghỉ **{n['b']} ngày làm việc**.")
                missing = []
                if not singleton:
                    missing.append("vợ bạn sinh bao nhiêu con trong lần này")
                if not (surgery or no_surgery or premature):
                    missing.append("vợ bạn có phải phẫu thuật không")
                if gestation is None and not (surgery or premature):
                    missing.append("con sinh ở tuần thai nào")
                followup_question = "Bạn cho biết " + ", ".join(missing) + "?"
                guide += "\n\n" + followup_question
            return BirthLeaveAssessment(topic=LookupTopic(topic.key, "", provisions, guide, applicability_query=query),
                                       clarification=followup_question)
        first_surgery = surgery and not twins and prior_alive == 0 and not is_second
        if open_count:
            guide = (f"Khi vợ sinh nhiều con trong cùng một lần, người cha đang tham gia BHXH bắt buộc "
                     f"được nghỉ theo khoản 2 Điều {article} Luật Bảo hiểm xã hội.\n\n"
                     + "\n".join(f"- Điểm {p}) {points[p]}" for p in ("c", "d")))
        elif first_surgery:
            exact_ids = (f"{parent.chunk_id}-b", f"{parent.chunk_id}-d")
            guide = (f"Nếu vợ bạn sinh mổ một con và bạn đang đóng BHXH bắt buộc khi vợ sinh, "
                     f"bạn được nghỉ **{n['b']} ngày làm việc** (điểm b khoản 2 Điều {article} Luật Bảo hiểm xã hội). "
                     f"Nếu lần đầu này vợ sinh từ hai con trở lên và phải phẫu thuật, thời gian nghỉ là **{n['d']} ngày làm việc** "
                     f"(điểm d cùng khoản).")
        elif re.search(r"\bsinh (?:thuong |mo )?(?:mot|1) (?:con|be)\b", q) and not twins and not (second_policy and is_second and prior_alive == 1):
            guide += (f"Đối với một con theo chế độ thông thường, nếu con sinh dưới 32 tuần tuổi hoặc vợ phải phẫu thuật, "
                      f"người cha được nghỉ **{n['b']} ngày làm việc**. Nếu sinh thường và con từ đủ 32 tuần tuổi, "
                      f"người cha được nghỉ **{n['a']} ngày làm việc** (điểm a, b khoản 2 Điều {article}).")
        else:
            guide += f"Các trường hợp phải đối chiếu riêng theo khoản 2 Điều {article}:\n\n"
            guide += "\n".join(f"- **Điểm {p}:** {body}" for p, body in points.items())
        if condition_note:
            guide += "\n\n" + condition_note
        if old_window or father_window:
            guide += "\n\n" + (old_window or father_window)
    if eligibility_question:
        guide += "\n\n" + eligibility_question
    return BirthLeaveAssessment(topic=LookupTopic(topic.key, "", provisions, guide,
                                                 applicability_query=query, exact_chunk_ids=exact_ids),
                               clarification=eligibility_question)
