"""Apply employment insurance membership conditions to the employee's stated circumstances."""
from __future__ import annotations

import re
from dataclasses import replace

from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.probation_facts import CONTRACT_PERIOD, is_contract_under_one_month
from rag.statutory_lookup import LookupTopic, _has_separate_requests, complete_topic_context

LAW = "LVL_74_2025"
DECREE = "ND_374_2025"
_MEMBERS = LAW + "#d31"
_PART_TIME = re.compile(r"khong tron thoi gian|ban thoi gian|part time")


def unemployment_membership(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if not re.search(r"\b(?:bhtn|bao hiem that nghiep)\b", q):
        return None
    if (not re.search(r"tham gia|phai dong|phai tiep tuc dong|co (?:tiep tuc )?(?:phai )?dong|thuoc dien", q)
            or _has_separate_requests(query)
            or re.search(r"tro cap that nghiep|thu tuc|ho so|muc dong|ty le|phan tram|xu phat|duoc giam|"
                         r"cham dong|truy dong|no dong|nghi khong|nghi viec|khong huong (?:tien )?luong|"
                         r"(?:bhxh|bao hiem xa hoi|bhyt) (?:va|cung)|(?:va|cung) (?:bhxh|bao hiem xa hoi|bhyt)\b", q)):
        return None
    if re.search(r"(?:nguoi|lao dong|cong dan) nuoc ngoai", q):
        return None
    excluded = re.search(r"dang (?:huong|linh|nhan) luong huu|du dieu kien huong luong huu|hop dong thu viec|giup viec gia dinh", q)
    part_time = _PART_TIME.search(q)
    other_name = re.search(r"cong tac vien|hop dong dich vu|ten goi khac", q)
    multiple = re.search(r"(?:dong thoi|cung luc).{0,38}nhieu (?:nhom|doi tuong)", q)
    if re.search(r"(?:khong|chua) (?:phai |duoc |dang )?(?:huong|linh|nhan|du dieu kien huong) luong huu|"
                 r"khong (?:phai |ky )?hop dong thu viec|thu viec.{1,30}(?:ghi|nam) trong hop dong lao dong", q):
        return None
    if excluded:
        term = excluded[0]
        label = ("đang làm việc theo hợp đồng thử việc riêng" if term == "hop dong thu viec"
                 else "làm công việc giúp việc gia đình" if term == "giup viec gia dinh"
                 else "đã đủ điều kiện hưởng lương hưu" if "dieu kien" in term else "đang hưởng lương hưu")
        text = f"Bạn **không thuộc diện tham gia bảo hiểm thất nghiệp** trong thời gian {label}, theo khoản 2 Điều 31 Luật Việc làm."
        ids = [_MEMBERS + "-k2"]
    elif multiple:
        ids = [_MEMBERS + "-k1-d"]
        text = ("Khi đồng thời thuộc nhiều nhóm tham gia BHTN, người lao động và người sử dụng lao động "
                "**tham gia BHTN cùng với việc tham gia BHXH bắt buộc**, theo đoạn cuối khoản 1 Điều 31 Luật Việc làm.")
    else:
        periods = list(CONTRACT_PERIOD.finditer(q))
        short = is_contract_under_one_month(q)
        indefinite = "khong xac dinh thoi han" in q
        if not (part_time or other_name or short or indefinite or len(periods) == 1):
            return None
        if len(periods) > 1 or short and periods:
            return None
        point = _MEMBERS + "-k1-a"
        rule = builder._get_chunk_by_id(point) or {}
        threshold = re.search(r"xác định thời hạn từ đủ (\d+) tháng trở lên", rule.get("content", ""))
        if not threshold:
            return None
        minimum = int(threshold[1])
        if short and minimum != 1:
            return None
        duration = int(periods[0][1]) * (12 if periods[0][2] == "nam" else 1) if periods else None
        if duration is not None and not 1 <= duration <= 36:
            return None
        ids = [point, _MEMBERS + "-k2"]
        term_rule = (f"hợp đồng lao động không xác định thời hạn hoặc hợp đồng xác định thời hạn từ đủ "
                     f"{minimum} tháng trở lên")
        wage_condition = "lương tháng bằng hoặc cao hơn mức lương thấp nhất làm căn cứ đóng BHXH bắt buộc"
        exception = ("Khoản 2 Điều 31 loại trừ người đang hưởng lương hưu, trợ cấp BHXH hoặc trợ cấp hằng tháng "
                     "theo quy định của Chính phủ, người đủ điều kiện hưởng lương hưu, người đang làm theo "
                     "hợp đồng thử việc và người giúp việc gia đình.")
        if short or duration is not None and duration < minimum:
            text = (f"Hợp đồng của bạn **chưa đạt ngưỡng {minimum} tháng** để phải tham gia BHTN "
                    "theo điểm a khoản 1 Điều 31 Luật Việc làm.")
        else:
            ids.insert(1, _MEMBERS + "-k1-b")
            if other_name:
                text = ("Với thỏa thuận mang tên cộng tác viên hay dịch vụ, bạn cần xét công việc thực tế. "
                        "Điểm a khoản 1 Điều 31 Luật Việc làm áp dụng nếu bạn được trả công, trả lương, chịu "
                        "sự quản lý, điều hành, giám sát của một bên và thỏa thuận của bạn thuộc nhóm " + term_rule + ".")
            elif part_time:
                text = ("Khi làm việc không trọn thời gian, bạn phải đáp ứng cả hai điều kiện để tham gia BHTN. "
                        f"Bạn làm việc theo {term_rule} và có {wage_condition} "
                        "(điểm a và b khoản 1 Điều 31 Luật Việc làm).")
            else:
                label = f"{duration} tháng" if duration is not None else "không xác định thời hạn"
                text = (f"Với hợp đồng lao động {label}, bạn đã đáp ứng **điều kiện về thời hạn**. "
                        f"Điểm a khoản 1 Điều 31 Luật Việc làm áp dụng cho {term_rule}. "
                        "Nếu bạn làm việc trọn thời gian và không thuộc trường hợp loại trừ, bạn thuộc diện tham gia BHTN.")
            if other_name or not part_time:
                text += (f"\n\nNếu bạn làm việc không trọn thời gian, bạn chỉ thuộc diện tham gia khi có {wage_condition} "
                         "(điểm b khoản 1 Điều 31).")
            text += "\n\n" + exception
    topic = LookupTopic("unemployment_membership", "", (), "", applicability_query=query, exact_chunk_ids=tuple(ids))
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    return replace(topic, guide=text)


def contribution_basis(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Compare a monthly contribution wage with the regional ceiling, not the gross income."""
    from rag.calculation_inputs import parse_minimum_wage_region
    from rag.output_validator import extract_monetary_amounts_vnd
    q = fold_vietnamese(query)
    if (not re.search(r"bhtn|bao hiem that nghiep", q) or not re.search(r"can cu dong|muc tran|tran dong", q)
            or not re.search(r"tien luong|luong thang|muc luong", q)
            or re.search(r"tro cap|ngung viec|ban thoi gian|khong tron thoi gian|nha nuoc|cong chuc|vien chuc|"
                         r"dong bu|truy dong|lam them|lam dem|tien thuong|tro cap|ti le|ty le|phan tram", q)
            or _has_separate_requests(query)):
        return None
    ids = (LAW + "#d34-k1-b", LAW + "#d34-k2", "ND_293_2025#d3-k1")
    topic = LookupTopic("unemployment_contribution_base", "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rules = {b.chunk_id: b.content for b in context.evidence_blocks}
    times = re.search(r"cao nhất bằng (\d+) lần mức lương tối thiểu tháng theo vùng", rules[ids[1]])
    if not times or "thường xuyên, ổn định" not in rules[ids[0]]:
        return None
    limits = {region: int(wage.replace(".", "")) * int(times[1]) for region, wage in re.findall(
        r"\| Vùng (I{1,3}|IV) \| ([\d.]+) \|", rules[ids[2]])}
    amounts = extract_monetary_amounts_vnd(query)
    if set(limits) != {"I", "II", "III", "IV"} or len(amounts) != 1:
        return None
    salary = next(iter(amounts))
    region = parse_minimum_wage_region(query)
    def vnd(value: int) -> str:
        return f"{value:,}".replace(",", ".") + " đồng"
    label = vnd(salary)
    if region:
        result = f"Nếu toàn bộ {label} là lương thuộc căn cứ đóng, mức dùng để đóng tại vùng {region} là **{vnd(min(salary, limits[region]))}**."
    elif salary <= min(limits.values()):
        result = (f"**Có thể tính đủ {label}**, nếu toàn bộ khoản này là lương thuộc căn cứ đóng. "
                  f"Số tiền này thấp hơn hoặc bằng trần của cả bốn vùng. Trần thấp nhất là {vnd(min(limits.values()))} mỗi tháng.")
    else:
        result = (f"Với mức {label}, số tiền dùng để đóng còn phụ thuộc vào vùng và các khoản cấu thành tiền lương. "
                  + "Trần mỗi tháng là " + ", ".join(f"{vnd(v)} ở vùng {k}" for k, v in limits.items()) + ".")
    rule = (f"Khoản 2 Điều 34 Luật Việc làm giới hạn căn cứ đóng BHTN ở **{times[1]} lần lương tối thiểu tháng của vùng**. "
            "Mức lương tối thiểu từng vùng nằm tại khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP.")
    components = ("Với người hưởng lương do doanh nghiệp quyết định, điểm b khoản 1 Điều 34 tính lương công việc hoặc chức danh, "
                  "phụ cấp lương và các khoản bổ sung được thỏa thuận trả thường xuyên, ổn định mỗi kỳ lương.")
    return replace(topic, guide=f"{result}\n\n{rule}\n\n{components}")


def contribution_rule(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if not re.search(r"bhtn|bao hiem that nghiep", q) or "dong" not in q or _has_separate_requests(query):
        return None
    if re.search(r"tro cap that nghiep|ho so|thu tuc|phat|bac luong|bhyt|dong bhxh|truoc nam|truoc ngay", q):
        return None
    if ("khuyet tat" in q and re.search(r"tuyen (?:dung )?moi|moi (?:tuyen|nhan)", q)
            and re.search(r"giam|ho tro|mien", q) and re.search(r"doanh nghiep|nguoi su dung|cong ty", q)):
        ids = (DECREE + "#d5-k1", DECREE + "#d5-k2")
        kind = "reduction"
    elif re.search(r"(?:khong (?:huong |co )?(?:tien )?luong)", q) and re.search(r"ngay lam viec", q):
        ids = (LAW + "#d33-k4",)
        kind = "unpaid"
    elif re.search(r"ty le|ti le|phan tram|muc dong", q) and not re.search(r"giam|khuyet tat|mien|luong huu|thu viec|toi da|muc tran", q):
        ids = (DECREE + "#d4-k1", DECREE + "#d4-k2")
        kind = "rates"
    else:
        return None
    topic = LookupTopic("unemployment_contribution_" + kind, "", (), "", applicability_query=query, exact_chunk_ids=ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    rules = {b.chunk_id: " ".join(b.content.split()) for b in context.evidence_blocks}
    first = rules[ids[0]]
    if kind == "unpaid":
        bound = re.search(r"từ (\d+) ngày làm việc trở lên trong tháng", first)
        if not bound or "không phải đóng" not in first:
            return None
        guide = (f"Nếu bạn không hưởng tiền lương **từ {bound[1]} ngày làm việc trở lên trong một tháng**, "
                 "bạn **không phải đóng BHTN của tháng đó**, theo khoản 4 Điều 33 Luật Việc làm.")
    elif kind == "reduction":
        amounts = re.search(r"từ (\d+%) xuống (\d+%)", first)
        duration = re.search(r"không quá (\d+) tháng đầu", first)
        if not amounts or not duration or "giấy xác nhận khuyết tật" not in rules[DECREE + "#d5-k2"]:
            return None
        guide = (f"**Có.** Doanh nghiệp được giảm phần BHTN của mình từ **{amounts[1]} xuống {amounts[2]}** cho người "
                 f"khuyết tật được tuyển mới. Doanh nghiệp hưởng mức giảm trong thời gian người đó làm việc, tối đa "
                 f"**{duration[1]} tháng đầu** kể từ khi tuyển. Để được giảm, doanh nghiệp đăng ký với cơ quan BHXH "
                 "và gửi bản sao giấy xác nhận khuyết tật theo khoản 1, 2 Điều 5 Nghị định 374/2025/NĐ-CP.")
    else:
        employee = re.search(r"đóng bằng (\d+%) tiền lương tháng", first)
        employer = re.search(r"đóng bằng (\d+%) quỹ tiền lương tháng", rules[DECREE + "#d4-k2"])
        if not employee or not employer:
            return None
        guide = (f"1. **Người lao động** đóng BHTN bằng **{employee[1]} tiền lương tháng**.\n\n"
                 f"2. **Người sử dụng lao động** đóng bằng **{employer[1]} quỹ tiền lương tháng** của những "
                 "người lao động đang tham gia BHTN.\n\nHai mức đóng này được quy định tại khoản 1 và khoản 2 "
                 "Điều 4 Nghị định 374/2025/NĐ-CP.")
    return replace(topic, guide=guide)
