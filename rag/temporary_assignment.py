"""Explain when a temporary assignment is allowed and read its limits from Article 29."""
from __future__ import annotations

import re
from dataclasses import replace

from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.statutory_lookup import LABOR, LookupTopic, complete_topic_context


def _clause_explanation(number: int, source: str, *, wage_floor: bool = False) -> str:
    if number == 1:
        limit = re.search(r"không được quá (\d+) ngày làm việc cộng dồn trong (\d+) năm", source)
        if limit and "đồng ý bằng văn bản" in source:
            return (f"Khi chưa có sự đồng ý bằng văn bản của người lao động, công ty chỉ được tạm giao công việc khác "
                    f"tối đa **{int(limit[1])} ngày làm việc cộng dồn trong {int(limit[2])} năm**. "
                    "Công ty phải cộng số ngày của tất cả các đợt điều chuyển trong năm. Muốn vượt mốc đó, "
                    "công ty phải có sự đồng ý bằng văn bản của người lao động (khoản 1 Điều 29 Bộ luật Lao động).")
    elif number == 2:
        days = re.search(r"biết trước ít nhất (\d+) ngày làm việc", source)
        if days and "sức khỏe, giới tính" in source:
            return (f"Công ty phải báo trước ít nhất {int(days[1])} ngày làm việc, nói rõ thời gian làm công việc mới "
                    "và chọn công việc phù hợp với sức khỏe, giới tính của người lao động (khoản 2 Điều 29 Bộ luật Lao động).")
    elif number == 3:
        days = re.search(r"thời hạn (\d+) ngày làm việc", source)
        percent = re.search(r"ít nhất phải bằng (\d+)%", source)
        if days and percent and "không thấp hơn mức lương tối thiểu" in source:
            if wage_floor:
                return (f"Nếu công ty tạm chuyển bạn làm công việc khác và công việc mới trả lương thấp hơn, sau "
                        f"{int(days[1])} ngày làm việc được giữ nguyên lương cũ, công ty phải trả cho bạn **ít nhất "
                        f"{percent[1]}% lương của công việc cũ**. Mức trả này đồng thời **không được thấp hơn mức lương "
                        "tối thiểu**. Nếu tính theo tỷ lệ trên vẫn thấp hơn lương tối thiểu, công ty phải trả ít nhất "
                        "bằng mức lương tối thiểu (khoản 3 Điều 29 Bộ luật Lao động).")
            return ("Khi công ty tạm chuyển bạn làm công việc khác với công việc ghi trong hợp đồng, bạn hưởng lương theo công việc mới. "
                    "Nếu lương mới thấp hơn, công ty phải giữ nguyên lương cũ "
                    f"trong {int(days[1])} ngày làm việc. Sau đó, lương mới phải đạt ít nhất {percent[1]}% lương cũ "
                    "và không thấp hơn mức lương tối thiểu (khoản 3 Điều 29 Bộ luật Lao động).")
    return ""


def temporary_assignment_topic(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    transfer = re.search(r"tam (?:thoi )?(?:chuyen|dieu|bo tri|giao)|dieu chuyen|chuyen .{0,36}lam (?:cong )?viec khac", text)
    different_job = re.search(r"(?:cong viec|viec|vi tri|cong doan) (?:khac|moi)|khac (?:voi |so voi )?(?:hop dong|hdld)", text)
    # A question about retaining prior pay can omit the assignment itself. Answer conditionally.
    new_pay = re.search(r"luong (?:(?:cua|theo) )?(?:cong viec|vi tri|viec) moi|luong moi", text)
    old_pay = re.search(r"luong (?:(?:cua|theo) )?(?:(?:cong viec|vi tri|viec) )?cu", text)
    retention = new_pay and old_pay and re.search(r"giu nguyen|bao luu", text)
    if (transfer or different_job) and "ngung viec" in text:
        refused = re.search(r"khong (?:chap thuan|dong y)|tu choi", text)
        over_limit = re.search(r"(?:qua|vuot|hon) 60 ngay", text)
        if (refused and over_limit and "luong" in text
                and not re.search(r"boi thuong|nghi viec|sa thai|xu phat|bao hiem|tinh tien|trieu dong", text)):
            return LookupTopic("stoppage_after_reassignment", "", (),
                "1. **Công ty phải trả lương ngừng việc.** Nếu bạn phải ngừng việc vì không đồng ý làm công việc "
                "khác quá 60 ngày làm việc cộng dồn trong một năm, khoản 4 Điều 29 dẫn chiếu đến Điều 99 Bộ luật "
                "Lao động. Phần điều chuyển vượt mốc 60 ngày cần có sự đồng ý bằng văn bản của bạn (khoản 1 Điều 29)."
                "\n\n2. **Mức trả phụ thuộc vào nguyên nhân ngừng việc.** Nếu do lỗi của công ty, bạn được trả đủ lương "
                "theo hợp đồng. Nếu do lỗi của một người lao động, người có lỗi không hưởng lương, còn những người "
                "khác trong cùng đơn vị phải ngừng việc hưởng mức hai bên thỏa thuận, ít nhất bằng lương tối thiểu. "
                "Việc bạn từ chối phần điều chuyển vượt giới hạn chưa đủ để kết luận bạn có lỗi."
                "\n\n3. Nếu nguyên nhân thuộc khoản 3 Điều 99, chẳng hạn thiên tai hoặc lý do kinh tế, hai bên thỏa "
                "thuận mức lương ngừng việc. Khi ngừng đến 14 ngày làm việc, mức thỏa thuận ít nhất bằng lương tối "
                "thiểu. Khi ngừng lâu hơn, mức tối thiểu này được bảo đảm cho 14 ngày làm việc đầu tiên.",
                applicability_query=query, exact_chunk_ids=(f"{LABOR}#d29-k1", f"{LABOR}#d29-k4",
                    f"{LABOR}#d99-k1", f"{LABOR}#d99-k2", f"{LABOR}#d99-k3"),
                required_clause_points=((f"{LABOR}#d99-k3", "ab"),))
        return None
    if not (transfer and (different_job or old_pay) or retention):
        return None
    if re.search(r"nghi viec|ngung viec|cham dut|boi thuong|bao hiem|nghi phep|thai san|thu viec|"
                 r"khieu nai|xu phat|sa thai|vinh vien|lau dai|chi nhanh|doi dia diem|mang thai|chua thanh nien|"
                 r"cong ty moi|chu moi|chuyen cong ty|phu luc|ky (?:hdld|hop dong) moi|"
                 r"\d+ (?:trieu|dong)|tinh (?:tong|so ngay con|thanh tien)|con (?:duoc |lai )?(?:bao nhieu|may) ngay", text):
        return None
    notice = re.search(r"bao truoc|bao .{0,24}biet truoc|thong bao|suc khoe|gioi tinh", text)
    wage = re.search(r"tien luong|\bluong\b|bao nhieu phan tram", text)
    annual_total = re.search(r"\btong (?:cong|so|thoi gian) (?:la )?(\d{1,3}) ngay lam viec "
                             r"(?:cong don )?trong (?:mot |1 |01 |cung (?:mot )?)?nam\b", text)
    time_limit = annual_total or re.search(r"tong thoi gian|cong don|dong y bang van ban|gioi han|toi da|(?:qua|vuot) \d+ ngay|"
                           r"bao lau|may ngay|bao nhieu ngay", text)
    # 'Bao lau' may qualify the notice period or the time for keeping prior pay.
    numbers = [n for n, asked in ((2, notice), (3, wage)) if asked]
    if time_limit and (not numbers or re.search(r"dong y bang van ban|gioi han dieu chuyen|tong thoi gian dieu chuyen", text)):
        numbers.append(1)
    if numbers:
        ids = tuple(f"{LABOR}#d29-k{n}" for n in numbers)
        topic = LookupTopic("temporary_assignment_conditions", "", (), "", exact_chunk_ids=ids, applicability_query=query)
        context = complete_topic_context(builder, topic, query)
        if not context:
            return None
        sources = {b.chunk_id: b.content for b in context.evidence_blocks}
        wage_floor = bool(re.search(r"ty le|phan tram|thap nhat|luong toi thieu|it nhat.*luong cu", text))
        details = [_clause_explanation(n, sources.get(cid, ""), wage_floor=wage_floor)
                   for n, cid in zip(numbers, ids, strict=True)]
        if not all(details):
            return None
        if annual_total and numbers == [1]:
            ceiling = re.search(r"không được quá (\d+) ngày làm việc cộng dồn", sources[ids[0]])
            if not ceiling:
                return None
            total, limit = int(annual_total[1]), int(ceiling[1])
            if total > limit:
                verdict = (f"**Công ty cần người lao động đồng ý bằng văn bản cho {total - limit} ngày vượt giới hạn** "
                           f"({total} − {limit} = {total - limit} ngày làm việc).")
            else:
                verdict = (f"**Tổng {total} ngày làm việc chưa vượt mốc {limit} ngày trong năm**, nên riêng điều kiện "
                           "đồng ý bằng văn bản đối với phần vượt mốc này chưa phát sinh.")
            details[0] = verdict + "\n\n" + details[0]
        guide = details[0] if len(details) == 1 else "\n\n".join(f"{i}. {detail}" for i, detail in enumerate(details, 1))
        return replace(topic, guide=guide)
    emergency = re.search(r"thien tai|hoa hoan|dich benh nguy hiem|su co (?:dien|nuoc)|"
                          r"(?:phong ngua|ngan ngua|khac phuc) (?:tai nan lao dong|benh nghe nghiep)", text)
    business = re.search(r"nhu cau (?:san xuat|kinh doanh)|don hang|thieu don|noi quy", text)
    all_grounds = re.search(r"truong hop nao|ly do nao|khi nao duoc|can cu nao", text)
    if not (emergency or business or all_grounds):
        return None

    if business and not emergency and re.search(r"quy dinh noi bo|trong noi quy|noi quy (?:phai|can|co phai)", text):
        return LookupTopic("temporary_assignment_work_rules", "", (),
            "Công ty phải ghi **cụ thể trong nội quy lao động** những trường hợp do nhu cầu sản xuất, kinh doanh "
            "mà công ty được tạm chuyển người lao động sang làm công việc khác. Khi áp dụng, công ty phải "
            "đối chiếu tình huống thực tế với các trường hợp đã ghi. Chỉ nêu chung là “do nhu cầu sản xuất, "
            "kinh doanh” chưa đáp ứng yêu cầu tại khoản 1 Điều 29 Bộ luật Lao động.",
            applicability_query=query, exact_chunk_ids=(f"{LABOR}#d29-k1",))

    ids = tuple(f"{LABOR}#d29-k{i}" for i in (1, 2, 3))
    topic = LookupTopic("temporary_assignment_grounds", "", (), "", exact_chunk_ids=ids, applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    clauses = {block.chunk_id: block.content for block in context.evidence_blocks}
    grounds = clauses.get(ids[0], "")
    limit, notice_rule, wage_rule = (_clause_explanation(i, clauses.get(cid, "")) for i, cid in enumerate(ids, 1))
    if not (limit and notice_rule and wage_rule):
        return None

    causes = re.search(r"Khi gặp khó khăn đột xuất do (.+?) hoặc do nhu cầu sản xuất, kinh doanh", grounds)
    if not causes:
        return None
    if emergency and not (business or all_grounds):
        named = next((cause for cause in re.split(r", | hoặc ", causes[1]) if emergency[0] == fold_vietnamese(cause)), "")
        if named:
            opening = (f"Nếu **{named}** gây khó khăn đột xuất, công ty có thể tạm thời chuyển bạn sang làm "
                       "công việc khác theo khoản 1 Điều 29 Bộ luật Lao động.")
        else:
            opening = ("Công ty có thể tạm điều chuyển khi gặp khó khăn đột xuất thuộc các trường hợp tại "
                       f"khoản 1 Điều 29 Bộ luật Lao động, gồm {causes[1]}.")
    elif business and not (emergency or all_grounds):
        opening = ("Công ty chỉ được viện dẫn nhu cầu sản xuất, kinh doanh để tạm giao công việc khác "
                   "khi trường hợp cụ thể đã được quy định trong nội quy lao động (khoản 1 Điều 29). "
                   "Một thông báo có thêm đơn hàng hoặc thiếu việc, tự nó, chưa đủ để xác định điều chuyển hợp lệ.")
    else:
        opening = (f"Theo khoản 1 Điều 29, công ty có thể tạm giao công việc khác khi gặp khó khăn đột xuất do "
                   f"{causes[1]}. Nếu lý do là nhu cầu sản xuất, kinh doanh, trường hợp cụ thể phải được quy định trong nội quy lao động.")
    guide = (f"1. **Căn cứ điều chuyển.** {opening} {limit}\n\n2. **Thông báo và công việc mới.** {notice_rule}"
             f"\n\n3. **Tiền lương.** {wage_rule}")
    return replace(topic, guide=guide)
