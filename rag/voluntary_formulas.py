"""Read reviewed symbolic BHXH formulas without asking a model to rewrite algebra.

This handles explicit formula lookups only, not eligibility or monetary awards.
The entire cited clause, dates and reviewed equation must still be available.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from ingestion.voluntary_formula_source import FORMULAS, restore_equation
from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.legal_time import query_event_time
from rag.statutory_lookup import LookupTopic, complete_topic_context

READINGS = {
    "ND_159_2025#d6-k2": "Mỗi số hạng có tử số TNi × 22%, chia cho (1 + r)^(i - 1). Số mũ là i - 1; i chạy từ 1 đến n × 12. Đây là chiết khấu khi đóng trước, khác với lãi gộp khi đóng cho thời gian còn thiếu.",
    "ND_159_2025#d7-k2": "Mỗi số hạng là (TNi × 22%) nhân với (1 + r)^i. Số mũ là i, không phải i - 1; tổng chạy từ i = 1 đến t. Đây là công thức lãi gộp cho thời gian còn thiếu.",
    "ND_159_2025#d8-k3": "Khoản hỗ trợ M nằm ngoài tổng: tính tổng các số hạng chiết khấu trước, rồi trừ M một lần. Không trừ M ở từng số hạng. Chỉ số i chạy từ n × 12 - m + 1 đến n × 12, giữ chỉ số của phương thức đóng trước, không bắt đầu lại từ 1. Mẫu số của mỗi số hạng là (1 + r)^(i - 1).",
    "ND_159_2025#d10-k2": "Tử số là chỉ số giá tiêu dùng bình quân năm liền kề trước năm hưởng; mẫu số là chỉ số giá tiêu dùng bình quân năm t. Cả hai cùng lấy gốc so sánh bình quân năm 2008. Phải giữ quy tắc làm tròn và giới hạn hệ số trong điều khoản bên dưới.",
    "ND_159_2025#d11-k4": "Cộng hai phần ở tử số trước khi chia: mức bình quân tiền lương bắt buộc nhân số tháng bắt buộc, cộng tổng các mức thu nhập tự nguyện. Mẫu số là tổng số tháng của cả hai loại. Không lấy trung bình cộng đơn giản của hai mức bình quân; phải đọc cả quy định điều chỉnh tiền lương và thu nhập bên dưới.",
    "ND_159_2025#d14-k3": "Toàn bộ tích Mbq × 2 × N được chia cho TChtxh. Ttt là thời gian hưởng tính theo tháng; phải áp dụng đúng quy tắc làm tròn N và Ttt được nêu trong điều khoản.",
    "ND_159_2025#d14-k5": "Lấy chênh lệch Tdt - Ttt trước, rồi nhân toàn bộ chênh lệch với TChtxh. Không viết thành Tdt - (Ttt × TChtxh).",
    "ND_159_2025#d14-k8": "TCtt bằng TChtxh cộng phần bổ sung: toàn bộ (Ttt - Tdt) × TChtxh chia cho Tdt. Mẫu số là Tdt, không phải Ttt; khoản TChtxh đầu tiên nằm ngoài phân số.",
}


@dataclass(frozen=True)
class FormulaReading:
    topic: LookupTopic | None = None
    clarification: str = ""


def formula_identity(query: str) -> str | None:
    q = fold_vietnamese(query)
    if not re.search(r"\b159\s+2025\b", q):
        return None
    if not re.search(r"cong thuc|bieu thuc|so mu|so hang|tu so|mau so", q):
        return None
    intent = re.sub(r"(?:chua|khong)\s+(?:yeu cau\s+)?tinh\s+(?:ra tien|so tien cu the|tien)", "", q)
    if re.search(r"khieu nai|khoi kien|xu phat|ho so|thu tuc|co duoc huong|du dieu kien|"
                 r"tinh (?:giup|ho)|tinh ra tien|bao nhieu dong|bao nhieu trieu", intent):
        return None
    articles = set(re.findall(r"\bdieu\s+(\d+)\b", q))
    clauses = set(re.findall(r"\bkhoan\s+(\d+)\b", q))
    if len(articles) != 1 or len(clauses) > 1:
        return None
    matches = [cid for cid in FORMULAS if cid.split('#d')[1].split('-k')[0] in articles
               and (not clauses or cid.rsplit('-k', 1)[1] in clauses)]
    return matches[0] if len(matches) == 1 else None


def voluntary_formula_reading(query: str, builder: ContextBuilder) -> FormulaReading | None:
    q = fold_vietnamese(query)
    if (re.search(r"muc binh quan thu nhap|binh quan thu nhap (?:thang|lam can cu)", q)
            and "tu nguyen" in q and re.search(r"dieu kien|du nam", q) and "luong huu" in q
            and re.search(r"quyet dinh|thay the|dong nghia|dong thoi xac dinh", q)
            and not re.search(r"thu tuc|ho so|bat buoc|dua tren ca hai|truoc ngay|so tien cu the", q)):
        from rag.statutory_lookup import INSURANCE
        topic = LookupTopic("voluntary_pension_basis_and_eligibility", "", (), "", applicability_query=query,
                            exact_chunk_ids=(f"{INSURANCE}#d98", f"{INSURANCE}#d104-k1",
                                             f"{INSURANCE}#d104-k2", "ND_159_2025#d10-k1"))
        context = complete_topic_context(builder, topic, query)
        if not context:
            return None
        rule = next((b.content for b in context.evidence_blocks if b.chunk_id == f"{INSURANCE}#d98"), "")
        minimum = re.search(r"(?:từ đủ|từ) (\d+) năm", rule)
        if not minimum:
            return None
        from dataclasses import replace
        return FormulaReading(topic=replace(topic, guide=(
            f"**Không.** Với BHXH tự nguyện, người tham gia phải đủ tuổi nghỉ hưu thông thường và có ít nhất "
            f"**{int(minimum[1])} năm đóng BHXH** mới đủ điều kiện hưởng lương hưu theo Điều 98 Luật Bảo hiểm xã hội. "
            "Để xét cho một người cụ thể, cần đối chiếu tuổi và quá trình đóng của người đó.\n\n"
            "Điều 104 quy định cách xác định mức bình quân thu nhập từ toàn bộ thời gian đóng BHXH tự nguyện. "
            "Khoản 1 Điều 10 Nghị định 159/2025/NĐ-CP hướng dẫn điều chỉnh thu nhập từng năm bằng hệ số tương ứng. "
            "Mức bình quân này là căn cứ tính tiền hưởng.")))
    cid = formula_identity(query)
    if cid is None:
        return None
    event = query_event_time(query)
    if event.error:
        return FormulaReading(clarification=event.error)
    if event.start < date(2025, 7, 1):
        return FormulaReading(clarification="Cần đối chiếu công thức có hiệu lực ở thời điểm trước 01/07/2025; không tự áp dụng Nghị định 159/2025/NĐ-CP cho giai đoạn cũ.")
    row = builder._get_chunk_by_id(cid)
    try:
        if row is None or row.get('doc_id') != 'ND_159_2025':
            raise ValueError("Missing source")
        text = row['content']
        if restore_equation(text, cid) != text:
            raise ValueError("Missing equation")
    except (KeyError, ValueError):
        return FormulaReading(clarification="Công thức hoặc nội dung điều khoản thiếu hay đã thay đổi so với bản đối chiếu; cần kiểm chứng lại nguồn trước khi giải thích.")
    equation = FORMULAS[cid][2]
    topic = LookupTopic("voluntary_formula_" + cid.split('#')[1], "", (),
        f"**Biểu thức theo điều khoản được hỏi:**\n\n`{equation}`\n\n{READINGS[cid]}\n\n"
        "Phần này giải thích biểu thức, chưa xác định số tiền hoặc kết luận đủ điều kiện hưởng cho một trường hợp cụ thể.",
        applicability_query=query, exact_chunk_ids=(cid,))
    if complete_topic_context(builder, topic, query) is None:
        return FormulaReading(clarification="Chưa có đầy đủ điều khoản áp dụng tại thời điểm được hỏi để giải thích công thức này.")
    return FormulaReading(topic=topic)
