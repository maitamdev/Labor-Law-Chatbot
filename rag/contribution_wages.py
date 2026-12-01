"""Resolve the wage base for compulsory insurance by pay regime and type of payment."""
from __future__ import annotations

import re

from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.evidence_mapper import same_document_point_references
from rag.query_processor import employer_secondment
from rag.statutory_lookup import INSURANCE, LookupTopic


def contribution_rate_and_period(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Follow the statutory subject reference, then read each requested term from its own point."""
    q = fold_vietnamese(query)
    if (not re.search(r"\b(?:bhxh|bao hiem xa hoi)\b", q)
            or re.search(r"tu nguyen|bao hiem y te|bhyt|bhtn|luong huu|muc huong|nghi phep|"
                         r"truy thu|xu phat|khieu nai|cham dut|\d+ (?:trieu|nghin|dong)|"
                         r"khong phai (?:la )?(?:chu ho|nguoi quan ly)|khong (?:di )?lam viec o nuoc ngoai", q)):
        return None
    rate = re.search(r"ty le|phan tram|muc dong(?: la| hang thang| duoc tinh| bao nhieu)|dong bao nhieu %", q)
    employer = re.search(r"doanh nghiep|cong ty|nguoi su dung lao dong|nsdld", q)
    deadline = re.search(r"han (?:cuoi|chot|dong|nop)|thoi han", q) or re.search(r"(?:dong|nop).{0,20}cham nhat", q)
    if (deadline and employer and not rate
            and not re.search(r"chu ho|quan ly|tam dung|truy linh|cham dong|tron dong|bao lau duoc huong|duoc mien|"
                              r"thoi han hop dong|hop dong (?:xac dinh |co )?thoi han|giai quyet|nop ho so", q)):
        monthly = "hang thang" in q or "moi thang" in q
        multiple = re.search(r"(?:0?[36]|ba|sau) thang|chu ky|theo quy", q)
        points = ("a",) if monthly and not multiple else ("b",) if multiple and not monthly else ("a", "b")
        sentences = []
        ids = []
        for part in points:
            cid = f"{INSURANCE}#d34-k4-{part}"
            body = (builder._get_chunk_by_id(cid) or {}).get("content", "")
            terms = re.fullmatch(r"[ab]\) (.+?) đối với phương thức đóng (.+?)[;.]", body.strip(), re.I)
            if not terms:
                return None
            due, frequency = terms.groups()
            sentences.append(f"Khi đóng BHXH {frequency}, doanh nghiệp phải hoàn thành khoản đóng chậm nhất vào "
                             f"**{due.lower()}** (điểm {part} khoản 4 Điều 34 Luật Bảo hiểm xã hội).")
            ids.append(cid)
        guide = sentences[0] if len(sentences) == 1 else "\n\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1))
        return LookupTopic("bhxh_employer_contribution_deadline", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))
    period = re.search(r"ky dong|chu ky|phuong thuc|dong truoc|dong (?:moi |theo )?(?:quy|\d+ thang)|"
                       r"(?:bao lau|may thang) (?:dong )?(?:mot|1) lan|han (?:cuoi|dong)|cham nhat", q)
    if not (rate or period):
        return None
    parties = []
    if (re.search(r"(?:di )?lam viec (?:o |tai )?nuoc ngoai|xuat khau lao dong", q)
            and re.search(r"theo hop dong|theo hdld|xuat khau lao dong", q)
            and not employer_secondment(q)):
        parties.append(("g", "Người Việt Nam đi làm việc ở nước ngoài theo hợp đồng thuộc diện BHXH bắt buộc"))
    if "chu ho kinh doanh" in q:
        parties.append(("m", "Chủ hộ kinh doanh thuộc diện BHXH bắt buộc"))
    if (re.search(r"quan ly doanh nghiep|kiem soat vien|giam doc|thanh vien hoi dong quan tri", q)
            and re.search(r"khong (?:huong|nhan) (?:tien )?luong", q)):
        parties.append(("n", "Người quản lý doanh nghiệp thuộc diện BHXH bắt buộc và không hưởng lương"))
    if (re.search(r"vo|chong", q) and "co quan dai dien" in q and "sinh hoat phi" in q
            and re.search(r"khong (?:huong|nhan) luong tu ngan sach", q)):
        parties.append(("h", "Vợ hoặc chồng thuộc diện tham gia theo điểm h khoản 1 Điều 2"))
    if len(parties) != 1:
        return None
    point, label = parties[0]
    subject_id = f"{INSURANCE}#d2-k1-{point}"
    clauses = (builder._corpus_cache or {}).get("by_article", {}).get((INSURANCE, "33"), ())
    parents = [c for c in clauses if not c.get("point") and c["content"].rstrip().endswith(":")
               and subject_id in same_document_point_references(c["content"], INSURANCE)]
    if len(parents) != 1:
        return None
    parent = parents[0]
    clause = parent["clause_number"]
    sources = [subject_id]
    paragraphs = []
    if rate:
        cid = parent["chunk_id"] + "-a"
        body = (builder._get_chunk_by_id(cid) or {}).get("content", "")
        funds = re.findall(r"(\d+)\s*%\s+tiền lương làm căn cứ đóng bảo hiểm xã hội bắt buộc vào quỹ ([^,;.]+)", body, re.I)
        if not funds:
            return None
        total = sum(int(value) for value, _ in funds)
        detail = " và ".join(f"{value}% vào quỹ {fund.strip()}" for value, fund in funds)
        if len(funds) == 1:
            line = f"{label} đóng **{total}% tiền lương làm căn cứ đóng BHXH** mỗi tháng vào quỹ {funds[0][1].strip()}."
        else:
            line = f"{label} đóng tổng cộng **{total}% tiền lương làm căn cứ đóng BHXH** mỗi tháng, gồm {detail}."
        paragraphs.append(line + f" Mức này quy định tại điểm a khoản {clause} Điều 33 Luật Bảo hiểm xã hội.")
        sources.append(cid)
    if period:
        cid = parent["chunk_id"] + "-b"
        body = (builder._get_chunk_by_id(cid) or {}).get("content", "")
        schedule = re.search(r"theo phương thức đóng (.+?);\s*thời hạn đóng chậm nhất là ([^.]+)", " ".join(body.split()), re.I)
        if not schedule:
            return None
        periods, deadline = schedule.groups()
        periods = periods.replace("khoảng thời gian của hợp đồng người lao động Việt Nam đi làm việc ở nước ngoài", "toàn bộ thời gian của hợp đồng")
        paragraphs.append(f"{'Bạn' if rate else label} có thể đóng **{periods}**. Hạn đóng là {deadline} "
                          f"(điểm b khoản {clause} Điều 33 Luật Bảo hiểm xã hội).")
        sources.append(cid)
    guide = paragraphs[0] if len(paragraphs) == 1 else "\n\n".join(f"{i}. {p}" for i, p in enumerate(paragraphs, 1))
    return LookupTopic("bhxh_contribution_terms", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(sources))


def contribution_wage_topic(query: str) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if not re.search(r"\b(?:bhxh|bao hiem xa hoi)\b", q) or not re.search(
        r"(?:tien |muc )?luong (?:thang )?(?:lam (?:can cu|co so) |tinh )?dong|"
        r"(?:can cu|co so) dong|lua chon (?:lai )?(?:muc |tien )?luong", q
    ):
        return None
    if re.search(r"\b(?:tu nguyen|om dau|huu tri|luong huu|thai san|tro cap|tu tuat|truy thu|"
                 r"xu phat|khieu nai|ky luat|luong toi thieu vung|bao hiem that nghiep|bhyt|bhtn|"
                 r"tien luong binh quan|binh quan tien luong|ty le dong|nam dong|ngung viec|"
                 r"nghi khong luong|thoi han dong|bao nhieu tien|nghi phep|phep nam|sa thai|cham dut|"
                 r"\d+(?: trieu| nghin| dong))\b", q):
        return None

    sources = []
    paragraphs = []
    clause = f"{INSURANCE}#d31-k1"
    decree = "ND_158_2025#d7"

    if re.search(r"nha nuoc quy dinh|ngach bac|quan ham", q):
        paragraphs.append("Với người hưởng lương theo chế độ do Nhà nước quy định, căn cứ đóng BHXH là tiền "
                          "lương tháng theo chức vụ, chức danh, ngạch, bậc hoặc cấp bậc quân hàm. Các khoản được "
                          "tính thêm gồm phụ cấp chức vụ, phụ cấp thâm niên vượt khung, phụ cấp thâm niên nghề "
                          "và hệ số chênh lệch bảo lưu lương, nếu có (điểm a khoản 1 Điều 31 Luật Bảo hiểm xã hội).")
        sources.append(clause + "-a")
    elif re.search(r"khong chuyen trach", q) and re.search(r"cap xa|thon|to dan pho", q):
        paragraphs.append("Người hoạt động không chuyên trách ở cấp xã, ở thôn hoặc tổ dân phố lấy **phụ cấp "
                          "hằng tháng** làm căn cứ đóng BHXH. Nếu phụ cấp thấp hơn mức tham chiếu tại thời điểm "
                          "đóng thì lấy mức tham chiếu (khoản 3 Điều 7 Nghị định 158/2025/NĐ-CP và điểm đ khoản 1 "
                          "Điều 31 Luật Bảo hiểm xã hội).")
        sources.extend((decree + "-k3", clause + "-đ"))
    elif re.search(r"(?:tra luong|thoa thuan luong|luong) theo (?:gio|ngay|tuan)", q):
        paragraphs.append("Đối với người làm việc không trọn thời gian thuộc điểm l khoản 1 Điều 2 Luật Bảo hiểm "
                          "xã hội, công ty quy tiền lương về tháng theo đơn vị đã thỏa thuận trong hợp đồng. "
                          "Lương giờ nhân với số giờ làm việc trong tháng, lương ngày nhân với số ngày làm việc "
                          "trong tháng, lương tuần nhân với số tuần làm việc trong tháng. Số giờ, ngày hoặc tuần "
                          "dùng để nhân là số đã thỏa thuận trong hợp đồng (khoản 2 Điều 7 Nghị định 158/2025/NĐ-CP).")
        sources.extend((decree + "-k2", f"{INSURANCE}#d2-k1-l"))
    elif re.search(r"ngoai te|ty gia", q):
        paragraphs.append("Nếu cả hợp đồng và tiền lương thực trả đều bằng ngoại tệ, công ty phải quy đổi sang "
                          "đồng Việt Nam để tính đóng BHXH. Công ty lấy bình quân tỷ giá mua vào theo hình thức "
                          "chuyển khoản do bốn ngân hàng thương mại có vốn Nhà nước công bố. Sáu tháng đầu năm "
                          "dùng tỷ giá cuối ngày 02/01, sáu tháng cuối năm dùng tỷ giá cuối ngày 01/07. Nếu mốc "
                          "đó trùng ngày lễ hoặc ngày nghỉ, dùng tỷ giá của ngày làm việc liền kề tiếp theo "
                          "(khoản 5 Điều 7 Nghị định 158/2025/NĐ-CP).")
        sources.append(decree + "-k5")
    elif re.search(r"(?:lua )?chon lai|dang ky lai|doi muc (?:tien |luong)", q):
        paragraphs.append("Người thuộc nhóm được lựa chọn tiền lương đóng BHXH tại các điểm g, h, m, n khoản 1 "
                          "Điều 2 có thể **chọn lại sau ít nhất 12 tháng đã đóng theo mức đã chọn**. Mức mới vẫn "
                          "phải nằm trong khoảng từ một đến 20 lần mức tham chiếu tại thời điểm đóng "
                          "(điểm d khoản 1 Điều 31 Luật Bảo hiểm xã hội).")
        sources.append(clause + "-d")
    else:
        regular = re.search(r"luong theo (?:cong viec|chuc danh)|(?:doanh nghiep|nguoi su dung lao dong) quyet dinh|"
                            r"(?:gom|bao gom|tinh) (?:cac |nhung )?khoan nao|thanh phan", q)
        supplements = re.search(r"bo sung|tra them|doanh so|nang suat|chat luong", q)
        allowances = "phu cap" in q and not (supplements and re.search(r"ngoai .{0,28}phu cap", q))
        if regular or allowances or supplements:
            if regular:
                paragraphs.append("Với chế độ lương do doanh nghiệp quyết định, **lương đóng BHXH có thể cao hơn "
                                  "lương theo chức danh**. Công ty tính mức lương theo công việc hoặc chức danh đã "
                                  "thỏa thuận trong hợp đồng, rồi cộng các khoản đủ điều kiện dưới đây (điểm b "
                                  "khoản 1 Điều 31 Luật Bảo hiểm xã hội và khoản 1 Điều 7 Nghị định 158/2025/NĐ-CP).")
                sources.extend((clause + "-b", decree + "-k1-a"))
            if regular or allowances:
                paragraphs.append("**Phụ cấp lương được tính đóng** khi hai bên đã thỏa thuận trong hợp đồng để "
                                  "bù đắp điều kiện lao động, độ phức tạp của công việc, điều kiện sinh hoạt hoặc "
                                  "mức độ thu hút lao động mà lương theo chức danh chưa phản ánh đủ. Phụ cấp biến "
                                  "động theo năng suất, quá trình làm việc hay chất lượng công việc được loại ra "
                                  "(điểm b khoản 1 Điều 7 Nghị định 158/2025/NĐ-CP).")
                sources.append(decree + "-k1-b")
            if regular or supplements:
                variable = (re.search(r"(?:bien dong|thay doi|phu thuoc) theo|theo doanh so", q)
                            and not re.search(r"khong (?:bien dong|thay doi|phu thuoc|tinh theo)", q))
                guide = ("**Khoản bổ sung thay đổi theo doanh số, năng suất hoặc chất lượng công việc không tính "
                         "vào lương đóng BHXH**, kể cả khi doanh nghiệp trả hằng tháng. " if variable else "")
                paragraphs.append(guide + "Công ty tính khoản bổ sung vào lương đóng BHXH khi hợp đồng ghi được "
                                  "**số tiền cụ thể** và công ty trả **thường xuyên, ổn định** trong mỗi kỳ lương "
                                  "(điểm c khoản 1 Điều 7 Nghị định 158/2025/NĐ-CP).")
                sources.append(decree + "-k1-c")

    if re.search(r"muc thap nhat|muc cao nhat|muc tran|muc san|gioi han", q) and clause + "-d" not in sources:
        paragraphs.append("Tiền lương làm căn cứ đóng BHXH bắt buộc **thấp nhất bằng một lần mức tham chiếu "
                          "và cao nhất bằng 20 lần mức tham chiếu tại thời điểm đóng** (điểm đ khoản 1 Điều 31 "
                          "Luật Bảo hiểm xã hội).")
        sources.append(clause + "-đ")
    if not sources:
        return None
    guide = paragraphs[0] if len(paragraphs) == 1 else "\n\n".join(f"{i}. {s}" for i, s in enumerate(paragraphs, 1))
    return LookupTopic("bhxh_contribution_wage", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(dict.fromkeys(sources)))
