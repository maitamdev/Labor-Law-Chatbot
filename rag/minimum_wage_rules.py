"""Qualitative minimum-wage rights. The regional amounts are handled by the calculator."""
from __future__ import annotations

import re

from rag.statutory_lookup import LABOR, LookupTopic, _has_separate_requests


def minimum_wage_rule(text: str, query: str) -> LookupTopic | None:
    if "luong toi thieu" not in text:
        return None
    if (re.search(r"luong (?:theo )?(?:san pham|khoan)\b", text)
            and re.search(r"doi chieu|quy doi|so (?:sanh|voi)|phai dat|thap hon", text)
            and not _has_separate_requests(query)
            and not re.search(r"ky (?:han|tra)|tam ung|luong theo tuan|luong theo ngay|bao hiem|"
                              r"xu phat|khieu nai|khoi kien|\d+ (?:dong|trieu)", text)):
        return LookupTopic("piecework_minimum_wage", "", (),
                           "**Có. Với lương theo sản phẩm hoặc lương khoán, công ty phải quy đổi tiền lương của "
                           "công việc trong thời giờ làm việc bình thường để đối chiếu với mức tối thiểu tương ứng.**\n\n"
                           "1. Khi đối chiếu theo tháng, công ty lấy tiền lương theo sản phẩm hoặc tiền lương khoán "
                           "bạn làm được trong thời giờ làm việc bình thường của tháng, rồi so với mức tối thiểu tháng. "
                           "Chỉ nhìn tổng thu nhập thực nhận, trong đó có thể có thưởng hoặc lương làm thêm, "
                           "sẽ không xác định được công ty đã trả đủ hay chưa.\n\n"
                           "2. Khi đối chiếu theo giờ, công ty chia tiền lương theo sản phẩm hoặc lương khoán cho số giờ "
                           "làm việc bình thường để hoàn thành sản phẩm hoặc nhiệm vụ khoán. Mức quy đổi phải ít nhất "
                           "bằng mức tối thiểu giờ của vùng áp dụng (khoản 3 Điều 4 Nghị định 293/2025/NĐ-CP).",
                           applicability_query=query, exact_chunk_ids=tuple(f"ND_293_2025#d4-k3{point}" for point in ("", "-a", "-b")))
    if ("thu viec" in text and re.search(r"luong (?:chinh thuc|thu viec|cua cong viec)", text)
            and not re.search(r"thoi (?:gian|han) thu viec (?:toi da|la |bao lau)|thu viec (?:may|bao nhieu) ngay|bao hiem|xu phat|"
                              r"khieu nai|khoi kien|doi viec|chuyen (?:viec|cong viec)|\d+ (?:trieu|dong)", text)
            and not _has_separate_requests(query)):
        percentages = re.findall(r"\b(\d+(?:[.,]\d+)?)\s*(?:%|phần trăm\b|phan tram\b)", query, re.I)
        job_base = re.search(r"\d+(?: phan tram)? (?:cua )?(?:muc )?luong (?:chinh thuc|(?:cua )?cong viec)", text)
        job_at_floor = re.search(r"luong (?:chinh thuc(?: cua cong viec)?|cua cong viec) "
                                 r"(?:bang(?: dung)?|dung bang) (?:muc )?luong toi thieu", text)
        if (len(percentages) == 1 and (job_base or job_at_floor)
                and not re.search(r"thue|phu cap|thue thu nhap|khau tru|thuc linh|tam ung", text)
                and re.search(r"hop (?:phap|le)|dung (?:phap )?luat|vi pham|trai luat|thap hon|duoc khong", text)):
            rate = float(percentages[0].replace(",", "."))
            if rate < 85:
                return LookupTopic("probation_payment_below_85_percent", "", (),
                                   f"**Trả {percentages[0]}% lương của công việc trong thời gian thử việc là thấp hơn "
                                   "mức luật cho phép.** Theo Điều 26 Bộ luật Lao động, hai bên được thỏa thuận "
                                   "nhưng phải trả ít nhất 85% lương của chính công việc đó.", applicability_query=query,
                                   exact_chunk_ids=(f"{LABOR}#d26",))
            if rate == 85:
                return LookupTopic("probation_pay_and_regional_minimum", "", (),
                                   "**Nếu lương thử việc bằng 85% lương của công việc, chỉ dựa vào tỷ lệ này "
                                   "thì chưa đủ để kết luận công ty vi phạm mức lương tối thiểu vùng.**\n\n"
                                   "1. Điều 26 Bộ luật Lao động quy định lương thử việc ít nhất bằng 85% lương của công việc. "
                                   "Nếu công ty trả đúng 85% lương của chính công việc đó, khoản trả đạt ngưỡng tại Điều 26.\n\n"
                                   "2. Khoản 2 Điều 90 quy định mức lương theo công việc hoặc chức danh trong hợp đồng "
                                   "lao động phải đạt mức tối thiểu. Theo khoản 1 Điều 24, hai bên có thể ký hợp đồng thử việc "
                                   "riêng hoặc ghi nội dung thử việc trong hợp đồng lao động. Để đánh giá trường hợp của bạn, "
                                   "cần đối chiếu loại hợp đồng đã ký, mức lương theo công việc ghi trong đó và hình thức trả "
                                   "lương theo khoản 1 Điều 2 và Điều 4 Nghị định 293/2025/NĐ-CP.",
                                   applicability_query=query, exact_chunk_ids=(f"{LABOR}#d26", f"{LABOR}#d24-k1",
                                   f"{LABOR}#d90-k2", "ND_293_2025#d2-k1", "ND_293_2025#d4-k1", "ND_293_2025#d4-k2"))
    if (re.search(r"\b(?:hoc nghe|dao tao nghe|qua dao tao|co bang nghe)\b", text)
            and (re.search(r"\b(?:7|bay) phan tram\b", text) or re.search(r"\b7\s*%", query))
            and re.search(r"bat buoc|co (?:phai|can)|duoc (?:cong|tinh) them|phai (?:tra|cao hon)", text)
            and not _has_separate_requests(query)
            and not re.search(r"nang nhoc|doc hai|nguy hiem|xu phat|khoi kien|khieu nai|"
                              r"chi phi dao tao|hoan tra|\d+ (?:dong|trieu)", text)):
        return LookupTopic("trained_worker_minimum_wage", "", (),
                           "**Công ty không bắt buộc phải trả thêm 7% cho mọi người đã qua đào tạo nghề.** "
                           "Lương theo công việc hoặc chức danh vẫn phải đạt mức lương tối thiểu áp dụng.\n\n"
                           "Nếu hợp đồng lao động, thỏa ước lao động tập thể hoặc thỏa thuận hợp pháp khác đã cam kết "
                           "trả cao hơn ít nhất 7% cho **công việc đòi hỏi qua học tập, đào tạo nghề**, công ty phải "
                           "tiếp tục thực hiện cam kết có lợi đó, trừ khi hai bên có thỏa thuận khác "
                           "(khoản 4 Điều 5 Nghị định 293/2025/NĐ-CP và khoản 2 Điều 90 Bộ luật Lao động).",
                           applicability_query=query, exact_chunk_ids=("ND_293_2025#d5-k4", f"{LABOR}#d90-k2"))
    if ("chi nhanh" in text and re.search(r"vung nao|dia ban nao", text)
            and not _has_separate_requests(query) and not re.search(
                r"khu cong nghiep|khu che xuat|khu cong nghe|di cong tac|luan phien|"
                r"lam viec (?:tu xa|tai nha)|khi nao|bao nhieu|nghi dinh (?!293)", text)):
        # Attribute the region to the branch where the worker will actually work.
        # A registered head office can be in a different region mentioned earlier or later.
        branch = re.search(r"(?:lam viec|lam|cong tac) (?:thuong xuyen |co dinh |hang ngay )?"
                           r"(?:tai |o |cho |cho mot )?(?:don vi |mot )?chi nhanh "
                           r"(?:(?:dat|hoat dong|nam|dong|toa lac) )?(?:tai |o |thuoc )?"
                           r"(?:dia ban )?vung (iv|iii|ii|i|[1-4])\b", text)
        if branch and not re.search(r"khong (?:con |phai |den )?(?:lam viec|lam|cong tac)|"
                                    r"lam viec (?:thuong xuyen |chu yeu )?(?:tai|o) tru so", text):
            label = {"1": "I", "2": "II", "3": "III", "4": "IV"}.get(branch[1], branch[1].upper())
            return LookupTopic("minimum_wage_at_branch", "", (),
                               f"**Bạn áp dụng mức lương tối thiểu Vùng {label}**, vì bạn làm việc tại chi nhánh "
                               f"hoạt động trên địa bàn Vùng {label}. Khi trụ sở chính và chi nhánh ở các vùng "
                               "khác nhau, mỗi đơn vị áp dụng mức của địa bàn nơi đơn vị đó hoạt động "
                               "(điểm b khoản 3 Điều 3 Nghị định 293/2025/NĐ-CP).", applicability_query=query,
                               exact_chunk_ids=("ND_293_2025#d3-k3-b",))
    if (re.search(r"\b(?:phu cap|tien thuong|tro cap|khoan bo sung)\b", text)
            and re.search(r"\b(?:gop|cong (?:don|vao|them)|bu (?:vao|cho)|tinh (?:chung|vao)|cho du)\b", text)
            and not re.search(r"bao hiem|dong bhxh|muc phat|xu phat|lam them|tang ca|thu viec|ho so|"
                              r"thue|khieu nai|khoi kien|\d+ (?:nghin|trieu|dong)", text)
            and not _has_separate_requests(query)):
        return LookupTopic("minimum_job_wage_excludes_allowances", "", (),
                           "**Công ty phải bảo đảm riêng mức lương theo công việc hoặc chức danh đạt mức tối thiểu "
                           "áp dụng.** Công ty không được lấy tiền thưởng, phụ cấp hoặc trợ cấp trả riêng để bù cho "
                           "phần lương theo công việc đang thấp hơn mức tối thiểu.\n\n"
                           "Khi kiểm tra hợp đồng, bạn hãy đối chiếu dòng lương theo công việc hoặc chức danh với "
                           "mức tối thiểu theo vùng và hình thức trả lương của mình. Khoản 1 và khoản 2 Điều 90 "
                           "Bộ luật Lao động phân biệt mức lương này với phụ cấp và các khoản bổ sung. Khoản 1 và 2 "
                           "Điều 4 Nghị định 293/2025/NĐ-CP quy định việc đối chiếu theo tháng hoặc theo giờ.",
                           exact_chunk_ids=(f"{LABOR}#d90-k1", f"{LABOR}#d90-k2", "ND_293_2025#d4-k1", "ND_293_2025#d4-k2"))
    if re.fullmatch(r"(?:(?:theo (?:bo |phap )?luat lao dong|cho (?:toi|em|minh) hoi) )?"
                    r"(?:muc )?luong toi thieu(?: vung)? (?:la gi|co y nghia gi|duoc (?:phap luat lao dong )?"
                    r"(?:quy dinh|xac lap) (?:nhu )?the nao)(?: va (?:co )?y nghia gi)?"
                    r"(?: doi voi nguoi lao dong)?", text):
        return LookupTopic("minimum_wage_definition", "", (),
                           "1. **Mức lương tối thiểu được hiểu thế nào?** Đây là mức lương thấp nhất trả cho "
                           "người làm công việc giản đơn nhất trong điều kiện lao động bình thường. Nhà nước xác lập "
                           "mức này theo vùng và ấn định theo tháng hoặc theo giờ (khoản 1 và 2 Điều 91 Bộ luật Lao động).\n\n"
                           "2. **Mức này bảo vệ quyền lợi gì?** Mục đích là bảo đảm mức sống tối thiểu cho người lao động "
                           "và gia đình, phù hợp với điều kiện kinh tế – xã hội. Khi thỏa thuận lương theo công việc "
                           "hoặc chức danh, công ty phải bảo đảm mức lương đó ít nhất bằng mức tối thiểu áp dụng "
                           "(khoản 2 Điều 90).",
                           exact_chunk_ids=(f"{LABOR}#d91-k1", f"{LABOR}#d91-k2", f"{LABOR}#d90-k2"))
    return None
