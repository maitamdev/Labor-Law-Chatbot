"""Select the condition and exclusion points for a sickness-benefit claim."""
from __future__ import annotations

import re

from rag.conversational import fold_vietnamese
from rag.query_processor import asks_sickness_eligibility
from rag.statutory_lookup import INSURANCE, LookupTopic

SICKNESS_OVERLAP = (
    "BHXH chỉ loại phần thời gian bị trùng. Quy tắc này áp dụng cho ngày nghỉ theo pháp luật lao động, "
    "ngày nghỉ hưởng nguyên lương theo pháp luật chuyên ngành khác, ngày nghỉ hưởng chế độ thai sản "
    "và ngày nghỉ dưỡng sức, phục hồi sức khỏe. Những ngày nghỉ ốm còn lại được xét theo điều kiện hưởng."
)


def sickness_eligibility_topic(query: str) -> LookupTopic | None:
    if not asks_sickness_eligibility(query):
        return None
    q = fold_vietnamese(query)
    if re.search(r"ty le|bao nhieu (?:tien|ngay|gio)|may (?:ngay|gio)|bao lau|muc huong|thoi han|"
                 r"ho so|thu tuc|sa thai|ky luat|boi thuong|don phuong|cham dut|huu tri|tham gia tu nguyen|"
                 r"tat ca|liet ke|nhung truong hop nao|gom cac truong hop|khong (?:he )?tu gay", q):
        return None
    exclusions = []
    if re.search(r"tu gay (?:thuong tich|ton hai)", q):
        exclusions.append(("a", "Thời gian nghỉ điều trị do người lao động tự gây thương tích hoặc tự gây tổn hại "
                           "sức khỏe của mình không được tính hưởng chế độ ốm đau."))
    if re.search(r"su dung (?:chat |tien chat )?ma tuy|thuoc (?:co chua |dang phoi hop|tien chat)", q):
        exclusions.append(("b", "Nếu phải nghỉ do sử dụng chất ma túy hoặc tiền chất ma túy thuộc danh mục do Chính phủ "
                           "quy định, người lao động không được hưởng chế độ ốm đau. Nếu bạn dùng thuốc tiền chất hoặc thuốc "
                           "dạng phối hợp có chứa tiền chất theo chỉ định của người hành nghề khám bệnh, chữa bệnh tại cơ sở "
                           "khám bệnh, chữa bệnh thì riêng việc dùng thuốc đó không làm bạn mất quyền hưởng."))
    if re.search(r"trung voi|bi trung|dong thoi|chong lan", q) and re.search(
            r"phep nam|nghi phep|nghi hang nam|nghi .{0,8}nguyen luong|thai san|duong suc", q):
        exclusions.append(("d", "Bạn không được hưởng thêm chế độ ốm đau cho những ngày trùng với thời gian nghỉ thuộc diện loại trừ. " + SICKNESS_OVERLAP))
    first_treatment = re.search(r"lan dau|dau tien", q)
    if first_treatment and re.search(r"tai nan lao dong|benh nghe nghiep", q) and not re.search(
            r"khong (?:phai|do)|tai phat|tren duong", q):
        exclusions.append(("c", "Người lao động không được hưởng chế độ ốm đau cho thời gian nghỉ lần đầu để "
                           "điều trị hoặc phục hồi chức năng do tai nạn lao động, bệnh nghề nghiệp."))
    if len(exclusions) == 1:
        point, guide = exclusions[0]
        return LookupTopic("bhxh_sickness_exclusion", "", (), guide + f" Căn cứ là điểm {point} khoản 2 Điều 42 "
                           "Luật Bảo hiểm xã hội.", applicability_query=query, exact_chunk_ids=(f"{INSURANCE}#d42-k2-{point}",))
    if exclusions:
        return None

    causes = []
    if re.search(r"benh (?:thong thuong|khong phai benh nghe nghiep)|khong phai (?:la )?benh nghe nghiep", q):
        causes.append(("a", "Nếu bạn thuộc nhóm được hưởng chế độ ốm đau của BHXH bắt buộc và phải nghỉ làm "
                       "để điều trị một bệnh thông thường, bạn có thể hưởng chế độ ốm đau cho thời gian nghỉ đó."))
    if re.search(r"khong phai (?:la )?tai nan lao dong|tai nan (?:trong )?sinh hoat", q):
        causes.append(("b", "Nếu bạn thuộc nhóm được hưởng chế độ ốm đau và phải nghỉ làm để điều trị tai nạn sinh hoạt "
                       "không phải tai nạn lao động, thời gian nghỉ này thuộc trường hợp được hưởng chế độ ốm đau."))
    if re.search(r"tai nan", q) and re.search(r"tu noi o den noi lam viec|tren duong di lam|tu nha den (?:noi lam viec|cong ty)|"
                                              r"tu (?:noi lam viec|cong ty|cho lam) ve (?:noi o|nha)", q):
        causes.append(("c", "Bạn có thể hưởng chế độ ốm đau khi phải nghỉ làm để điều trị tai nạn trên đường từ "
                       "nơi ở đến nơi làm việc hoặc từ nơi làm việc về nơi ở, nếu cả **tuyến đường và thời gian đi lại đều hợp lý** theo pháp luật "
                       "về an toàn, vệ sinh lao động."))
    if "tai phat" in q and re.search(r"tai nan lao dong|benh nghe nghiep|tai nan tren duong", q):
        causes.append(("d", "Người lao động phải nghỉ làm để điều trị hoặc phục hồi chức năng khi thương tật, bệnh tật "
                       "tái phát do tai nạn lao động, bệnh nghề nghiệp hoặc tai nạn đi làm thuộc điểm c có thể hưởng "
                       "chế độ ốm đau."))
    if re.search(r"\b(?:hien|lay|ghep) (?:lay |hoac |ghep )*(?:mo|tang|bo phan co the)", q):
        causes.append(("đ", "Người lao động thuộc diện hưởng chế độ ốm đau được nghỉ hưởng chế độ này nếu phải "
                       "nghỉ làm để hiến, lấy hoặc ghép mô hay bộ phận cơ thể người theo quy định của pháp luật."))
    if re.search(r"cham (?:soc )?(?:con|be)|con .{0,25}bi om", q) and re.search(r"duoi 0?7 tuoi|chua du 0?7 tuoi", q):
        causes.append(("e", "Cha hoặc mẹ thuộc nhóm được hưởng chế độ ốm đau có thể hưởng chế độ khi phải "
                       "nghỉ làm để chăm sóc con dưới 7 tuổi bị ốm."))
    if len(causes) != 1:
        return None
    point, guide = causes[0]
    guide += (f" Điểm {point} khoản 1 Điều 42 Luật Bảo hiểm xã hội quy định trường hợp này. "
              "Quyền hưởng còn phụ thuộc vào việc thời gian nghỉ đó có thuộc trường hợp bị loại trừ tại khoản 2 Điều 42 hay không.")
    return LookupTopic("bhxh_sickness_eligibility", "", (), guide, applicability_query=query,
                       exact_chunk_ids=(f"{INSURANCE}#d42-k1-{point}", f"{INSURANCE}#d42-k2"))
