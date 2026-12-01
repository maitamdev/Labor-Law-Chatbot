"""Distinguish the duty to hold workplace dialogue from its agenda and logistics."""
from __future__ import annotations

import re

from rag.statutory_lookup import DECREE, LABOR, LookupTopic


def dialogue_scope(request: str, query: str) -> LookupTopic | None:
    if re.search(r"cung cap (?:thong tin|tai lieu)|yeu cau thong tin", request) and re.search(
            r"to chuc dai dien|dai dien (?:nguoi lao dong|nld)", request):
        if re.search(r"muc phat|bao mat ho so|danh sach luong|du lieu ca nhan|thu tuc khieu nai", request):
            return None
        answer = ("Tổ chức đại diện người lao động tại cơ sở được công ty cung cấp thông tin và bảo đảm các "
                  "điều kiện cần thiết cho hoạt động đại diện theo khoản 7 Điều 178 Bộ luật Lao động. Khi đối thoại, "
                  "tổ chức có thể đề nghị thông tin gắn với chủ đề hai bên sẽ bàn, chẳng hạn tình hình sản xuất, kinh "
                  "doanh, thực hiện hợp đồng hoặc điều kiện làm việc (Điều 64). Khoản 7 Điều 178 không ấn định một "
                  "danh sách hồ sơ mà công ty phải giao trong mọi cuộc đối thoại.\n\n"
                  "Nếu hai bên đang **thương lượng tập thể**, khoản 3 Điều 70 quy định riêng. Khi bên đại diện người "
                  "lao động yêu cầu, công ty phải cung cấp thông tin liên quan trực tiếp đến nội dung thương lượng "
                  "trong phạm vi doanh nghiệp trong **10 ngày** kể từ ngày nhận yêu cầu, trừ bí mật kinh doanh và "
                  "bí mật công nghệ.")
        return LookupTopic("dialogue_information", "", (), answer, applicability_query=query,
                           exact_chunk_ids=tuple(f"{LABOR}#{p}" for p in ("d178-k7", "d64-k2-a", "d64-k2-b",
                                                                         "d64-k2-c", "d70-k3")))
    if "quy che dan chu" in request and re.search(r"ban hanh|xay dung|sua doi|bo sung", request):
        if re.search(r"muc phat|xu phat|bao nhieu ngay|noi dung (?:cu the|chi tiet)|to chuc hoi nghi", request):
            return None
        answer = ("**Người sử dụng lao động phải ban hành quy chế dân chủ tại nơi làm việc** để tổ chức đối thoại "
                  "và thực hiện dân chủ ở cơ sở theo Điều 48 Nghị định 145/2020/NĐ-CP.\n\n"
                  "1. Khi xây dựng hoặc sửa đổi, công ty phải tham khảo ý kiến của tổ chức đại diện người lao động "
                  "và nhóm đại diện đối thoại của người lao động, nếu có. Với ý kiến góp ý mà công ty không tiếp thu, "
                  "công ty phải nêu rõ lý do.\n\n"
                  "2. Trong quy chế, công ty phải ghi nguyên tắc đối thoại, số lượng và thành phần đại diện mỗi bên, "
                  "lịch đối thoại định kỳ, cách tổ chức các cuộc đối thoại, trách nhiệm của các bên và cách áp dụng "
                  "Điều 176 Bộ luật Lao động cho đại diện phía người lao động không thuộc ban lãnh đạo.\n\n"
                  "3. Sau khi ban hành, công ty phải phổ biến công khai quy chế tới người lao động.")
        return LookupTopic("workplace_democracy_rules", "", (), answer, applicability_query=query,
                           exact_chunk_ids=tuple(f"{DECREE}#{p}" for p in ("d48-k1", "d48-k2", "d48-k3", "d37-k2",
                                                                          "d37-k2-a", "d37-k2-b", "d37-k2-c",
                                                                          "d37-k2-d", "d37-k2-đ", "d37-k2-e")))
    if re.search(r"xu phat|muc phat|hoa giai|khieu nai|tranh chap|ky luat|thuong luong|dinh cong|"
                 r"bien ban|ky ten|gui (?:don|ho so)|ban lanh dao|thanh phan|bao cao|kinh phi", request):
        return None
    if re.search(r"thoi gian tham gia doi thoai|gio (?:tham gia|di) doi thoai", request) and re.search(
            r"gio lam viec|thoi (?:gio|gian) lam viec|tra luong|huong luong", request):
        answer = ("**Thành viên ban lãnh đạo tổ chức đại diện người lao động được trả lương** khi sử dụng thời "
                  "gian làm việc được dành cho nhiệm vụ đại diện, bao gồm tham gia đối thoại. Chính phủ quy định "
                  "thời gian tối thiểu cho toàn bộ ban lãnh đạo theo số thành viên của tổ chức. Hai bên có thể "
                  "thỏa thuận thêm thời gian theo khoản 2, khoản 3 Điều 176 Bộ luật Lao động.\n\n"
                  "Nếu người tham gia đối thoại là **đại diện phía người lao động nhưng không thuộc ban lãnh đạo**, "
                  "công ty phải ghi trong quy chế dân chủ cách áp dụng Điều 176 đối với họ (điểm e khoản 2 Điều "
                  "37 Nghị định 145/2020/NĐ-CP). Bạn có thể đối chiếu tư cách đại diện và quy chế của công ty để "
                  "xác định thời gian được tính cho mình.")
        ids = (f"{LABOR}#d176-k1-c", f"{LABOR}#d176-k2", f"{LABOR}#d176-k3", f"{DECREE}#d37-k2-e")
    elif re.search(r"co so vat chat|dieu kien vat chat|bo tri dia diem", request):
        answer = ("**Người sử dụng lao động phải bố trí địa điểm, thời gian và các điều kiện vật chất cần thiết** "
                  "để tổ chức đối thoại. Công ty cũng phải cử đại diện của mình tham gia theo điểm a và điểm b "
                  "khoản 3 Điều 37 Nghị định 145/2020/NĐ-CP.")
        ids = (f"{DECREE}#d37-k3-a", f"{DECREE}#d37-k3-b")
    elif "noi dung" in request or re.search(r"doi thoai ve|co the bao gom", request):
        if not re.search(r"noi dung khac|san xuat|kinh doanh|thuc hien hop dong|dieu kien lam viec|"
                         r"chu de (?:nao|khac)|lua chon", request):
            return None
        answer = ("Hai bên có thể chọn vấn đề mà một bên hoặc cả hai bên quan tâm để đối thoại. Khoản 2 Điều 64 "
                  "Bộ luật Lao động cho phép bàn về tình hình sản xuất, kinh doanh, việc thực hiện hợp đồng lao động, "
                  "thỏa ước tập thể và nội quy, điều kiện làm việc hoặc yêu cầu của mỗi bên. Nếu có vụ việc buộc "
                  "phải đối thoại theo điểm c khoản 2 Điều 63, nội dung của vụ việc đó vẫn phải được đưa ra đối thoại.")
        ids = tuple(f"{LABOR}#{part}" for part in ("d64-k2-a", "d64-k2-b", "d64-k2-c", "d64-k2-d", "d64-k2-đ",
                                                   "d64-k2-e", "d64-k1", "d63-k2-c"))
    elif re.search(r"khuyen khich|ngoai (?:cac |nhung )?truong hop bat buoc", request):
        answer = ("Ngoài các trường hợp đối thoại bắt buộc, Nhà nước khuyến khích công ty và người lao động hoặc "
                  "tổ chức đại diện chủ động đối thoại khi có vấn đề cần trao đổi. Hai bên sắp xếp phù hợp với điều "
                  "kiện sản xuất và tổ chức lao động tại nơi làm việc theo khoản 3 Điều 63 Bộ luật Lao động và "
                  "khoản 5 Điều 37 Nghị định 145/2020/NĐ-CP.")
        ids = (f"{LABOR}#d63-k3", f"{DECREE}#d37-k5")
    elif re.search(r"yeu cau cua (?:mot|cac|hai) ben|theo yeu cau|mot ben yeu cau", request):
        answer = ("Khi một bên hoặc các bên yêu cầu đối thoại, công ty phải tổ chức đối thoại theo điểm b khoản 2 "
                  "Điều 63 Bộ luật Lao động. Điều 40 Nghị định 145/2020/NĐ-CP quy định cách thực hiện.\n\n"
                  "1. Nếu phía công ty đề nghị, người đại diện theo pháp luật của công ty phải đồng ý với nội dung "
                  "yêu cầu. Nếu phía người lao động đề nghị, cần ít nhất **30% số thành viên đại diện bên người lao "
                  "động tham gia đối thoại** đồng ý với nội dung yêu cầu.\n\n"
                  "2. Bên nhận yêu cầu phải trả lời bằng văn bản và thống nhất thời gian, địa điểm đối thoại "
                  "chậm nhất **05 ngày làm việc** kể từ ngày nhận được nội dung yêu cầu hợp lệ.")
        ids = (f"{LABOR}#d63-k2-b", *(f"{DECREE}#{p}" for p in ("d40-k1", "d40-k1-a", "d40-k1-b", "d40-k2")))
    elif (re.search(r"tan suat|bao lau mot lan|may lan|bao nhieu lan|bat buoc (?:phai )?to chuc doi thoai|"
                    r"(?:phai|can) to chuc doi thoai (?:tai noi lam viec|dinh ky)(?: hay)? khong", request)
          and not re.search(r"thu tuc|ho so|thoi han bao truoc|phan tram|bao nhieu nguoi|\d+ (?:nguoi|nhan vien)", request)):
        answer = ("Công ty phải tổ chức đối thoại tại nơi làm việc **ít nhất mỗi năm một lần**. Ngoài buổi đối "
                  "thoại định kỳ, công ty còn phải tổ chức đối thoại khi một hoặc các bên yêu cầu, hoặc khi có vụ "
                  "việc thuộc điểm c khoản 2 Điều 63 Bộ luật Lao động, chẳng hạn khi xây dựng quy chế thưởng.")
        ids = tuple(f"{LABOR}#{p}" for p in ("d63-k2", "d63-k2-a", "d63-k2-b", "d63-k2-c", "d104-k2"))
    else:
        return None
    return LookupTopic("workplace_dialogue", "", (), answer, applicability_query=query, exact_chunk_ids=ids)
