"""Match cross-border employment questions by travel direction, parties and requested procedure."""
from __future__ import annotations

import re

from rag.context_builder import ContextBuilder
from rag.statutory_lookup import LookupTopic
from rag.statutory_reference import work_permit_attachment

OVERSEAS = "LUAT_69_2020"
PERMIT = "ND_219_2025"


def is_permit_notice(text: str) -> bool:
    return bool("thong bao" in text and re.search(r"mien giay phep|khong thuoc dien cap giay phep", text)
                and re.search(r"chi (?:can|phai) thong bao|thuoc dien (?:phai )?thong bao|khong (?:can|phai) xin giay xac nhan", text))


def cross_border_procedure(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    if re.search(r"xu phat|phat tien|thue thu nhap|bao hiem|khieu nai|khoi kien", text):
        return None
    foreign = bool(re.search(r"(?:chuyen gia|lao dong|nguoi) nuoc ngoai|giay phep lao dong", text))
    outward = bool(re.search(r"(?:di |dua .{0,35})?lam viec (?:tai|o) nuoc ngoai|ra nuoc ngoai lam viec|xuat khau lao dong", text))
    old_decree = bool(re.search(r"\b(?:152 2020|70 2023)\b", text))
    if (old_decree and (foreign or "219 2025" in text) and not outward
            and re.search(r"con ap dung|con hieu luc|chuyen tiep|da nop|da cap|cap phep theo|het hieu luc|thay the", text)
            and not re.search(r"nguoi viet nam lam viec cho|nguoi lao dong viet nam lam viec cho|muc phat", text)):
        guide = ("**Từ ngày 07/08/2025, hồ sơ mới về giấy phép lao động cho người nước ngoài tại Việt Nam áp dụng "
                 "Nghị định 219/2025/NĐ-CP.** Khoản 1 và khoản 2 Điều 35 chấm dứt hiệu lực của phần quy định tương "
                 "ứng trong Nghị định 152/2020/NĐ-CP đã được sửa đổi bởi Nghị định 70/2023/NĐ-CP.\n\n"
                 "1. **Hồ sơ đã nộp trước ngày 07/08/2025** tiếp tục được xem xét, giải quyết theo quy định cũ "
                 "(khoản 2 Điều 34).\n\n"
                 "2. **Giấy phép hoặc giấy xác nhận miễn giấy phép đã cấp theo quy định cũ** vẫn được sử dụng "
                 "đến hết thời hạn. Việc cấp, cấp lại hoặc gia hạn sau đó thực hiện theo nghị định mới "
                 "(khoản 1 Điều 34).")
        return LookupTopic("foreign_permit_transition", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{PERMIT}#d{s}" for s in ("35-k1", "35-k2", "34-k2", "34-k1")))
    if (re.search(r"lao dong ky thuat", text) and ("219" in text or foreign)
            and re.search(r"kinh nghiem|dao tao", text)
            and not re.search(r"ho so|cap lai|mien giay phep|chuyen gia va|muc phat|luong", text)):
        guide = ("Người nước ngoài được xác định là lao động kỹ thuật khi đáp ứng **một trong hai điều kiện** "
                 "theo khoản 4 Điều 3 Nghị định 219/2025/NĐ-CP.\n\n"
                 "1. Họ đã được đào tạo ít nhất **1 năm** và có ít nhất **2 năm kinh nghiệm** phù hợp với vị trí dự kiến làm tại Việt Nam.\n\n"
                 "2. Họ có ít nhất **3 năm kinh nghiệm** phù hợp với vị trí đó. Trường hợp này không kèm điều kiện đào tạo 1 năm ở mục trên.")
        return LookupTopic("foreign_technical_worker", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{PERMIT}#d3-k4-a", f"{PERMIT}#d3-k4-b"))
    worker_abroad = outward or bool(re.search(r"nguoi lao dong (?:viet nam )?(?:hien )?(?:dang )?(?:o|tai) nuoc ngoai", text))
    employee_location = bool(re.search(r"\b(?:toi|em|minh|nhan vien|cong nhan|(?:anh|chi|ong|ba) [a-z]+(?: [a-z]+){0,2}) "
                                       r"(?:hien )?(?:dang )?(?:lam viec )?(?:o|tai) nuoc ngoai\b", text)
                             and not re.search(r"cong ty|doanh nghiep|chu su dung", text.split("nuoc ngoai", 1)[0]))
    if (re.search(r"co quan dai dien|dai su quan|lanh su quan", text)
            and (worker_abroad or re.search(r"(?:co quan dai dien|dai su quan|lanh su quan) viet nam", text) and "nguoi lao dong" in text)
            and re.search(r"bao ho|quyen loi", text) and "thu tuc" not in text):
        guide = ("Cơ quan đại diện Việt Nam ở nước ngoài có trách nhiệm **bảo hộ quyền và lợi ích hợp pháp của "
                 "người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng**, theo khoản 1 Điều 71 Luật số 69/2020/QH14.")
        return LookupTopic("outbound_consular_protection", "", (), guide, applicability_query=query, exact_chunk_ids=(f"{OVERSEAS}#d71-k1",))
    if worker_abroad or employee_location and "cham dut" in text:
        if outward and "dich vu" in text and re.search(r"doanh nghiep|cong ty", text):
            if "von dieu le" in text and not re.search(r"giam von|chuyen nhuong|thoi han|thu tuc|giay to|ky quy", text):
                guide = ("Doanh nghiệp dịch vụ đưa người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng "
                         "phải có **vốn điều lệ từ 5 tỷ đồng trở lên**. Theo điểm a khoản 1 Điều 10 Luật số 69/2020/QH14, "
                         "chủ sở hữu và tất cả thành viên, cổ đông cũng phải là nhà đầu tư trong nước. Vốn điều lệ là "
                         "một trong các điều kiện cấp giấy phép hoạt động dịch vụ.")
                return LookupTopic("outbound_service_capital", "", (), guide, applicability_query=query,
                                   exact_chunk_ids=(f"{OVERSEAS}#d10-k1-a",))
            if (re.search(r"kinh doanh|hoat dong dich vu", text) and "giay phep" in text
                    and re.search(r"co (?:can|phai)|bat buoc|khong can", text)
                    and not re.search(r"gia han|cap lai|thu hoi|thu tuc|ho so|co quan|ai cap|giay phep lao dong|bao lau", text)):
                guide = ("**Doanh nghiệp Việt Nam phải có giấy phép hoạt động dịch vụ trước khi kinh doanh dịch vụ "
                         "đưa người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng.** Theo Điều 8 Luật số "
                         "69/2020/QH14, đây là ngành kinh doanh có điều kiện. Trong quá trình hoạt động, doanh nghiệp "
                         "phải duy trì các điều kiện cấp phép và đáp ứng điều kiện của từng thị trường, ngành, nghề, công việc.")
                return LookupTopic("outbound_service_licence", "", (), guide, applicability_query=query,
                                   exact_chunk_ids=(f"{OVERSEAS}#d8-k1", f"{OVERSEAS}#d8-k2"))
        if (re.search(r"do tuoi|bao nhieu tuoi|tuoi toi thieu", text)
                and not re.search(r"ve huu|chuyen gia|quoc tich nuoc ngoai|thuyen vien|tuoi toi da|thi truong", text)):
            guide = ("Theo khoản 1 Điều 3 Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng, "
                     "người lao động phải là **công dân Việt Nam từ đủ 18 tuổi trở lên, cư trú tại Việt Nam**. "
                     "Đủ 18 tuổi mới đáp ứng điều kiện về tuổi.")
            return LookupTopic("outbound_worker_age", "", (), guide, applicability_query=query, exact_chunk_ids=(f"{OVERSEAS}#d3-k1",))
        if ("cham dut" in text and re.search(r"nguoc dai|cuong buc|quay roi|de doa.{0,20}tinh mang", text)
                and not re.search(r"thu tuc|boi thuong|hoan tra|bao truoc|tranh chap|to cao", text)):
            guide = ("Nếu người được hỏi là người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng, họ "
                     "**có quyền đơn phương chấm dứt hợp đồng** khi bị người sử dụng lao động ngược đãi, cưỡng bức lao động, "
                     "bị quấy rối tình dục trong thời gian "
                     "làm việc ở nước ngoài hoặc có nguy cơ rõ ràng đe dọa trực tiếp đến tính mạng, sức khỏe. "
                     "Đây là quyền theo điểm đ khoản 1 Điều 6 Luật số 69/2020/QH14.")
            return LookupTopic("outbound_resignation", "", (), guide, applicability_query=query, exact_chunk_ids=(f"{OVERSEAS}#d6-k1-đ",))
    if is_permit_notice(text) and not re.search(r"ket hon|su co|noi dung (?:can )?thong bao|co phai (?:chi )?thong bao|ho so gom", text):
        cid = f"{PERMIT}#d9-k4"
        source = builder._get_chunk_by_id(cid)
        period = re.search(r"trước ít nhất (\d+) ngày làm việc", source["content"]) if source else None
        if period:
            guide = (f"Doanh nghiệp phải thông báo **ít nhất {int(period[1]):02d} ngày làm việc trước ngày người lao động "
                     "nước ngoài dự kiến bắt đầu làm việc tại Việt Nam**. Doanh nghiệp gửi thông báo cho cơ quan có thẩm quyền "
                     "cấp giấy xác nhận miễn giấy phép nơi người đó dự kiến làm việc. Thủ tục này dành cho các trường hợp "
                     "được liệt kê tại khoản 4 Điều 9 Nghị định 219/2025/NĐ-CP.")
            return LookupTopic("foreign_permit_notice", "", (), guide, applicability_query=query, exact_chunk_ids=(cid,))
    if (foreign and not outward and re.search(r"nhieu tinh|hai tinh|\b[23] tinh", text)
            and re.search(r"cung mot nguoi su dung lao dong|cho mot nguoi su dung lao dong|cung mot cong ty", text)
            and re.search(r"nop|tham quyen cap|noi nao cap", text)
            and not re.search(r"da (?:duoc )?cap|thong bao|thu hoi|bien ban", text)):
        guide = ("**Hồ sơ thuộc thẩm quyền của tỉnh nơi doanh nghiệp đặt trụ sở chính** khi cùng một người nước ngoài "
                 "làm việc cho một người sử dụng lao động tại nhiều tỉnh, thành phố. Theo khoản 1 Điều 4 Nghị định "
                 "219/2025/NĐ-CP, UBND cấp tỉnh nơi có trụ sở chính có thẩm quyền cấp, cấp lại, gia hạn hoặc thu hồi "
                 "giấy phép và giấy xác nhận miễn giấy phép. Khoản 2 cho phép UBND cấp tỉnh quyết định phân cấp thực hiện.")
        return LookupTopic("foreign_worker_multi_province_filing", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{PERMIT}#d4-k1", f"{PERMIT}#d4-k2"))
    if foreign and not outward and re.search(r"ho so|nop don|giay phep|xac nhan", text):
        attachment = work_permit_attachment(text)
        if attachment == "phieu ly lich tu phap":
            guide = ("**Phiếu lý lịch tư pháp hoặc văn bản xác nhận tương đương phải được cấp không quá 6 tháng "
                     "tính đến ngày nộp hồ sơ xin giấy phép lao động.** Nếu phiếu đã quá 6 tháng, doanh nghiệp cần "
                     "phiếu mới cho hồ sơ nộp riêng.\n\nKhoản 4 Điều 18 Nghị định 219/2025/NĐ-CP có một ngoại lệ. "
                     "Khi doanh nghiệp được người lao động ủy quyền và làm liên thông hai thủ tục trên Cổng Dịch vụ công "
                     "quốc gia theo khoản 3 Điều 6, doanh nghiệp nộp hồ sơ đề nghị cấp phiếu cùng hồ sơ xin giấy phép.")
            return LookupTopic("work_permit_criminal_record_age", "", (), guide, applicability_query=query,
                               exact_chunk_ids=(f"{PERMIT}#d18-k4", f"{PERMIT}#d6-k3-a"))
        if attachment == "giay kham suc khoe":
            guide = ("Đối với giấy khám sức khỏe **do nước ngoài cấp**, thời hạn sử dụng tối đa là **12 tháng kể từ "
                     "ngày cấp**. Việt Nam và quốc gia hoặc vùng lãnh thổ cấp giấy phải có điều ước hoặc thỏa thuận "
                     "thừa nhận lẫn nhau. Khoản 2 Điều 18 Nghị định 219/2025/NĐ-CP yêu cầu cơ sở khám, chữa bệnh đủ "
                     "điều kiện cấp giấy. Nếu kết quả khám đã được kết nối, chia sẻ trên hệ thống hoặc cơ sở dữ liệu "
                     "y tế theo quy định tại khoản này, hồ sơ được miễn nộp giấy.")
            return LookupTopic("work_permit_health_document", "", (), guide, applicability_query=query,
                               exact_chunk_ids=(f"{PERMIT}#d18-k2",))
        if attachment == "ho chieu":
            return LookupTopic("work_permit_passport", "", (),
                               "Hộ chiếu của người lao động nước ngoài phải còn thời hạn khi nộp hồ sơ. "
                               "Khoản 3 Điều 18 Nghị định 219/2025/NĐ-CP không ấn định số tháng hiệu lực còn lại trong điều kiện này.",
                               applicability_query=query, exact_chunk_ids=(f"{PERMIT}#d18-k3",))
        certificate = bool(re.search(r"giay xac nhan.{0,35}(?:mien|khong thuoc dien)|giay mien (?:cap )?giay phep", text))
        work_document = certificate or "giay phep lao dong" in text
        validity = re.search(r"thoi han (?:toi da )?(?:cua )?(?:giay|phep|la bao lau)|"
                             r"giay (?:phep|xac nhan).{0,75}(?:co gia tri|co hieu luc|toi da|co thoi han|"
                             r"thoi han moi|thoi han con lai)|gia han (?:duoc )?(?:may lan|bao nhieu lan)", text)
        if (work_document and validity and not re.search(r"thu hoi|giai quyet|nop ho so|ho so de nghi|trinh tu|thu tuc|dieu kien|"
                                       r"truoc ngay|truoc khi|ly lich tu phap|kham suc khoe|bao truoc|nop trong|nop truoc|"
                                       r"giay phep hoat dong|duoc phep [0-9]|bao lau truoc", text)):
            document = "Giấy xác nhận không thuộc diện cấp giấy phép lao động" if certificate else "Giấy phép lao động"
            if "cap lai" in text and "gia han" in text:
                return None
            if "cap lai" in text:
                article = 14 if certificate else 26
                guide = (f"**{document} được cấp lại chỉ có giá trị trong thời hạn còn lại của giấy cũ.** "
                         f"Theo Điều {article} Nghị định 219/2025/NĐ-CP, lấy thời hạn ban đầu trừ thời gian "
                         "người lao động đã làm việc đến thời điểm đề nghị cấp lại.")
                return LookupTopic("foreign_permit_reissue_validity", "", (), guide, applicability_query=query,
                                   exact_chunk_ids=(f"{PERMIT}#d{article}",))
            if "gia han" in text:
                article = 17 if certificate else 29
                lead = f"**{document} chỉ được gia hạn một lần, tối đa 2 năm.**"
            else:
                article = 10 if certificate else None
                lead = f"**{document} có thời hạn tối đa 2 năm.**"
            basis = f"Điều {article} và khoản 1 Điều 21" if article else "khoản 1 Điều 21"
            guide = (f"{lead} Theo {basis} Nghị định 219/2025/NĐ-CP, "
                     "thời hạn thực tế phụ thuộc vào căn cứ làm việc tại Việt Nam. Ví dụ, nếu người lao động sang làm theo "
                     "hợp đồng lao động thì căn cứ vào thời hạn hợp đồng dự kiến ký. Nếu bên nước ngoài cử người sang "
                     "thì căn cứ vào thời hạn ghi trong văn bản cử đi.")
            ids = ((f"{PERMIT}#d{article}",) if article else ()) + (f"{PERMIT}#d21-k1-a", f"{PERMIT}#d21-k1-b")
            return LookupTopic("foreign_permit_validity", "", (), guide, applicability_query=query, exact_chunk_ids=ids)
        if ("cap lai" in text and re.search(r"\b(?:bi mat|hu hong|mat giay phep)\b", text)
                and re.search(r"co (?:duoc|the)|dieu kien|truong hop nao", text)
                and not re.search(r"mien giay phep|giay xac nhan|bao lau|thoi han (?:cua|moi)|nop o dau|ho so gom gi", text)):
            guide = ("**Có. Nếu giấy phép lao động vẫn còn thời hạn nhưng bị mất hoặc bị hư hỏng đến mức không sử dụng "
                     "được, người sử dụng lao động có thể đề nghị cấp lại cho người lao động nước ngoài** theo khoản 1 "
                     "Điều 23 và khoản 1 Điều 25 Nghị định 219/2025/NĐ-CP. Điều 26 quy định giấy cấp lại chỉ có giá trị "
                     "trong thời gian còn lại của giấy phép cũ.")
            return LookupTopic("foreign_permit_reissue_eligibility", "", (), guide, applicability_query=query,
                               exact_chunk_ids=(f"{PERMIT}#d23-k1", f"{PERMIT}#d25-k1", f"{PERMIT}#d26"))
        if (re.search(r"nop truc tuyen|nop online|cong dich vu cong", text)
                and not re.search(r"ly lich tu phap|le phi|bao lau|may ngay|hop phap hoa|gia han may lan|tu choi", text)):
            guide = ("**Có. Doanh nghiệp có thể nộp hồ sơ cho người lao động nước ngoài trực tuyến qua Cổng Dịch vụ công "
                     "quốc gia.** Khoản 1 Điều 6 Nghị định 219/2025/NĐ-CP áp dụng cho hồ sơ cấp, cấp lại, gia hạn "
                     "giấy phép lao động và giấy xác nhận không thuộc diện cấp giấy phép. Cổng chuyển hồ sơ đến cơ quan "
                     "có thẩm quyền giải quyết theo khoản 2 cùng điều.")
            return LookupTopic("foreign_permit_online_filing", "", (), guide, applicability_query=query,
                               exact_chunk_ids=(f"{PERMIT}#d6-k1", f"{PERMIT}#d6-k2"))
    if ("tien dich vu" in text and re.search(r"tien luong|thang luong|muc tran|toi da", text)
            and re.search(r"nguoi lao dong|lao dong viet nam", text)
            and (outward or re.search(r"doanh nghiep thu|doanh nghiep dich vu", text))
            and not re.search(r"dich vu viec lam|ve nuoc truoc|hoan tra|bien lai|lao dong nuoc ngoai|gia han", text)):
        term = re.search(r"(?:tu |du |la |han )?(\d+) thang", text)
        opening = ("Nếu đây là dịch vụ đưa người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng, "
                   if not outward else "Đối với dịch vụ đưa người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng, ")
        if term and int(term[1]) >= 36:
            guide = opening + "**tiền dịch vụ cho thời hạn đã thỏa thuận từ 36 tháng trở lên không được vượt quá 3 tháng tiền lương theo hợp đồng**."
        else:
            guide = (opening + "mức trần thông thường là **1 tháng tiền lương cho mỗi 12 tháng làm việc**. Với sĩ quan và thuyền viên tàu "
                     "vận tải biển, trần là 1,5 tháng lương cho mỗi 12 tháng. Nếu thời hạn đã thỏa thuận từ 36 tháng trở lên, trần là 3 tháng tiền lương.")
        guide += (" Theo điểm a, c khoản 4 Điều 23 Luật số 69/2020/QH14, một số thị trường, ngành, nghề có mức trần thấp hơn. "
                  "Số thực thu do hai bên thỏa thuận. Nếu bên nước ngoài đã trả một phần tiền dịch vụ, doanh nghiệp chỉ được thu phần còn thiếu từ người lao động.")
        return LookupTopic("overseas_service_fee", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{OVERSEAS}#d23-{part}" for part in ("k4-a", "k4-c", "k2-a", "k2-d")))
    if outward and re.search(r"hinh thuc|loai hop dong", text) and "hop dong" in text and not re.search(
            r"tranh chap|cham dut|tien|muc phi|xin phep|bao lau|thu tuc", text):
        guide = ("Điều 5 Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng quy định ba hình thức.\n\n"
                 "1. Người lao động ký hợp đồng với **đơn vị sự nghiệp** để thực hiện thỏa thuận quốc tế.\n\n"
                 "2. Người lao động ký hợp đồng hoặc thỏa thuận bằng văn bản với **bên Việt Nam đưa mình đi**. Bên đưa đi "
                 "có thể là doanh nghiệp dịch vụ, doanh nghiệp trúng thầu hoặc nhận thầu ở nước ngoài, doanh nghiệp đưa lao "
                 "động đi đào tạo nâng cao tay nghề, hoặc tổ chức, cá nhân Việt Nam đầu tư ra nước ngoài.\n\n"
                 "3. Người lao động **trực tiếp ký hợp đồng lao động với người sử dụng lao động ở nước ngoài**.")
        refs = ("d5-k1", "d5-k2-a", "d5-k2-b", "d5-k2-c", "d5-k2-d", "d5-k3")
        return LookupTopic("overseas_employment_contracts", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{OVERSEAS}#{ref}" for ref in refs))
    if (outward and "tranh chap" in text and re.search(r"can cu|dua (?:vao|tren)|luat nao|nguyen tac", text)
            and not re.search(r"thu tuc|hoa giai|thoi hieu|tham quyen|toa nao|to cao", text)):
        laws = {
            1: "**Người lao động và bên Việt Nam đưa mình đi** giải quyết tranh chấp theo hợp đồng đã ký và pháp luật Việt Nam.",
            2: ("**Người lao động Việt Nam và người sử dụng lao động ở nước ngoài** căn cứ vào thỏa thuận giữa các bên, "
                "pháp luật nước tiếp nhận, điều ước quốc tế mà Việt Nam là thành viên và thỏa thuận quốc tế mà bộ, cơ quan "
                "ngang bộ hoặc cơ quan thuộc Chính phủ đã ký với bên nước ngoài."),
            3: ("**Doanh nghiệp dịch vụ hoặc đơn vị sự nghiệp đưa lao động đi và bên tiếp nhận hoặc bên trung gian ở nước ngoài** "
                "giải quyết theo thỏa thuận giữa các bên, pháp luật Việt Nam, pháp luật nước tiếp nhận, điều ước quốc tế mà "
                "Việt Nam là thành viên và thỏa thuận quốc tế mà bộ, cơ quan ngang bộ hoặc cơ quan thuộc Chính phủ ký với bên nước ngoài."),
        }
        receiving = bool(re.search(r"nguoi su dung lao dong (?:o |tai )?nuoc ngoai|chu su dung (?:o |tai )?nuoc ngoai", text))
        intermediary = bool(re.search(r"ben nuoc ngoai tiep nhan|ben trung gian|to chuc ca nhan trung gian", text))
        sending = bool(re.search(r"doanh nghiep (?:viet nam )?(?:dich vu |da )?dua|don vi su nghiep dua", text))
        selected = (3,) if sending and intermediary else (2,) if receiving and not sending else (1,) if sending and not receiving else (1, 2, 3)
        if len(selected) == 1:
            guide = laws[selected[0]] + f" Đây là trường hợp quy định tại khoản {selected[0]} Điều 72 Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng."
        else:
            guide = ("Điều 72 Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng xác định căn cứ "
                     "giải quyết theo các bên tranh chấp.\n\n" + "\n\n".join(f"{i}. {laws[i]}" for i in selected))
        return LookupTopic("overseas_dispute_governing_law", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{OVERSEAS}#d72-k{i}" for i in selected))
    if outward and re.search(r"tu van|ho tro", text) and re.search(r"quyen va nghia vu|thuc hien quyen", text) and "tranh chap" not in text:
        guide = ("**Có. Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng có quyền được tư vấn, hỗ trợ** "
                 "để thực hiện quyền, nghĩa vụ và hưởng các lợi ích trong hợp đồng lao động hoặc hợp đồng đào tạo nghề "
                 "theo điểm b khoản 1 Điều 6 Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng.")
        return LookupTopic("overseas_worker_advice", "", (), guide, applicability_query=query, exact_chunk_ids=(f"{OVERSEAS}#d6-k1-b",))
    if ("ky quy" in text and re.search(r"doanh nghiep dich vu|cong ty.{0,45}doi tac|dich vu dua nguoi lao dong", text)
            and not re.search(r"cho thue lai|dich vu viec lam|moi gioi viec lam|nhan vien phai nop|"
                              r"bao nhieu|so tien|rut tien|tien lai|bao lanh|tien phi|tien coc cua", text)):
        guide = (("**Nếu công ty kinh doanh dịch vụ đưa người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng, "
                  "công ty phải ký quỹ.** Tên gọi “doanh nghiệp dịch vụ” chưa cho biết công ty kinh doanh dịch vụ nào.\n\n")
                 if not outward else "**Doanh nghiệp đưa người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng phải ký quỹ.**\n\n")
        guide += ("Điểm b khoản 1 Điều 10 Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng coi việc ký quỹ "
                  "là điều kiện cấp giấy phép. Theo khoản 1 Điều 24, tiền được gửi tại ngân hàng và chỉ được sử dụng theo "
                  "yêu cầu của cơ quan có thẩm quyền khi doanh nghiệp không thực hiện hoặc thực hiện không đầy đủ nghĩa vụ. "
                  "Trong 30 ngày kể từ ngày tiền ký quỹ được sử dụng, doanh nghiệp phải hoàn trả số tiền đó "
                  "và bảo đảm tài khoản có đủ mức ký quỹ theo quy định.")
        return LookupTopic("overseas_placement_deposit", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{OVERSEAS}#d10-k1-b", f"{OVERSEAS}#d24-k1"))
    return None
