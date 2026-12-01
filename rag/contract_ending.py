"""Distinguish the event that ends a contract from renewal, notice and remedies."""
from __future__ import annotations

import re

from rag.calculation_inputs import asks_allowance_wage_basis
from rag.statutory_lookup import DECREE, LABOR, LookupTopic, _has_separate_requests

TERMINATION_ENTITLEMENTS = LookupTopic(
    "termination_entitlements", "", (),
    "**Khi hợp đồng lao động chấm dứt, bạn có quyền nhận đủ tiền lương còn thiếu, được xác nhận thời gian "
    "đóng bảo hiểm và nhận lại giấy tờ.** Các khoản trợ cấp phụ thuộc vào lý do nghỉ và thời gian làm việc.\n\n"
    "- **Lương và phép năm.** Công ty phải thanh toán lương còn nợ. Nếu bạn thôi việc hoặc mất việc mà "
    "còn ngày nghỉ hằng năm chưa dùng, công ty phải trả tiền lương cho những ngày đó (khoản 3 Điều 113). "
    "Hai bên có **14 ngày làm việc** từ ngày chấm dứt để thanh toán các khoản phải trả. Chỉ những trường hợp "
    "tại khoản 1 Điều 48 mới được kéo dài tổng thời hạn lên tối đa **30 ngày**.\n\n"
    "- **Trợ cấp thôi việc.** Nếu đã làm việc thường xuyên từ đủ 12 tháng và nghỉ theo một trong các căn cứ "
    "tại khoản 1 Điều 46 (chẳng hạn hết hạn hợp đồng hoặc hai bên thỏa thuận chấm dứt), mỗi năm được tính "
    "hưởng **nửa tháng tiền lương**. Điều 46 loại trừ người đủ điều kiện hưởng lương hưu và người bị cho nghỉ "
    "theo điểm e khoản 1 Điều 36 vì tự ý bỏ việc ít nhất 5 ngày làm việc liên tục mà không có lý do chính đáng.\n\n"
    "- **Trợ cấp mất việc làm.** Nếu đã làm việc thường xuyên từ đủ 12 tháng và bị cho thôi việc thuộc "
    "khoản 11 Điều 34, chẳng hạn do thay đổi cơ cấu theo Điều 42, mỗi năm được tính hưởng **1 tháng tiền lương**, "
    "ít nhất **2 tháng tiền lương** (Điều 47). Với cả hai loại trợ cấp, thời gian tính hưởng trừ thời gian đã "
    "tham gia bảo hiểm thất nghiệp và thời gian đã được trả trợ cấp thôi việc hoặc mất việc.\n\n"
    "- **Bảo hiểm và giấy tờ.** Công ty phải hoàn tất xác nhận thời gian đóng BHXH, bảo hiểm thất nghiệp "
    "và trả lại bản chính giấy tờ đã giữ. Bạn có quyền yêu cầu bản sao tài liệu về quá trình làm việc, "
    "công ty chịu chi phí sao và gửi (khoản 3 Điều 48).\n\n"
    "- **Trợ cấp thất nghiệp.** Nếu đang đóng bảo hiểm thất nghiệp và muốn hưởng trợ cấp, bạn phải nộp đủ hồ sơ "
    "trong **3 tháng** kể từ ngày chấm dứt. Quyền hưởng còn phụ thuộc lý do nghỉ, số tháng đã đóng và tình trạng "
    "của bạn trong 10 ngày làm việc kể từ ngày nộp đủ hồ sơ (khoản 1 Điều 38 Luật Việc làm 2025).",
    exact_chunk_ids=(
        f"{LABOR}#d48-k1", f"{LABOR}#d94-k1", f"{LABOR}#d113-k3", f"{LABOR}#d46-k1", f"{LABOR}#d46-k2",
        f"{LABOR}#d34-k1", f"{LABOR}#d34-k3", f"{LABOR}#d36-k1-e",
        f"{LABOR}#d47-k1", f"{LABOR}#d47-k2", f"{LABOR}#d34-k11", f"{LABOR}#d42-k5",
        f"{LABOR}#d48-k3-a", f"{LABOR}#d48-k3-b", "LVL_74_2025#d38-k1",
    ),
)

_CONTRACT = r"(?:hop dong(?: lao dong)?|hdld)"
_EXPIRY = re.compile(rf"\b(?:{_CONTRACT} (?:da |sap )?het (?:han|thoi han)|het (?:han|thoi han) {_CONTRACT})\b")
_OUTCOME = (rf"{_CONTRACT}(?: cua (?:toi|em|minh|(?:nguoi lao dong|nguoi|lao dong)(?: nuoc ngoai)?))? "
            rf"(?:se |phai |duoc )?(?:xu ly|ra sao|the nao|con hieu luc|co con)|(?:xu ly|hieu luc cua) {_CONTRACT}")
_SERVICE_PERIODS = (
    (r"thu viec", "Thời gian thử việc được tính vào tổng thời gian làm việc thực tế cho công ty."),
    (r"cu (?:di )?(?:hoc|dao tao)", "Thời gian học được tính nếu công ty cử người lao động đi học."),
    (r"thai san|om dau", "Thời gian nghỉ hưởng chế độ ốm đau, thai sản theo pháp luật về BHXH được tính."),
    (r"tai nan lao dong|benh nghe nghiep", "Thời gian nghỉ điều trị, phục hồi do tai nạn lao động, bệnh nghề nghiệp được tính "
     "khi công ty trả lương cho thời gian đó theo pháp luật về an toàn, vệ sinh lao động."),
    (r"nghia vu cong dan", "Thời gian nghỉ thực hiện nghĩa vụ công dân theo luật được tính khi công ty trả lương cho thời gian nghỉ."),
    (r"ngung viec", "Thời gian ngừng việc được tính khi nguyên nhân ngừng việc không do lỗi của người lao động."),
    (r"phep nam|nghi hang nam|nghi hang tuan|nghi le|nghi tet|nghi viec rieng", "Thời gian nghỉ hằng tuần, nghỉ lễ, "
     "nghỉ hằng năm và nghỉ việc riêng hưởng nguyên lương theo khoản 1 Điều 115 được tính vào thời gian làm việc thực tế."),
    (r"tam dinh chi", "Thời gian người lao động bị tạm đình chỉ công việc theo Điều 128 được tính."),
    (r"nhiem vu.{0,35}to chuc dai dien", "Thời gian thực hiện nhiệm vụ của tổ chức đại diện người lao động theo "
     "khoản 2, khoản 3 Điều 176 được tính."),
)


def contract_ending_ground(text: str, query: str) -> LookupTopic | None:
    if not re.search(_CONTRACT, text) or not re.search(rf"cham dut|can cu|ket thuc|{_OUTCOME}", text):
        return None
    if (_has_separate_requests(query) or re.search(r"tro cap|truoc (?:khi )?het han|don phuong|boi thuong|"
                                                   r"tam hoan|bao truoc|khieu nai|nghi (?:phep|thai san)|"
                                                   r"mang thai|chuyen thanh|thu tuc|ky tiep|van (?:di |tiep tuc )?lam|"
                                                   r"lam viec tiep|tien luong|cham tra|thanh toan|thong bao|van ban|ho so", text)):
        return None
    if _EXPIRY.search(text) and not re.search(r"giay phep|thu viec|hoan thanh cong viec", text):
        in_office = re.search(r"(?:ban lanh dao|can bo cong doan).{0,80}(?:trong|chua het) nhiem ky", text)
        guide = ("Nếu người lao động là thành viên ban lãnh đạo tổ chức đại diện người lao động tại cơ sở đang trong "
                 "nhiệm kỳ, công ty **phải gia hạn hợp đồng đến hết nhiệm kỳ** theo khoản 4 Điều 177. "
                 "Khoản 1 Điều 34 quy định đây là ngoại lệ đối với căn cứ hết hạn hợp đồng." if in_office else
                 "**Có. Khi hợp đồng lao động hết hạn, đây là căn cứ chấm dứt hợp đồng** theo khoản 1 Điều 34 "
                 "Bộ luật Lao động.\n\nNếu người lao động là thành viên ban lãnh đạo tổ chức đại diện người lao động "
                 "tại cơ sở đang trong nhiệm kỳ, công ty **phải gia hạn hợp đồng đến hết nhiệm kỳ** theo khoản 4 Điều 177.")
        ids = (f"{LABOR}#d34-k1", f"{LABOR}#d177-k4")
    elif re.search(r"hoan thanh (?:toan bo )?cong viec (?:da )?(?:ghi (?:trong|tai)|theo|trong) (?:hdld|hop dong)|"
                   rf"cong viec (?:cu the )?(?:theo|ghi trong) {_CONTRACT} (?:da |duoc )*hoan thanh", text):
        if re.search(r"khong hoan thanh|chua hoan thanh|mot phan|tung ngay|chi tieu", text):
            return None
        guide = ("**Có.** Khoản 2 Điều 34 Bộ luật Lao động cho phép hợp đồng chấm dứt khi người lao động "
                 "**đã hoàn thành công việc** mà hai bên giao kết. Nếu chỉ xong một nhiệm vụ trong khi công việc theo "
                 "hợp đồng vẫn còn, điều kiện này chưa được đáp ứng. Khi toàn bộ công việc đã hoàn thành, hai bên "
                 "không phải chứng minh bên kia có lỗi để áp dụng căn cứ chấm dứt này.")
        ids = (f"{LABOR}#d34-k2",)
    elif re.search(r"hai ben.{0,28}(?:thoa thuan|dong y|thong nhat) (?:ve )?(?:viec )?(?:cham dut|ket thuc)", text):
        if re.search(r"khong dong y|khong thoa thuan|bi ep|ep buoc|de nghi|im lang", text):
            return None
        guide = ("**Có.** Khoản 3 Điều 34 Bộ luật Lao động cho phép người lao động và công ty **thỏa thuận chấm dứt "
                 "hợp đồng**, kể cả trước ngày hết hạn. Khi hai bên cùng đồng ý, hai bên nên ghi rõ ngày làm việc cuối "
                 "cùng, những khoản còn phải thanh toán và việc bàn giao trong thỏa thuận.")
        ids = (f"{LABOR}#d34-k3",)
    elif re.search(r"ket an (?:phat )?tu|huong an treo|tu hinh|(?:toa an|bi) cam (?:lam|dam nhiem) (?:cong viec|nghe)", text):
        if re.search(r"tam (?:giu|giam)|khoi to|khang cao", text):
            return None
        actual_jail = (re.search(r"khong (?:duoc )?huong an treo", text)
                       and re.search(r"khong thuoc truong hop duoc tra tu do", text))
        lead = ("**Có. Với các điều kiện bạn nêu, hợp đồng chấm dứt khi bản án phạt tù có hiệu lực pháp luật** "
                "theo khoản 4 Điều 34 Bộ luật Lao động." if actual_jail else
                "Khoản 4 Điều 34 Bộ luật Lao động quy định việc chấm dứt hợp đồng theo bản án, quyết định của "
                "Tòa án đã có hiệu lực pháp luật.")
        guide = (lead + "\n\n"
                 "1. Khi người lao động bị kết án phạt tù, phải đối chiếu điều kiện không được hưởng án treo hoặc "
                 "không thuộc trường hợp được trả tự do theo khoản 5 Điều 328 Bộ luật Tố tụng hình sự.\n\n"
                 "2. Nếu người lao động bị kết án tử hình hoặc bị cấm làm chính công việc ghi trong hợp đồng, "
                 "đây cũng là căn cứ chấm dứt hợp đồng.")
        ids = (f"{LABOR}#d34-k4",)
    elif "truc xuat" in text and re.search(r"nuoc ngoai|quoc tich", text):
        guide = ("**Hợp đồng chấm dứt khi người lao động nước ngoài làm việc tại Việt Nam bị trục xuất** "
                 "theo khoản 5 Điều 34. Căn cứ là bản án, quyết định đã có hiệu lực pháp luật của Tòa án "
                 "hoặc quyết định trục xuất của cơ quan nhà nước có thẩm quyền.")
        ids = (f"{LABOR}#d34-k5",)
    elif re.search(r"(?:nguoi lao dong|nld|nguoi su dung lao dong|nsdld|chu su dung lao dong).{0,55}"
                   r"(?:chet|qua doi|mat tich|mat nang luc hanh vi dan su)", text):
        if re.search(r"nguoi than|than nhan|cha me|vo chong|giam doc|nguoi dai dien|bao hiem", text):
            return None
        individual = re.search(r"(?:nguoi su dung lao dong|nsdld|chu su dung lao dong) (?:la )?ca nhan", text)
        if not individual and re.search(r"nguoi su dung lao dong|nsdld", text):
            return None
        person, clause = ("người sử dụng lao động là cá nhân", 7) if individual else ("người lao động", 6)
        guide = (f"Theo khoản {clause} Điều 34 Bộ luật Lao động, **hợp đồng chấm dứt khi {person} chết**. "
                 f"Hợp đồng cũng chấm dứt khi Tòa án tuyên bố {person} mất năng lực hành vi dân sự, mất tích "
                 "hoặc đã chết. Việc mất liên lạc tự nó chưa đủ căn cứ để coi một người là đã bị tuyên bố mất tích.")
        ids = (f"{LABOR}#d34-k{clause}",)
    elif re.search(r"(?:cham dut|ngung) hoat dong|khong co nguoi dai dien theo phap luat", text):
        if not re.search(r"khong phai (?:la )?ca nhan|cong ty|doanh nghiep|to chuc", text):
            return None
        guide = ("Khoản 7 Điều 34 quy định hợp đồng chấm dứt khi người sử dụng lao động là tổ chức **chấm dứt hoạt động**. "
                 "Nếu vấn đề là không có người đại diện, phải có thông báo của cơ quan chuyên môn về đăng ký kinh doanh "
                 "thuộc UBND cấp tỉnh về việc không có người đại diện theo pháp luật và người được ủy quyền thực hiện "
                 "quyền, nghĩa vụ của người đại diện theo pháp luật.")
        ids = (f"{LABOR}#d34-k7",)
    elif re.search(r"ky luat (?:bang hinh thuc )?sa thai", text):
        if not re.search(r"dieu 34|(?:truong hop|can cu) cham dut|(?:hdld|hop dong) co cham dut", text):
            return None
        if re.search(r"tu y nghi|bo viec|trom cap|tham o|danh bac|khong hop|phat tien|tat ca|moi truong hop", text):
            return None
        guide = ("**Có. Một quyết định xử lý kỷ luật sa thải hợp pháp làm chấm dứt hợp đồng lao động** theo "
                 "khoản 8 Điều 34 Bộ luật Lao động. Công ty phải có căn cứ sa thải tại Điều 125 và làm đúng thủ tục "
                 "tại Điều 122, trong đó công ty phải chứng minh được lỗi của người lao động và lập biên bản xử lý kỷ luật.")
        ids = (f"{LABOR}#d34-k8", f"{LABOR}#d125", f"{LABOR}#d122-k1-a", f"{LABOR}#d122-k1-d")
    elif re.search(r"giay phep lao dong.{0,54}het (?:hieu luc|han|thoi han)", text):
        if re.search(r"mien giay phep|khong thuoc dien|cap lai|thu hoi|gia han|dieu chuyen", text):
            return None
        guide = ("**Hợp đồng lao động chấm dứt** khi giấy phép lao động của người nước ngoài làm việc tại Việt Nam "
                 "hết hiệu lực theo Điều 156. Khoản 12 Điều 34 Bộ luật Lao động quy định căn cứ này. Chẳng hạn, khi "
                 "giấy phép hết thời hạn thì giấy phép hết hiệu lực theo khoản 1 Điều 156.")
        ids = (f"{LABOR}#d34-k12", f"{LABOR}#d156-k1")
    else:
        return None
    return LookupTopic("contract_ending_ground", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def return_employment_records(text: str, query: str) -> LookupTopic | None:
    ending = re.search(r"cham dut|nghi viec|thoi viec|het han (?:hop dong|hdld)", text)
    insurance = re.search(r"xac nhan (?:qua trinh|thoi gian) dong|(?:chot|tra) (?:lai )?so (?:bhxh|bao hiem)", text)
    documents = re.search(r"giay to|ban (?:chinh|goc)|van bang", text)
    copies = re.search(r"ban sao|sao gui|sao chup", text)
    # A future return date in a request to retain originals does not establish that employment ended.
    until_exit = re.search(r"(?:den|toi) (?:khi|luc|ngay) (?:toi |em |minh |nhan vien )?(?:nghi|thoi) viec", text)
    if until_exit and re.search(r"\b(?:giu|cat|nop|giao)\b", text) and not re.search(r"phai tra|tra lai|doi lai", text):
        return None
    if not ending or not (insurance or documents or copies):
        return None
    if _has_separate_requests(query) or re.search(r"bao truoc|tro cap|thanh toan|tien luong|khieu nai|khoi kien|"
            r"xu phat|muc phat|boi thuong|cho muon|cap lai|mat so|cu tru|giay phep lao dong|"
            r"loai giay to|ho so (?:xin|huong|de nghi)|dieu kien huong", text):
        return None
    if not re.search(r"trach nhiem|nghia vu|phai (?:tra|lam|xac nhan|cung cap)|co (?:duoc|quyen)|"
                     r"yeu cau|tra (?:lai )?|chot so|chi phi|ai (?:tra|chiu)|xac nhan thoi gian dong", text):
        return None
    records = ("Công ty phải **hoàn tất thủ tục xác nhận thời gian bạn đã đóng BHXH và bảo hiểm thất nghiệp**, "
               "đồng thời trả lại cho bạn bản chính các giấy tờ công ty đã giữ (điểm a khoản 3 Điều 48 Bộ luật Lao động).")
    copy_right = ("Nếu bạn yêu cầu, công ty phải **cung cấp bản sao các tài liệu liên quan đến quá trình làm việc** "
                  "của bạn. Công ty chịu chi phí sao và gửi tài liệu theo điểm b khoản 3 Điều 48.")
    if copies and not insurance and not documents:
        guide, ids = copy_right, [f"{LABOR}#d48-k3-b"]
    else:
        guide = f"1. **Xác nhận bảo hiểm và trả giấy tờ.** {records}\n\n2. **Bản sao tài liệu.** {copy_right}"
        ids = [f"{LABOR}#d48-k3-a", f"{LABOR}#d48-k3-b"]
    if re.search(r"thoi han|may ngay|bao (?:lau|nhieu ngay)|\d+ ngay", text):
        guide += ("\n\nKhoản 3 Điều 48 không quy định riêng số ngày để hoàn tất các thủ tục trên. "
                  "Thời hạn 14 ngày làm việc tại khoản 1 Điều 48 áp dụng cho việc thanh toán các khoản tiền khi hợp đồng chấm dứt.")
        ids.append(f"{LABOR}#d48-k1")
    return LookupTopic("return_employment_records", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def termination_allowance_rule(text: str, query: str) -> LookupTopic | None:
    severance = "tro cap thoi viec" in text
    redundancy = "tro cap mat viec" in text
    if (not (severance or redundancy) or _has_separate_requests(query)
            or re.search(r"trieu|\d[., ]\d{3}|bao lau (?:phai|thi)|thanh toan|khieu nai|khoi kien|"
                         r"trai (?:phap )?luat|no luong|thoi hieu|tham quyen|nop (?:don|ho so)", text)):
        return None
    if re.search(r"thang le|lam tron|quy doi.{0,18}(?:thang|nam)", text) and not re.search(r"so tien|tien luong|bao nhieu tien", text):
        months = re.findall(r"\b(\d{1,2}) thang le\b", text)
        specific = ""
        if len(months) == 1 and 1 <= int(months[0]) < 12:
            equivalent = "1/2 năm" if int(months[0]) <= 6 else "01 năm"
            specific = f"**{int(months[0]):02d} tháng lẻ được tính bằng {equivalent} làm việc.** "
        guide = (specific + "Theo điểm c khoản 3 Điều 8 Nghị định 145/2020/NĐ-CP, công ty tính thời gian trả trợ cấp "
                 "thôi việc hoặc trợ cấp mất việc làm theo năm, mỗi 12 tháng là một năm. Đối với phần còn lẻ, "
                 "**từ 01 đến 06 tháng tính bằng 1/2 năm**, còn **trên 06 tháng tính bằng 01 năm**.")
        return LookupTopic("allowance_service_rounding", "", (), guide, applicability_query=query, exact_chunk_ids=(f"{DECREE}#d8-k3-c",))
    if re.search(r"tinh vao|lam viec thuc te|co (?:duoc )?tinh (?:khi|de)|thoi gian tinh tro cap", text):
        periods = [sentence for pattern, sentence in _SERVICE_PERIODS if re.search(pattern, text)]
        if periods:
            explanation = (" ".join(periods) if len(periods) == 1 else
                           "\n\n".join(f"{i}. {item}" for i, item in enumerate(periods, 1)))
            return LookupTopic("periods_for_termination_allowance", "", (), explanation +
                " Điểm a khoản 3 Điều 8 Nghị định 145/2020/NĐ-CP quy định cách xác định tổng thời gian này.\n\n"
                "Để tính thời gian cuối cùng được trả trợ cấp, công ty còn phải trừ thời gian đã tham gia bảo hiểm "
                "thất nghiệp và thời gian đã được công ty trả trợ cấp thôi việc hoặc trợ cấp mất việc làm.",
                applicability_query=query, exact_chunk_ids=(f"{DECREE}#d8-k3-a", f"{DECREE}#d8-k3"))
    if asks_allowance_wage_basis(text):
        named = [(46, "thôi việc")] if severance else []
        if redundancy:
            named.append((47, "mất việc làm"))
        event = " hoặc ".join(label for _, label in named)
        ids = [f"{LABOR}#d{article}-k3" for article, _ in named]
        guide = (f"Công ty lấy **tiền lương bình quân theo hợp đồng lao động của 06 tháng liền kề trước khi "
                 f"người lao động {event}** làm căn cứ tính trợ cấp.\n\n"
                 "Theo khoản 3 Điều 12 Thông tư 10/2020/TT-BLĐTBXH, tiền lương này gồm mức lương theo công việc "
                 "hoặc chức danh, các khoản phụ cấp bù đắp yếu tố về điều kiện lao động, tính chất phức tạp của "
                 "công việc, điều kiện sinh hoạt hoặc mức độ thu hút lao động mà mức lương chưa tính đủ, cùng các "
                 "khoản bổ sung có mức tiền cụ thể, trả thường xuyên trong mỗi kỳ lương.")
        ids.extend(("TT_10_2020#d12-k3", "TT_10_2020#d3-k5-b1", "TT_10_2020#d3-k5-c1"))
        if re.search(r"(?:nhieu|cac) (?:hop dong|hdld).{0,20}(?:ke tiep|lien tiep)|hop dong cuoi cung", text):
            guide += ("\n\nNếu người lao động làm việc theo nhiều hợp đồng kế tiếp theo khoản 2 Điều 20 Bộ luật "
                      "Lao động, công ty tính 06 tháng liền kề trước khi chấm dứt **hợp đồng cuối cùng**.")
            ids.append(f"{DECREE}#d8-k5-b")
        return LookupTopic("allowance_wage_basis", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))
    if severance and redundancy:
        return None
    name, article = ("trợ cấp thôi việc", 46) if severance else ("trợ cấp mất việc làm", 47)
    root = f"{LABOR}#d{article}"
    pay = ("Tiền lương dùng để tính trợ cấp là **tiền lương bình quân theo hợp đồng lao động của 06 tháng "
           "liền kề trước khi người lao động " + ("thôi việc" if severance else "mất việc làm") + "**.")
    years = ("Công ty lấy tổng thời gian người lao động đã làm việc thực tế cho mình, trừ thời gian đã tham gia "
             "bảo hiểm thất nghiệp và thời gian đã được công ty trả trợ cấp thôi việc hoặc trợ cấp mất việc làm.")
    if (severance and "don phuong cham dut" in text and re.search(r"nguoi su dung lao dong|nsdld|cong ty|doanh nghiep", text)
            and re.search(r"diem e khoan 1 dieu 36|tu y bo viec", text)
            and not re.search(r"sa thai|phep nam|tien luong|hoan tra|dieu 40", text)):
        specified = re.search(r"(?:theo|can cu(?: vao)?|thuoc) diem e khoan 1 dieu 36", text)
        declined = re.search(r"khong (?:thuoc|ap dung)|chua du|it hon|duoi 0?5 ngay|(?<!khong )co ly do chinh dang", text)
        lead = "**Không.** " if specified and not declined else ""
        guide = (lead + "Nếu công ty đơn phương chấm dứt hợp đồng đúng theo điểm e khoản 1 Điều 36 vì người lao động "
                 "tự ý bỏ việc **từ 05 ngày làm việc liên tục trở lên mà không có lý do chính đáng**, người lao động "
                 "**không được hưởng trợ cấp thôi việc**. Khoản 1 Điều 46 loại trừ chính trường hợp này.")
        ids = (root + "-k1", f"{LABOR}#d36-k1-e")
    elif (severance and re.search(r"du (?:dieu kien huong luong huu|tuoi nghi huu)|dang (?:huong|nhan) luong huu", text)
            and re.search(r"(?:huong|nhan|tra|duoc) tro cap thoi viec|tro cap thoi viec.*khong", text)
            and not re.search(r"tuoi nghi huu (?:la|bao nhieu)|ty le luong huu|muc luong huu|"
                              r"luong huu (?:bao nhieu|tinh the nao)|dong bhxh bao lau", text)):
        excluded = (re.search(r"du dieu kien huong luong huu|dang (?:huong|nhan) luong huu", text)
                    and not re.search(r"(?:chua|khong) (?:du dieu kien|dang (?:huong|nhan))", text))
        guide = ("**Không.** Theo khoản 1 Điều 46 Bộ luật Lao động, người lao động đã đủ điều kiện hưởng lương hưu "
                 "theo pháp luật về bảo hiểm xã hội thuộc trường hợp không được hưởng trợ cấp thôi việc, kể cả khi "
                 "đã làm việc thường xuyên từ đủ 12 tháng." if excluded else
                 "Khoản 1 Điều 46 loại trừ người lao động **đủ điều kiện hưởng lương hưu**. Chỉ riêng việc đủ tuổi nghỉ "
                 "hưu chưa xác định được điều kiện này. Nếu người lao động chưa đủ điều kiện hưởng lương hưu, công ty "
                 "vẫn phải xét căn cứ chấm dứt, thời gian làm việc và các điều kiện khác để trả trợ cấp thôi việc.")
        ids = (root + "-k1",)
    elif (re.search(r"(?:tong )?thoi gian (?:lam viec )?(?:de |duoc |dung de )?tinh tro cap|"
                    r"(?:tru di|loai tru|khau tru).{0,30}thoi gian", text)
          and not re.search(r"luong|moi nam|toi thieu", text)):
        guide, ids = years + f" Khoản 2 Điều {article} Bộ luật Lao động quy định cách tính này.", (root + "-k2",)
        service = re.findall(r"\b(?:lam viec|cong tac)(?: lien tuc| thuc te| thuong xuyen| tong cong| duoc)* (\d+) nam\b", text)
        insured = re.findall(r"\b(\d+) nam (?:da )?(?:dong|tham gia) (?:bao hiem that nghiep|bhtn)\b", text)
        if len(service) == len(insured) == 1 and 0 <= int(insured[0]) <= int(service[0]) and not re.search(
                r"thang le|nam ruoi|nam (?:va )?\d+ thang|ngoai tru|xap xi|uoc tinh", text):
            total, covered = int(service[0]), int(insured[0])
            guide = (f"Trong {total} năm làm việc, công ty phải trừ **{covered} năm đã tham gia bảo hiểm thất nghiệp**. "
                     f"Phần còn lại là **{total - covered} năm** nếu chưa được trả trợ cấp thôi việc hoặc mất việc cho "
                     "thời gian này và công ty chưa trả cùng lương khoản tương đương phần đóng bảo hiểm thất nghiệp. "
                     "Nếu công ty đã chi trả khoản tương đương theo quy định, thời gian tương ứng cũng phải trừ. "
                     f"Căn cứ là khoản 2 Điều {article} Bộ luật Lao động và điểm b khoản 3 Điều 8 Nghị định 145/2020/NĐ-CP.")
            ids += (f"{DECREE}#d8-k3-b",)
            if severance:
                guide += (" Nếu người lao động đủ điều kiện hưởng theo khoản 1 Điều 46, mỗi năm được tính trợ cấp "
                          "tương ứng với nửa tháng tiền lương.")
                ids += (root + "-k1",)
    elif (re.search(r"muc (?:tro cap|huong)|moi nam lam viec|cong thuc", text)
          and re.search(r"du (?:dieu kien|12 thang)|co ban|moi nam|dieu (?:46|47)", text)):
        if severance:
            guide = ("Khi đủ điều kiện hưởng, **mỗi năm làm việc được tính trợ cấp thì người lao động nhận "
                     "1/2 tháng tiền lương** theo khoản 1 Điều 46 Bộ luật Lao động.")
        else:
            guide = ("Khi đủ điều kiện hưởng, **mỗi năm làm việc được tính trợ cấp thì người lao động nhận "
                     "01 tháng tiền lương, nhưng tổng trợ cấp ít nhất bằng 02 tháng tiền lương** theo khoản 1 Điều 47.")
        guide += f"\n\n1. **Thời gian tính {name}.** {years}\n\n2. **Tiền lương làm căn cứ.** {pay}"
        ids = (root + "-k1", root + "-k2", root + "-k3")
    else:
        return None
    return LookupTopic("termination_allowance_rule", "", (), guide, applicability_query=query, exact_chunk_ids=ids)
