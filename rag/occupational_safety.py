"""Answer workplace safety questions from the applicable duty, actor and accident severity."""
from __future__ import annotations

import re

from rag.context_builder import ContextBuilder
from rag.conversational import fold_accents, fold_vietnamese
from rag.statutory_lookup import LookupTopic, _has_separate_requests

SAFETY = "L_84_2015"


def accident_authority(text: str, query: str) -> LookupTopic | None:
    if ("tai nan" not in text or not re.search(r"tham quyen|cap nao|doan dieu tra.{0,45}truong hop nao|ai dieu tra", text)
            or re.search(r"thoi (?:han|gian)|gia han|bien ban|khai bao|khong theo hop dong|bao nhieu ngay|bao hiem", text)):
        return None
    local = bool(re.search(r"doan dieu tra.{0,30}cap co so|thuong nhe|mot (?:nguoi|lao dong) bi thuong nang", text))
    severe = bool(re.search(r"chet nguoi|tu vong|hai nguoi|0?2 nguoi|cap tinh|cap trung uong", text))
    if not (local or severe):
        return None
    sections = []
    ids = []
    if local:
        sections.append("**Đoàn điều tra cấp cơ sở** do người sử dụng lao động thành lập để điều tra tai nạn làm người "
                        "lao động thuộc quyền quản lý bị thương nhẹ hoặc làm một người bị thương nặng, trừ vụ thuộc "
                        "thẩm quyền của cấp trên hoặc cơ quan điều tra theo pháp luật chuyên ngành (khoản 1 Điều 35).")
        ids.append(f"{SAFETY}#d35-k1")
    if severe:
        sections.append("**Thông thường, Đoàn điều tra tai nạn lao động cấp tỉnh điều tra** khi tai nạn làm chết người "
                        "hoặc làm từ hai người lao động bị thương nặng trở lên (khoản 2 Điều 35 Luật An toàn, vệ sinh lao động).")
        sections.append("**Cấp trung ương** có thể thành lập đoàn để điều tra vụ có tính chất nghiêm trọng hoặc khi "
                        "mức độ phức tạp vượt khả năng xử lý của đoàn cấp tỉnh, và có thể điều tra lại vụ thuộc thẩm quyền cấp tỉnh (khoản 3).")
        sections.append("Với vụ việc thuộc các lĩnh vực được liệt kê ở điểm c khoản 1 Điều 34, chẳng hạn vận tải "
                        "đường sắt hoặc hàng không, cơ quan có thẩm quyền điều tra theo pháp luật chuyên ngành và "
                        "pháp luật lao động (khoản 4 Điều 35).")
        ids += [f"{SAFETY}#d35-k2", f"{SAFETY}#d35-k3", f"{SAFETY}#d35-k4", f"{SAFETY}#d34-k1-c"]
    guide = sections[0] if len(sections) == 1 else "\n\n".join(f"{n}. {s}" for n, s in enumerate(sections, 1))
    return LookupTopic("accident_investigation_authority", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def serious_accident_notice(text: str, query: str) -> LookupTopic | None:
    if ("tai nan" not in text or not re.search(r"khai bao|bao ngay|bao cho|phai lam gi ngay|thong bao cho", text)
            or re.search(r"khong theo hop dong|gia dinh nan nhan|nguoi chung kien|nguoi phat hien|khai bao dinh ky|phong xa|khai thac dau khi|"
                         r"duong sat|duong thuy|duong bo|hang khong|vu trang|dieu tra lai", text)):
        return None
    fatal = bool(re.search(r"chet nguoi|tu vong|thiet mang", text))
    multiple = bool(re.search(r"(?:hai|0?2) (?:nguoi|lao dong).{0,25}thuong nang|thuong nang.{0,18}(?:hai|0?2) nguoi", text))
    urgent_method = "dac biet nghiem trong" in text and re.search(r"bang cach nao|phuong (?:thuc|tien)|bao ngay|khai bao ngay", text)
    if not (fatal or multiple or urgent_method):
        return None
    from rag.legal_time import query_event_time
    event = query_event_time(query)
    if not ("2025-07-01" <= event.start.isoformat() and event.end.isoformat() <= "2027-02-28"):
        return None
    guide = ("1. **Doanh nghiệp phải báo ngay bằng cách nhanh nhất** cho Sở Nội vụ nơi xảy ra tai nạn nếu có người "
             "chết hoặc có từ hai người lao động bị thương nặng. Doanh nghiệp có thể báo trực tiếp, gọi điện thoại, "
             "gửi fax, công điện hoặc thư điện tử theo điểm a khoản 1 Điều 10 Nghị định 39/2016/NĐ-CP.\n\n"
             "2. **Nếu có người chết**, doanh nghiệp đồng thời phải báo ngay cho **Công an cấp xã nơi xảy ra tai nạn**. "
             "Điểm b khoản 1 Điều 34 Luật An toàn, vệ sinh lao động gắn nghĩa vụ báo đồng thời này với trường hợp chết người. "
             "Khoản 1 Điều 42 và khoản 1 Điều 45 Nghị định 129/2025/NĐ-CP xác định cơ quan tiếp nhận.")
    return LookupTopic("serious_accident_notice", "", (), guide, applicability_query=query,
                       exact_chunk_ids=(f"{SAFETY}#d34-k1-b", "ND_39_2016#d10-k1-a", "ND_129_2025#d42-k1", "ND_129_2025#d45-k1"))


def accident_employer_payment(text: str, query: str) -> LookupTopic | None:
    workplace_event = bool(re.search(r"tai nan|benh nghe nghiep", text))
    employer_liability = "suy giam" in text and "nguoi su dung lao dong" in text
    if (not (workplace_event or employer_liability)
            or not re.search(r"boi thuong|tro cap", text)
            or re.search(r"bao hiem|quy (?:bao hiem|tai nan)|mot lan|hang thang|tien vien|"
                         r"luong (?:co so|tham chieu)|truy linh|bao lau|thoi han|khoi kien|trieu dong|tien bao nhieu dong", text)):
        return None
    high = bool(re.search(r"\b81 (?:phan tram )?(?:kha nang lao dong )?tro len\b", text))
    lower_band = re.search(r"\b5 (?:phan tram )?(?:den|toi) 10\b", text)
    fault = (re.search(r"hoan toan do loi|do loi cua chinh", text)
             and not re.search(r"khong (?:phai )?hoan toan do loi", text))
    if fault and "tro cap" in text:
        guide = ("**Có.** Khi tai nạn lao động do chính người lao động gây ra, doanh nghiệp phải trợ cấp **ít nhất "
                 "40% mức bồi thường tương ứng với tỷ lệ suy giảm khả năng lao động** theo khoản 5 Điều 38 Luật An toàn, "
                 "vệ sinh lao động. Khoản 4 quy định mức bồi thường dùng làm căn cứ tính.\n\n"
                 "Điều 40 loại trừ ba nguyên nhân cụ thể: mâu thuẫn cá nhân không liên quan đến công việc, người lao động "
                 "cố ý tự hủy hoại sức khỏe hoặc sử dụng ma túy, chất gây nghiện khác trái pháp luật.")
        refs = ("d38-k5", "d38-k4-a", "d38-k4-b", "d40-k1-a", "d40-k1-b", "d40-k1-c")
    elif "boi thuong" in text and (lower_band or high) and not fault:
        if high:
            guide = ("Nếu tai nạn lao động không hoàn toàn do lỗi của người lao động hoặc người lao động mắc bệnh nghề nghiệp, "
                     "doanh nghiệp phải bồi thường **ít nhất 30 tháng tiền lương** khi mức suy giảm khả năng lao động từ 81% "
                     "trở lên. Nếu người lao động chết do tai nạn lao động hoặc bệnh nghề nghiệp thuộc trường hợp này, thân nhân "
                     "được nhận mức bồi thường đó (điểm b khoản 4 Điều 38 Luật An toàn, vệ sinh lao động).")
            refs = ("d38-k4", "d38-k4-b")
        else:
            guide = ("Với mức suy giảm từ 5% đến 10%, **doanh nghiệp phải bồi thường ít nhất 1,5 tháng tiền lương** nếu "
                     "tai nạn lao động không hoàn toàn do lỗi của người lao động. Mức này cũng áp dụng với người mắc bệnh nghề nghiệp. "
                     "Từ 11% đến 80%, mỗi điểm phần trăm tăng thêm được cộng 0,4 tháng tiền lương theo điểm a khoản 4 Điều 38 "
                     "Luật An toàn, vệ sinh lao động.")
            refs = ("d38-k4", "d38-k4-a")
        if not re.search(r"khong (?:phai )?(?:hoan toan )?do loi|vo loi", text):
            guide += ("\n\nNếu tai nạn xảy ra hoàn toàn do lỗi của chính người lao động, doanh nghiệp phải trả **trợ cấp "
                      "ít nhất bằng 40% mức bồi thường tương ứng** theo khoản 5 Điều 38, trừ các trường hợp bị loại "
                      "khỏi chế độ tại Điều 40.")
            refs += ("d38-k5", "d40-k1-a", "d40-k1-b", "d40-k1-c")
    else:
        return None
    return LookupTopic("accident_employer_payment", "", (), guide, applicability_query=query,
                       exact_chunk_ids=tuple(f"{SAFETY}#{ref}" for ref in refs))


def impairment_payment_form(query: str) -> tuple[str, tuple[str, ...]] | None:
    """Identify the statutory band from the assessed percentages, excluding dates and amounts."""
    wording = fold_accents(query)
    percentages = [float(value.replace(",", ".")) for value in re.findall(r"(\d+(?:[.,]\d+)?)\s*(?:%|phan tram)", wording)]
    lower = re.search(r"\b(?:tu|khoang) (\d+)\s*(?:den|toi|[-–])\s*\d+\s*%", wording)
    if lower:
        percentages.append(float(lower[1]))
    if any(p < 0 or p > 100 for p in percentages) or re.search(r"duoi|chua (?:du|den)|tren 30\b", wording):
        return None
    once = "Với mức suy giảm khả năng lao động từ 5% đến 30%, người lao động được hưởng **trợ cấp một lần** theo khoản 1 Điều 48."
    monthly = "Với mức suy giảm khả năng lao động từ 31% trở lên, người lao động được hưởng **trợ cấp hằng tháng** theo khoản 1 Điều 49."
    if not percentages or min(percentages) >= 5 and min(percentages) <= 30 and max(percentages) >= 31:
        return f"1. {once}\n\n2. {monthly}", ("d48-k1", "d49-k1")
    if min(percentages) >= 31:
        return monthly, ("d49-k1",)
    if min(percentages) >= 5 and max(percentages) <= 30 and not re.search(r"tro len|cao hon", wording):
        return once, ("d48-k1",)
    return None


def occupational_disease_benefit(text: str, query: str) -> LookupTopic | None:
    # The fund covers both events. Its name alone does not identify what happened to the worker.
    case = re.sub(r"(?:quy )?(?:bao hiem )?tai nan lao dong (?:va )?benh nghe nghiep", "", text)
    if ("benh nghe nghiep" not in case or re.search(r"tai nan|boi thuong|muc phat|luong (?:co so|tham chieu)|"
                                                   r"ho so|thoi han|chuyen tuyen|chi phi giam dinh", case)):
        return None
    if re.search(r"nghi huu|chuyen (?:nghe|cong viec)|khong con lam", case) and re.search(r"phat hien|mac benh", case):
        guide = ("Người đã nghỉ hưu hoặc đã chuyển khỏi công việc có nguy cơ mắc bệnh nghề nghiệp vẫn có thể được "
                 "giám định để xét chế độ. Theo khoản 2 Điều 46 Luật An toàn, vệ sinh lao động, bệnh phải thuộc danh mục "
                 "do Bộ trưởng Bộ Y tế ban hành và được phát hiện trong thời gian quy định. Để hưởng chế độ, mức suy giảm "
                 "khả năng lao động do chính bệnh đó phải từ 5% trở lên theo khoản 1 Điều 46.")
        refs = ("d46-k2", "d46-k1-a", "d46-k1-b")
    elif ("tro cap" in case and re.search(r"hinh thuc|mot lan hay hang thang|hang thang hay mot lan", case)
          and not re.search(r"muc tien|tien luong|bao nhieu tien|thoi diem|bat dau|bao lau|nam dong", case)):
        form = impairment_payment_form(query)
        if not form:
            return None
        guide, refs = form
        guide += "\n\nTheo khoản 1 Điều 46 Luật An toàn, vệ sinh lao động, người tham gia bảo hiểm phải mắc bệnh thuộc danh mục bệnh nghề nghiệp và chính bệnh đó gây ra mức suy giảm."
        refs += ("d46-k1-a", "d46-k1-b")
    elif "giam dinh" in case and re.search(r"dieu tri on dinh|con di chung|benh tai phat", case):
        guide = ("Người lao động có thể được giám định mức suy giảm khả năng lao động. **Nếu đây là lần mắc bệnh đầu "
                 "tiên**, sau khi điều trị ổn định họ phải còn di chứng ảnh hưởng đến sức khỏe. **Nếu bệnh tái phát**, "
                 "họ được giám định lại sau khi đã điều trị ổn định (điểm a, b khoản 1 Điều 47 Luật An toàn, vệ sinh lao động).")
        refs = ("d47-k1-a", "d47-k1-b")
    elif (re.search(r"toi thieu|tu bao nhieu|bao nhieu phan tram|dieu kien.{0,55}huong", case)
          and "suy giam" in case and not re.search(r"hang thang|mot lan|tien luong|\d+ (?:thang|nam) dong", case)):
        guide = ("**Mức suy giảm khả năng lao động tối thiểu là 5%.** Người tham gia bảo hiểm tai nạn lao động, bệnh nghề "
                 "nghiệp được hưởng chế độ nếu mắc bệnh thuộc danh mục do Bộ trưởng Bộ Y tế ban hành và chính bệnh đó "
                 "làm suy giảm khả năng lao động từ 5% trở lên (điểm a, b khoản 1 Điều 46 Luật An toàn, vệ sinh lao động).")
        refs = ("d46-k1-a", "d46-k1-b")
    else:
        return None
    return LookupTopic("occupational_disease_benefit", "", (), guide, applicability_query=query,
                       exact_chunk_ids=tuple(f"{SAFETY}#{ref}" for ref in refs))


def training_group(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    if not re.search(r"nhom huan luyen|huan luyen (?:an toan .{0,35})?nhom|thuoc nhom (?:may|nao)", text):
        return None
    if re.search(r"thoi gian|bao nhieu gio|bao lau|tan suat|chi phi|kinh phi|cap lai|muc phat", text):
        return None
    base = "VBHN_2279_2023#d17-k"
    residual = re.search(r"khong thuoc.{0,60}nghiem ngat|khong lam (?:cong viec|cong tac).{0,40}nghiem ngat", text)
    if residual:
        guide = ("Cần biết thêm người này có giữ chức vụ thuộc nhóm 1, làm công tác y tế (nhóm 5) hay là an toàn, "
                 "vệ sinh viên (nhóm 6) hay không. **Nếu không thuộc các nhóm 1, 3, 5, 6 thì họ thuộc nhóm 4**, "
                 "bao gồm cả người học nghề, tập nghề, thử việc để làm việc cho doanh nghiệp. Đây là khoản 4 Điều 17 "
                 "Nghị định 44/2016/NĐ-CP theo khoản 5 Điều 1 Nghị định 140/2018/NĐ-CP.")
        ids = tuple(f"{base}{group}" for group in (4, 1, 5, 6))
    else:
        roles = ((6, r"an toan ve sinh vien"), (5, r"cong tac y te|nhan vien y te"),
                 (2, r"chuyen trach|ban chuyen trach|truc tiep giam sat"),
                 (1, r"quan ly phu trach|nguoi dung dau|quan doc|cap pho"),
                 (3, r"(?:cong viec|nghe).{0,24}yeu cau nghiem ngat"))
        matches = [group for group, pattern in roles if re.search(pattern, text)]
        if len(matches) != 1 or re.search(r"khong (?:lam|giu|phai la)|dong thoi", text):
            return None
        group = matches[0]
        row = builder._get_chunk_by_id(f"{base}{group}")
        if not row or ": " not in row["content"]:
            return None
        scope = row["content"].split(": ", 1)[1].strip()
        guide = (f"Người thực hiện công việc bạn nêu thuộc **nhóm {group}** theo khoản {group} Điều 17 "
                 f"Nghị định 44/2016/NĐ-CP đã được sửa đổi bởi Nghị định 140/2018/NĐ-CP.")
        if group == 1:
            guide += "\n\nNhóm này gồm " + scope[:1].lower() + scope[1:]
        elif group == 2:
            guide += " Nhóm này gồm người làm công tác an toàn chuyên trách, bán chuyên trách và người trực tiếp giám sát an toàn tại nơi làm việc."
        ids = (row["chunk_id"],)
        if group == 6:
            guide += (" Ngoài nội dung an toàn, vệ sinh lao động đã được huấn luyện, an toàn, vệ sinh viên "
                      "được học bổ sung về kỹ năng và phương pháp hoạt động của mình trong **ít nhất 4 giờ** "
                      "(khoản 6 Điều 18 và khoản 5 Điều 19 Nghị định 44/2016/NĐ-CP).")
            ids += ("ND_44_2016#d18-k6", "ND_44_2016#d19-k5")
        elif group == 3:
            guide += ("\n\nDoanh nghiệp phải tổ chức huấn luyện và cấp thẻ an toàn cho người lao động sau khi họ "
                      "được kiểm tra đạt yêu cầu, trước khi bố trí làm công việc này (khoản 2 Điều 14 Luật An toàn, vệ sinh lao động).")
            ids += (f"{SAFETY}#d14-k2", "ND_44_2016#d24-k2-a")
    return LookupTopic("occupational_training_group", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def accident_investigation_deadline(query: str, builder: ContextBuilder) -> LookupTopic | None:
    text = fold_vietnamese(query)
    if ("tai nan" not in text or "dieu tra" not in text
            or not re.search(r"thoi (?:han|gian)|bao lau|may ngay|bao nhieu ngay|gia han", text)
            or re.search(r"giao thong|dieu tra lai|khieu nai|to cao|khoi to|chi phi|boi thuong|bao hiem|tro cap|"
                         r"nop bien ban|gui (?:bien ban|bao cao)|tham quyen|ai (?:dieu tra|thanh lap)", text)):
        return None
    root = f"{SAFETY}#d35-k6"
    references = []
    limits = {}
    for point in "abcd":
        cid = f"{root}-{point}"
        row = builder._get_chunk_by_id(cid)
        if not row:
            return None
        numbers = re.findall(r"không quá (\d+ ngày)", row["content"].split("\n", 1)[0], re.I)
        if len(numbers) != (2 if point == "d" else 1):
            return None
        limits[point] = numbers
    heavy = bool(re.search(r"(?:thuong|chan thuong) nang", text))
    count = re.search(r"\b(mot|hai|ba|bon|\d+) (?:nguoi|lao dong|cong nhan)(?: lao dong)? (?:bi )?(?:thuong|chan thuong) nang|"
                      r"(?:thuong|chan thuong) nang (?:tu )?(mot|hai|ba|bon|\d+) (?:nguoi|lao dong|cong nhan)", text)
    number = (count[1] or count[2]).lstrip("0") if count else ""
    light = bool(re.search(r"thuong nhe|chan thuong nhe", text))
    fatal = bool(re.search(r"chet nguoi|tu vong|thiet mang", text))
    if re.search(r"khong (?:chet|tu vong|bi thuong)|chua (?:ro|xac dinh)|\d+\s*[%/]", text):
        return None
    single_heavy = number in ("mot", "1") and not re.search(r"(?:tro len|it nhat|nhieu hon)", text)
    if sum((light, heavy, fatal)) > 1 or (heavy and (not number or number in ("mot", "1") and not single_heavy)):
        points = "abcd"
    elif light:
        points = "a"
    elif heavy:
        points = "b" if single_heavy else "c"
    elif fatal or re.search(r"giam dinh ky thuat|giam dinh phap y", text):
        points = "d"
    else:
        points = "abcd"
    labels = {"a": "Vụ tai nạn làm người lao động bị thương nhẹ", "b": "Vụ tai nạn làm một người bị thương nặng",
              "c": "Vụ tai nạn làm từ hai người bị thương nặng trở lên", "d": "Vụ tai nạn chết người"}
    parts = []
    for point in points:
        references.append(f"{root}-{point}")
        sentence = f"{labels[point]} có thời hạn điều tra **không quá {limits[point][0]}**."
        if point == "d":
            sentence += f" Khi cần giám định kỹ thuật hoặc giám định pháp y, thời hạn là **không quá {limits['d'][1]}**."
        parts.append(sentence)
    guide = parts[0] if len(parts) == 1 else "\n\n".join(f"{n}. {s}" for n, s in enumerate(parts, 1))
    guide += ("\n\nKhoản 6 Điều 35 Luật An toàn, vệ sinh lao động tính thời hạn từ lúc nhận tin báo, khai báo "
              "tai nạn đến khi công bố biên bản điều tra.")
    if points != "a" or "gia han" in text:
        references.append(f"{root}-d")
        if points == "a":
            guide += " Quy định gia hạn tại khoản này chỉ áp dụng cho các trường hợp ở điểm b, c và d."
        else:
            guide += (" Nếu vụ việc thuộc điểm b, c hoặc d và có tình tiết phức tạp, Trưởng đoàn phải báo cáo và "
                      "được người ra quyết định thành lập Đoàn đồng ý. Chỉ được gia hạn **một lần**, tối đa bằng "
                      "thời hạn ban đầu của trường hợp đó" + (f", tức **{limits[points][0]}**" if points in ("b", "c") else "") + ".")
    return LookupTopic("work_accident_investigation_time", "", (), guide, applicability_query=query,
                       exact_chunk_ids=tuple(dict.fromkeys(references)))


def workplace_safety_rule(query: str, builder: ContextBuilder) -> LookupTopic | None:
    text = fold_vietnamese(query)
    if (not re.search(r"tai nan|benh nghe nghiep|an toan|kiem dinh|quan trac|kham suc khoe|phuong tien bao ve|yeu to co hai|huan luyen|roi bo noi lam viec|suy giam.{0,35}kha nang lao dong", text)
            or re.search(r"muc phat|xu phat|phat tien bao nhieu|khoi kien|thoi hieu|thai san|"
                         r"penalty|giam tru|khieu nai", text)):
        return None
    if "nghi huu" in text:
        return None if _has_separate_requests(query) else occupational_disease_benefit(text, query)
    if "dieu tra" in text:
        return accident_investigation_deadline(query, builder) or accident_authority(text, query)
    if _has_separate_requests(query):
        return None
    group = training_group(text, query, builder)
    if group:
        return group
    notice = serious_accident_notice(text, query) or occupational_disease_benefit(text, query) or accident_employer_payment(text, query)
    if notice:
        return notice
    danger = bool(re.search(r"nguy co|de doa|mat an toan", text))
    if ("huan luyen" in text and re.search(r"chi ky|ky khong|ky xac nhan hinh thuc|ky thay", text)
            and not re.search(r"the thao|quan su|ky nang ban hang|phong chay|lai xe|hang khong", text)):
        guide = ("**Nếu đây là huấn luyện an toàn, vệ sinh lao động, công ty phải tổ chức huấn luyện thực tế.** "
                 "Chữ ký xác nhận không thay thế nghĩa vụ hướng dẫn, huấn luyện theo điểm b khoản 2 Điều 7 Luật An toàn, "
                 "vệ sinh lao động. Với công việc có yêu cầu nghiêm ngặt, người lao động phải được huấn luyện, "
                 "kiểm tra đạt yêu cầu và được cấp thẻ an toàn trước khi nhận việc (khoản 2 Điều 14 của Luật và "
                 "điểm a khoản 2 Điều 24 Nghị định 44/2016/NĐ-CP).")
        ids = (f"{SAFETY}#d7-k2-b", f"{SAFETY}#d14-k2", "ND_44_2016#d24-k2-a")
        from rag.legal_time import assess_source, query_event_time
        sanction = builder._get_chunk_by_id("ND_283_2026#d36-k1")
        if sanction and assess_source(sanction, query_event_time(query))[0]:
            guide += ("\n\nCông ty có thể bị phạt khi không tổ chức huấn luyện theo quy định hoặc thỏa thuận nhận "
                      "kết quả dù đơn vị được thuê không huấn luyện (khoản 1 Điều 36 Nghị định 283/2026/NĐ-CP).")
            ids += (sanction["chunk_id"],)
    elif ("kiem dinh" in text and re.search(r"thiet bi|may|vat tu|kiem dinh ky thuat an toan", text)
            and not re.search(r"thoi han|phi cap giay|le phi|gia han|co quan nao|duoc kiem dinh bao lau", text)):
        if re.search(r"sua chua lon|cai tao|dau hieu bat thuong|hoan cai", text) and re.search(r"kiem dinh lai|kiem dinh bat thuong", text):
            guide = ("**Doanh nghiệp phải xác định loại thiết bị và đối chiếu quy trình kiểm định áp dụng cho thiết bị đó.** "
                     "Khoản 1 Điều 31 Luật An toàn, vệ sinh lao động quy định kiểm định lần đầu và định kỳ đối với "
                     "máy, thiết bị có yêu cầu nghiêm ngặt. Khi việc sửa chữa, cải tạo thuộc trường hợp kiểm định bất thường "
                     "theo quy trình của thiết bị, doanh nghiệp phải tổ chức kiểm định lại trước khi vận hành. Tổ chức kiểm định "
                     "phải tuân thủ quy trình theo điểm b khoản 3 Điều 32.\n\n"
                     "Nếu thiết bị có dấu hiệu gây nguy cơ tai nạn hoặc sự cố nghiêm trọng, doanh nghiệp phải cho dừng ngay. "
                     "Chỉ được vận hành trở lại sau khi đã khắc phục nguy cơ (điểm a khoản 2 Điều 19).")
            ids = (f"{SAFETY}#d31-k1", f"{SAFETY}#d32-k3-b", f"{SAFETY}#d19-k2-a")
        elif re.search(r"chi phi|ai (?:phai )?tra tien", text):
            guide = ("**Cơ sở sản xuất, kinh doanh sử dụng thiết bị phải trả chi phí kiểm định kỹ thuật an toàn lao động.** "
                     "Khoản 5 Điều 45 Nghị định 44/2016/NĐ-CP cho phép cơ sở hạch toán khoản chi này vào chi phí sản xuất, kinh doanh.")
            ids = ("ND_44_2016#d45-k5",)
        elif re.search(r"cung cap dich vu|to chuc kiem dinh|giay chung nhan du dieu kien", text) and "giay chung nhan" in text:
            guide = ("**Tổ chức muốn cung cấp dịch vụ kiểm định kỹ thuật an toàn lao động phải đáp ứng điều kiện hoạt động "
                     "và được cấp giấy chứng nhận cho phạm vi kiểm định của mình.** Khoản 3 Điều 31 Luật An toàn, vệ sinh "
                     "lao động và khoản 1 Điều 4 Nghị định 44/2016/NĐ-CP (đã sửa đổi) quy định việc cấp chứng nhận và "
                     "các điều kiện về thiết bị, kiểm định viên, người phụ trách kỹ thuật.")
            ids = (f"{SAFETY}#d32-k3-a", f"{SAFETY}#d31-k3", "ND_44_2016#d4-k1-a", "ND_44_2016#d4-k1-b", "ND_44_2016#d4-k1-c")
        elif "nghiem ngat" in text and re.search(r"tu (?:kiem dinh|xac nhan|chung nhan|tuyen bo)|khong co chuc nang kiem dinh", text):
            guide = ("**Đơn vị sử dụng thiết bị không được tự công nhận kết quả kiểm định chỉ vì mình là chủ thiết bị.** "
                     "Theo khoản 1 Điều 31 Luật An toàn, vệ sinh lao động, máy, thiết bị có yêu cầu nghiêm ngặt phải do tổ chức "
                     "hoạt động kiểm định kỹ thuật an toàn lao động kiểm định. Theo khoản 1 và điểm a khoản 3 Điều 32, "
                     "tổ chức đó chỉ được thực hiện kiểm định trong phạm vi và đối tượng ghi trên giấy chứng nhận. "
                     "Nếu đơn vị của bạn chưa có giấy chứng nhận phù hợp, đơn vị phải thuê tổ chức đủ điều kiện.")
            ids = (f"{SAFETY}#d31-k1", f"{SAFETY}#d32-k1", f"{SAFETY}#d32-k3-a")
        elif "nghiem ngat" in text and re.search(r"dua vao|van hanh|truoc|dinh ky", text):
            guide = ("**Máy, thiết bị và vật tư thuộc loại có yêu cầu nghiêm ngặt về an toàn lao động phải được kiểm định "
                     "trước khi đưa vào sử dụng và kiểm định định kỳ trong quá trình sử dụng.** Tổ chức hoạt động kiểm định "
                     "kỹ thuật an toàn lao động thực hiện việc này. Đơn vị sử dụng không thể tự xác nhận đạt nếu không "
                     "có chức năng kiểm định (khoản 1 Điều 31 và khoản 3 Điều 12 Luật An toàn, vệ sinh lao động).")
            ids = (f"{SAFETY}#d31-k1", f"{SAFETY}#d12-k3")
        else:
            return None
    elif (danger and re.search(r"buoc|ep|tu choi|roi (?:bo )?noi lam viec", text)
            and re.search(r"tiep tuc|tro lai|roi (?:bo )?noi lam viec|tu choi lam", text)
            and not re.search(r"boi thuong|tro cap|muc suy giam|tham quyen dieu tra|giay phep|gio lam them", text)):
        guide = ("**Công ty không được ép người lao động tiếp tục làm việc hoặc trở lại làm việc** khi nguy cơ tai nạn "
                 "đe dọa nghiêm trọng tính mạng hoặc sức khỏe của họ (điểm c khoản 2 Điều 7 Luật An toàn, vệ sinh lao động).\n\n"
                 "Khi thấy rõ nguy cơ này, người lao động theo hợp đồng có quyền từ chối công việc hoặc rời nơi làm việc, "
                 "vẫn được trả đủ lương và không bị coi là vi phạm kỷ luật. Họ phải báo ngay cho người quản lý trực tiếp. "
                 "Họ chỉ tiếp tục làm việc khi người quản lý trực tiếp và người phụ trách an toàn đã khắc phục nguy cơ "
                 "(điểm đ khoản 1 Điều 6).")
        ids = (f"{SAFETY}#d7-k2-c", f"{SAFETY}#d6-k1-đ", f"{SAFETY}#d19-k2-a")
        if not re.search(r"\b(?:buoc|ep)\b", text):
            guide = ("**Có. Nếu thấy rõ nguy cơ tai nạn đe dọa nghiêm trọng tính mạng hoặc sức khỏe của mình, "
                     "người lao động theo hợp đồng được từ chối công việc hoặc rời nơi làm việc, vẫn hưởng đủ lương "
                     "và không bị coi là vi phạm kỷ luật.** Họ phải báo ngay cho người quản lý trực tiếp. Người lao động "
                     "chỉ tiếp tục làm việc khi người quản lý trực tiếp và người phụ trách an toàn đã khắc phục nguy cơ "
                     "(điểm đ khoản 1 Điều 6 Luật An toàn, vệ sinh lao động).")
    elif ("yeu to nguy hiem" in text and "thong tin" in text and "huan luyen" in text
            and not re.search(r"thuoc nhom|tan suat|bao nhieu|dinh ky|can bo quan ly", text)):
        guide = ("Người lao động theo hợp đồng **có quyền được biết đầy đủ các yếu tố nguy hiểm, yếu tố có hại tại nơi "
                 "làm việc và cách phòng tránh**. Doanh nghiệp phải tổ chức hướng dẫn, huấn luyện an toàn, vệ sinh lao động "
                 "cho họ theo điểm b khoản 1 Điều 6 và điểm b khoản 2 Điều 7 Luật An toàn, vệ sinh lao động.")
        ids = (f"{SAFETY}#d6-k1-b", f"{SAFETY}#d7-k2-b")
    elif ("an toan" in text and re.search(r"lay y kien|tham khao y kien|tham van", text)
            and re.search(r"noi quy|quy trinh|bien phap|ke hoach", text) and not re.search(r"quan trac|su co|hoi dong", text)):
        guide = ("Khi xây dựng kế hoạch, nội quy, quy trình hoặc biện pháp bảo đảm an toàn, vệ sinh lao động, "
                 "**công ty phải lấy ý kiến Ban chấp hành công đoàn cơ sở**. Điểm g khoản 2 Điều 7 Luật An toàn, "
                 "vệ sinh lao động xác định cụ thể tổ chức mà công ty phải lấy ý kiến.")
        ids = (f"{SAFETY}#d7-k2-g",)
    elif ("quan trac" in text and "yeu to co hai" in text
            and re.search(r"bao lau|tan suat|may lan|bao nhieu lan|dinh ky", text)
            and not re.search(r"chi phi|kinh phi|yeu to nguy hiem|don vi nao|tu to chuc", text)):
        guide = ("**Doanh nghiệp phải quan trắc môi trường lao động ít nhất một lần mỗi năm** đối với yếu tố có hại "
                 "mà Bộ trưởng Bộ Y tế quy định giới hạn tiếp xúc cho phép (khoản 2 Điều 18 Luật An toàn, vệ sinh lao động). "
                 "Nếu thay đổi công nghệ, quy trình sản xuất hoặc cải tạo, nâng cấp cơ sở làm phát sinh nguy cơ mới, "
                 "doanh nghiệp phải bổ sung các yếu tố cần quan trắc vào hồ sơ vệ sinh lao động theo khoản 4 Điều 35 "
                 "Nghị định 44/2016/NĐ-CP.")
        ids = (f"{SAFETY}#d18-k2", "ND_44_2016#d35-k4")
    elif ("kham phat hien benh nghe nghiep" in text and re.search(r"tiep xuc|nguy co", text)
            and not re.search(r"chi phi|co so y te|co quan nao|tan suat|phi kham|bao nhieu|muc phat", text)):
        guide = ("Khi doanh nghiệp tổ chức khám sức khỏe định kỳ, người làm việc trong môi trường tiếp xúc với "
                 "yếu tố có nguy cơ gây bệnh nghề nghiệp **phải được khám phát hiện bệnh nghề nghiệp** theo khoản 2 "
                 "Điều 21 Luật An toàn, vệ sinh lao động. Doanh nghiệp chịu chi phí khám theo khoản 6 cùng điều.")
        ids = (f"{SAFETY}#d21-k2", f"{SAFETY}#d21-k6")
    elif ("kham suc khoe" in text and re.search(r"dinh ky|hang nam|it nhat|may lan|bao nhieu lan", text)
            and not re.search(r"truoc khi|chi phi|ai tra|tien|nguoi nuoc ngoai|lai xe|giay phep|"
                              r"tuyen dung|khong (?:kham|to chuc)|kham gi|chuyen khoa", text)):
        guide = ("Doanh nghiệp phải tổ chức khám sức khỏe cho người lao động **ít nhất một lần mỗi năm**. "
                 "Người làm nghề, công việc nặng nhọc, độc hại, nguy hiểm hoặc đặc biệt nặng nhọc, độc hại, nguy hiểm, "
                 "người khuyết tật, người chưa thành niên và người lao động cao tuổi được khám **ít nhất 06 tháng một lần** "
                 "theo khoản 1 Điều 21 Luật An toàn, vệ sinh lao động.")
        ids = (f"{SAFETY}#d21-k1",)
    elif ("huan luyen" in text and "an toan" in text and re.search(r"truoc khi.{0,30}(?:bo tri|giao viec|tuyen dung)", text)
            and not re.search(r"chi phi|hoc phi|dieu kien kinh doanh|thuoc nhom|bao lau|bao nhieu|may gio|mien huan luyen", text)):
        guide = ("Doanh nghiệp phải huấn luyện an toàn, vệ sinh lao động **trước khi bố trí người lao động vào làm việc**. "
                 "Với công việc có yêu cầu nghiêm ngặt, doanh nghiệp phải huấn luyện và cấp thẻ an toàn trước khi bố trí "
                 "làm công việc đó (khoản 2 Điều 14 Luật An toàn, vệ sinh lao động).\n\n"
                 "Với nhóm lao động thông thường, kể cả người học nghề, tập nghề, thử việc, doanh nghiệp phải tổ chức "
                 "huấn luyện trước khi tuyển dụng hoặc bố trí làm việc, và định kỳ huấn luyện lại (khoản 4 Điều 14).")
        ids = (f"{SAFETY}#d14-k2", f"{SAFETY}#d14-k4")
    elif (re.search(r"chua (?:duoc )?huan luyen|khong (?:duoc )?huan luyen", text) and "nghiem ngat" in text
            and re.search(r"su dung|bo tri|giao (?:viec|lam)|lam cong viec", text)
            and not re.search(r"thuoc nhom|bao nhieu|may gio|cap lai|huan luyen lai|phi", text)):
        guide = ("**Doanh nghiệp phải huấn luyện và cấp thẻ an toàn trước khi bố trí người lao động làm công việc "
                 "có yêu cầu nghiêm ngặt về an toàn, vệ sinh lao động.** Khoản 6 Điều 12 cấm sử dụng lao động hoặc "
                 "làm công việc này khi chưa được huấn luyện. Khoản 2 Điều 14 quy định trách nhiệm của doanh nghiệp.")
        ids = (f"{SAFETY}#d12-k6", f"{SAFETY}#d14-k2")
    elif ("phuong tien bao ve ca nhan" in text and re.search(r"su dung va bao quan|su dung bao quan", text)
            and not re.search(r"tu mua|tra tien|bao nhieu|bi hong|boi thuong|thay the", text)):
        guide = ("**Có.** Người lao động làm việc theo hợp đồng có nghĩa vụ sử dụng và bảo quản phương tiện bảo vệ cá nhân "
                 "đã được cấp cùng các thiết bị bảo đảm an toàn, vệ sinh tại nơi làm việc "
                 "(điểm b khoản 2 Điều 6 Luật An toàn, vệ sinh lao động).")
        ids = (f"{SAFETY}#d6-k2-b",)
    else:
        return None
    return LookupTopic("workplace_safety", "", (), guide, applicability_query=query, exact_chunk_ids=ids)
