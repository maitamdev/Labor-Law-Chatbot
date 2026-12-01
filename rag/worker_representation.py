"""Source-backed workplace representation rules for workers and employers."""
from __future__ import annotations

import re

from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.query_processor import QUESTION_END
from rag.statutory_lookup import DECREE, LABOR, LookupTopic, _has_separate_requests
from rag.statutory_reference import employer_supports_union


def bargaining_timetable(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    refusal = bool(re.search(r"(?:ben nhan|nhan duoc yeu cau).{0,85}tu choi|tu choi (?:yeu cau )?thuong luong", text))
    right = bool(re.search(r"(?:quyen yeu cau thuong luong tap the|(?:ai|ben nao|chu the nao) co quyen yeu cau thuong luong tap the)\b", text))
    if "thuong luong tap the" not in text or not (right or refusal or re.search(r"bao lau|may ngay|bao nhieu ngay|toi da|cham nhat|thoi han", text)):
        return None
    if (re.search(r"nganh|nhieu doanh nghiep|hoi dong|hoa giai|dinh cong|tranh chap|thoa uoc|"
                  r"chi phi|cung cap thong tin|bien ban|nam (?:19|20)\d\d", text)
            or re.search(r"\d+[/.-]\d+", query)):
        return None
    arrange = bool(re.search(r"(?:thoa thuan|thong nhat|an dinh).{0,40}(?:dia diem|lich hop|thoi gian)", text))
    start = bool(re.search(r"bat dau|mo phien.{0,25}dau tien", text))
    duration = bool(re.search(r"keo dai|thoi (?:gian|han) (?:tien hanh )?thuong luong tap the", text))
    if right and not (refusal or arrange or start or duration or _has_separate_requests(query)
                      or re.search(r"tranh chap|muc phat|xu phat|ty le (?:la|cu the|bao nhieu)|\d", text)):
        guide = ("**Người sử dụng lao động và tổ chức đại diện người lao động tại cơ sở đủ điều kiện đều có quyền "
                 "yêu cầu thương lượng tập thể.** Bên nhận yêu cầu hợp lệ phải tham gia theo khoản 1 Điều 70 Bộ luật Lao động.\n\n"
                 "Điều 68 quy định cách xác định tổ chức có quyền yêu cầu ở phía người lao động.\n\n"
                 "1. Tổ chức phải đạt tỷ lệ thành viên tối thiểu trên tổng số người lao động trong doanh nghiệp theo quy định của Chính phủ.\n\n"
                 "2. Nếu nhiều tổ chức cùng đạt tỷ lệ này, tổ chức có nhiều thành viên nhất có quyền yêu cầu. Các tổ chức khác "
                 "được tham gia thương lượng khi tổ chức đó đồng ý.\n\n"
                 "3. Nếu chưa tổ chức nào đạt tỷ lệ tối thiểu, các tổ chức có thể tự nguyện kết hợp để cùng đạt tỷ lệ và yêu cầu thương lượng.")
        return LookupTopic("bargaining_request_rights", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{LABOR}#{part}" for part in ("d70-k1", "d68-k1", "d68-k2", "d68-k3")))
    if not (arrange or start or duration or refusal) or (duration and (arrange or start or refusal) and "keo dai" in text):
        return None
    clause = 1 if arrange or start or refusal else 2
    cid = f"{LABOR}#d70-k{clause}"
    source = " ".join((builder._get_chunk_by_id(cid) or {}).get("content", "").lower().split())
    day_unit = r"(\d+ ngày(?: làm việc)?)"
    if clause == 1:
        meeting = re.search(r"trong thời hạn " + day_unit + r" kể từ ngày nhận được yêu cầu và nội dung thương lượng", source)
        opening = re.search(r"thời gian bắt đầu thương lượng không được quá " + day_unit + r" kể từ ngày nhận được yêu cầu", source)
        if not (meeting and opening):
            return None
        deadline = (f"Hai bên phải bắt đầu thương lượng tập thể **chậm nhất {opening[1]} kể từ ngày nhận được yêu cầu "
                    "thương lượng**.")
        meeting_date = (f"Trong **{meeting[1]}** kể từ ngày nhận được yêu cầu và nội dung thương lượng, hai bên phải "
                        "thỏa thuận về địa điểm và thời gian bắt đầu.")
        guide = f"{meeting_date} {deadline}" if arrange else f"{deadline} {meeting_date}"
        if refusal:
            guide = ("**Bên nhận yêu cầu hợp lệ phải tham gia thương lượng.** Người sử dụng lao động hoặc tổ chức "
                     "đại diện người lao động tại cơ sở đủ điều kiện theo Điều 68 có quyền yêu cầu.\n\n"
                     "1. **Hai mốc thời gian khác nhau.** " + meeting_date + " " + deadline + "\n\n"
                     "2. **Ai có quyền yêu cầu từ phía người lao động?** Tổ chức phải đạt tỷ lệ thành viên tối thiểu "
                     "theo quy định của Chính phủ. Nếu nhiều tổ chức cùng đạt, tổ chức có nhiều thành viên nhất "
                     "có quyền yêu cầu. Nếu từng tổ chức đều chưa đạt, các tổ chức có thể tự nguyện kết hợp để "
                     "cùng đạt tỷ lệ tối thiểu.")
            return LookupTopic("bargaining_request", "", (), guide, applicability_query=query,
                               exact_chunk_ids=(cid, *(f"{LABOR}#d68-k{i}" for i in (1, 2, 3))))
        if re.search(r"chap nhan|dong y", text):
            guide += (" Bên nhận yêu cầu phải tham gia thương lượng nếu yêu cầu đến từ người sử dụng lao động hoặc "
                      "tổ chức đại diện người lao động tại cơ sở có quyền yêu cầu theo Điều 68.")
    else:
        end = re.search(r"thời gian thương lượng tập thể không được quá " + day_unit +
                        r" kể từ ngày bắt đầu thương lượng, trừ trường hợp các bên có thỏa thuận khác", source)
        if not end:
            return None
        guide = (f"Hai bên có tối đa **{end[1]} kể từ ngày bắt đầu thương lượng** để tiến hành thương lượng tập thể, "
                 "trừ khi hai bên có thỏa thuận khác.")
    return LookupTopic("collective_bargaining_timetable", "", (), guide + f" Căn cứ khoản {clause} Điều 70 Bộ luật Lao động.",
                       applicability_query=query, exact_chunk_ids=(cid,))


def workplace_dialogue_rule(request: str, query: str) -> LookupTopic | None:
    if ("doi thoai" not in request and "quy che dan chu" not in request) or "thuong luong" in request:
        return None
    mandatory_agenda = bool(re.search(r"noi dung bat buoc.{0,25}doi thoai|noi dung doi thoai bat buoc", request))
    mandatory_event = (re.search(r"vu viec|truong hop nao|khi nao|bao gio", request)
                       and re.search(r"bat buoc|phai to chuc", request) and "yeu cau cua" not in request)
    if (re.search(r"bien ban|cong bo|cong khai|pho bien|ai (?:phai )?ky", request)
            and not re.search(r"thanh phan tham gia|bao truoc|gui yeu cau|muc phat|xu phat|hoa giai|"
                              r"khieu nai|gia mao|huy bien ban|gia tri chung cu|gui (?:cho )?co quan", request)):
        suspended = "tam dinh chi" in request
        periodic = "dinh ky" in request
        on_request = bool(re.search(r"(?:theo|khi co) yeu cau", request))
        event = "vu viec" in request
        broad = not (suspended or periodic or on_request or event)
        items = []
        parts = []
        if not suspended or periodic or on_request:
            items.append("**Lập biên bản.** Các bên phải ghi lại diễn biến đối thoại. Biên bản phải có chữ ký của "
                         "người đại diện theo pháp luật của công ty hoặc người được ủy quyền, cùng đại diện của từng "
                         "tổ chức đại diện người lao động và của nhóm đại diện đối thoại của người lao động, nếu có.")
            items.append("**Công khai nội dung chính.** Chậm nhất **03 ngày làm việc kể từ khi kết thúc đối thoại**, "
                         "công ty phải công bố những nội dung chính tại nơi làm việc. Nếu có tổ chức đại diện hoặc nhóm "
                         "đại diện đối thoại của người lao động, các đại diện này phổ biến nội dung chính cho thành viên của mình.")
            parts.append("d39-k4")
            if periodic or broad:
                parts.append("d39-k5")
            if on_request or broad:
                parts.extend(("d40-k3", "d40-k4"))
            if event or broad:
                parts.extend(("d41-k1-đ", "d41-k1-e"))
        if suspended or event or broad:
            items.append("**Riêng việc tạm đình chỉ công việc** theo khoản 1 Điều 128 Bộ luật Lao động, công ty và "
                         "tổ chức đại diện người lao động mà người bị tạm đình chỉ là thành viên có thể trao đổi bằng văn "
                         "bản hoặc trao đổi trực tiếp qua đại diện của hai bên (khoản 2 Điều 41 Nghị định 145/2020/NĐ-CP).")
            parts.append("d41-k2")
        guide = ("Có. Với đối thoại định kỳ, đối thoại theo yêu cầu và các vụ việc thuộc khoản 1 Điều 41 "
                 "Nghị định 145/2020/NĐ-CP, công ty và đại diện người lao động có hai trách nhiệm sau.\n\n" if broad else "")
        guide += "\n\n".join(f"{i}. {item}" for i, item in enumerate(items, 1)) if len(items) > 1 else items[0]
        ids = tuple(f"{DECREE}#{part}" for part in parts)
    elif re.search(r"doi thoai tai noi lam viec (?:la gi|duoc hieu (?:nhu )?the nao|nham muc dich gi)$", request):
        guide = ("Đối thoại tại nơi làm việc là việc người sử dụng lao động và người lao động hoặc tổ chức đại diện "
                 "người lao động chia sẻ thông tin, tham khảo, thảo luận và trao đổi ý kiến về quyền, lợi ích và "
                 "những vấn đề các bên quan tâm. Mục đích là hiểu nhau hơn, hợp tác và cùng tìm giải pháp có lợi "
                 "cho các bên theo khoản 1 Điều 63 Bộ luật Lao động.")
        ids = (f"{LABOR}#d63-k1",)
    elif (re.search(r"thanh phan tham gia|(?:gom|bao gom) nhung ai|nhung ai (?:duoc |phai )?tham gia|"
                    r"so luong dai dien moi ben.{0,55}(?:do ai|ai quy dinh)", request)
          and not re.search(r"\.\d|\d+ (?:nguoi|lao dong)|thu tuc|bien ban|hoi nghi|lan dau|bao nhieu "
                            r"(?:phan tram|nguoi)|lao dong nu|chinh quyen|co quan hanh chinh", request)):
        guide = ("Đối thoại tại nơi làm việc có đại diện của hai bên tham gia.\n\n"
                 "1. **Phía người sử dụng lao động.** Công ty quyết định thành phần và cử **ít nhất 03 người**, "
                 "trong đó phải có **người đại diện theo pháp luật** của công ty (khoản 1 Điều 38 Nghị định 145/2020/NĐ-CP).\n\n"
                 "2. **Phía người lao động.** Tổ chức đại diện người lao động tại cơ sở cử đại diện. Nếu có người lao động "
                 "không là thành viên của tổ chức, công ty phối hợp với tổ chức nếu có để hỗ trợ những người lao động đó "
                 "**tự chọn người đại diện** cho nhóm mình theo khoản 1 Điều 37. Số đại diện phía người lao động phụ thuộc "
                 "vào quy mô lao động của doanh nghiệp. Tổ chức và nhóm phân bổ số đại diện theo tỷ lệ thành viên của mình "
                 "trên tổng số người lao động theo khoản 2 Điều 38.")
        guide += " Công ty phải ghi số lượng và thành phần tham gia của mỗi bên trong quy chế dân chủ ở cơ sở."
        ids = (f"{LABOR}#d63-k1", f"{DECREE}#d37-k1", f"{DECREE}#d37-k2-b", f"{DECREE}#d38-k1",
               *(f"{DECREE}#d38-k2-a{i}" for i in range(1, 7)), f"{DECREE}#d38-k2-b")
    elif ((mandatory_agenda or mandatory_event)
          and not re.search(r"thu tuc|thanh phan|bao nhieu nguoi|thoi han|bien ban|gui (?:ho so|van ban)|"
                            r"xu phat|muc phat|thuong luong|tranh chap|hoa giai", request)):
        guide = ("Theo điểm c khoản 2 Điều 63 Bộ luật Lao động, người sử dụng "
                 "lao động phải tổ chức đối thoại khi giải quyết các vụ việc sau.\n\n"
                 "1. Xây dựng quy chế đánh giá mức độ hoàn thành công việc, làm căn cứ xác định người lao động thường "
                 "xuyên không hoàn thành công việc (điểm a khoản 1 Điều 36).\n\n"
                 "2. Cho người lao động thôi việc do thay đổi cơ cấu, công nghệ hoặc vì lý do kinh tế (Điều 42).\n\n"
                 "3. Lập phương án sử dụng lao động (Điều 44).\n\n"
                 "4. Xây dựng thang lương, bảng lương và định mức lao động (Điều 93).\n\n"
                 "5. Xây dựng quy chế thưởng (Điều 104).\n\n"
                 "6. Ban hành hoặc sửa đổi, bổ sung nội quy lao động (Điều 118).\n\n"
                 "7. Tạm đình chỉ công việc để xác minh vụ vi phạm trong trường hợp quy định tại khoản 1 Điều 128.\n\n"
                 "Ngoài các vụ việc trên, công ty còn phải tổ chức đối thoại định kỳ **ít nhất mỗi năm một lần** và "
                 "khi **một hoặc các bên yêu cầu** theo điểm a, b khoản 2 Điều 63.")
        ids = tuple(f"{LABOR}#{part}" for part in ("d63-k2", "d63-k2-c", "d63-k2-a", "d63-k2-b",
                    "d36-k1-a", "d42-k6", "d44-k2", "d93-k3", "d104-k2", "d118-k3", "d128-k1"))
        if "noi dung" in request:
            guide += (" Nội dung bắt buộc gắn với vụ việc đang giải quyết (khoản 1 Điều 64). Những chủ đề ở khoản "
                      "2 Điều 64 như tình hình sản xuất, việc thực hiện hợp đồng và điều kiện làm việc do các bên lựa chọn.")
            ids += tuple(f"{LABOR}#{part}" for part in ("d64-k1", "d64-k2", "d64-k2-a", "d64-k2-b", "d64-k2-c"))
    else:
        from rag.workplace_dialogue import dialogue_scope
        return dialogue_scope(request, query)
    return LookupTopic("workplace_dialogue", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def wage_donations(request: str, query: str) -> LookupTopic | None:
    charity = "tu thien" in request
    union = bool(re.search(r"quy cong doan|kinh phi cong doan|doan phi", request))
    if (not (charity or union) or not re.search(r"tru (?:tien )?luong|tru (?:vao|tu) (?:tien )?luong", request)
            or re.search(r"muc phat|khieu nai|khoi kien|bao nhieu tien|boi thuong|lai suat|tien lai|"
                         r"mien (?:dong|giam)|tam dung dong|gia han|truy thu", request)):
        return None
    guide = ("Công ty không được tự ý trừ tiền lương của bạn để đóng góp vào quỹ. Khoản 1 Điều 102 Bộ luật Lao động "
             "chỉ cho phép công ty khấu trừ lương để bồi thường thiệt hại do người lao động làm hư hỏng dụng cụ, "
             "thiết bị, tài sản theo Điều 129. Bạn có quyền biết lý do khấu trừ theo khoản 2 Điều 102.")
    ids = [f"{LABOR}#d102-k1", f"{LABOR}#d102-k2"]
    details = []
    if charity:
        details.append("**Quỹ từ thiện.** Bạn tự quyết định việc đóng góp từ tiền lương của mình. Công ty phải tôn trọng "
                       "quyền tự quyết chi tiêu lương của bạn theo khoản 2 Điều 94 Bộ luật Lao động.")
        ids.append(f"{LABOR}#d94-k2")
    if union:
        details.append("**Kinh phí công đoàn.** Theo điểm b khoản 1 Điều 29 Luật Công đoàn, doanh nghiệp thuộc diện đóng "
                       "chịu khoản kinh phí bằng 2% quỹ tiền lương làm căn cứ đóng BHXH bắt buộc cho người lao động. "
                       "Doanh nghiệp phải tự chi trả khoản này.")
        details.append("**Đoàn phí công đoàn.** Đoàn viên đóng đoàn phí theo Điều lệ Công đoàn Việt Nam "
                       "(điểm a khoản 1 Điều 29). Nếu bảng lương ghi thu đoàn phí, bạn có thể yêu cầu công ty giải thích "
                       "đó là khoản nào và căn cứ thu hộ cho đoàn viên.")
        ids.extend(("VBHN_90_2025#d29-k1-b", "VBHN_90_2025#d29-k1-a"))
    guide += "\n\n" + ("\n\n".join(f"{i}. {s}" for i, s in enumerate(details, 1)) if len(details) > 1 else details[0])
    return LookupTopic("wage_donations", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def bargaining_participants(request: str, query: str) -> LookupTopic | None:
    delegates = (re.search(r"dai dien (?:tham gia )?thuong luong|doan thuong luong", request)
                 and re.search(r"xac dinh|duoc (?:cu|chon)|chon (?:nguoi|dai dien)|ai dai dien", request))
    if (("thuong luong tap the" not in request and not delegates)
            or not (delegates or re.search(r"so luong|so nguoi|bao nhieu nguoi|thanh phan", request))
            or re.search(r"nhieu doanh nghiep|nganh|hoi dong|cap tren|vuot|bao nhieu phan tram|toi thieu "
                         r"(?:bao nhieu )?thanh vien|yeu cau thuong luong|hoa giai|dinh cong", request)):
        return None
    if not delegates and not re.search(r"do ai|ai (?:duoc |co quyen )?(?:quyet dinh|chon|cu)|bang nhau|ngang nhau|"
                     r"moi ben|tung to chuc|moi to chuc", request):
        return None
    number = ("**Các bên cùng thỏa thuận số người mỗi bên cử** đi thương lượng tập thể theo khoản 1 Điều 69 "
              "Bộ luật Lao động. Hai bên có thể thống nhất số đại diện khác nhau.")
    names = ("**Mỗi bên tự chọn những người cụ thể** tham gia đoàn của mình theo khoản 2 Điều 69.")
    lines = [names, number] if "thanh phan" in request and "so luong" not in request else [number, names]
    ids = [f"{LABOR}#d69-k1", f"{LABOR}#d69-k2"]
    if delegates:
        lines.insert(0, "**Phía người lao động do tổ chức đại diện tại cơ sở có quyền thương lượng đại diện.** "
                     "Tổ chức phải có đủ tỷ lệ thành viên theo Điều 68. Nếu nhiều tổ chức cùng đạt, tổ chức đông "
                     "thành viên nhất có quyền yêu cầu và có thể đồng ý cho các tổ chức khác cùng tham gia. "
                     "Các tổ chức chưa đủ tỷ lệ có thể tự nguyện kết hợp để đạt ngưỡng.")
        ids.append(f"{LABOR}#d68-k1")
    if delegates or re.search(r"nhieu to chuc|moi to chuc|tung to chuc", request):
        lines += [("Nếu nhiều tổ chức phía người lao động đều đạt tỷ lệ tối thiểu theo khoản 2 Điều 68, tổ chức "
                   "có quyền yêu cầu thương lượng quyết định số đại diện của từng tổ chức tham gia."),
                  ("Nếu các tổ chức kết hợp để đạt tỷ lệ tối thiểu theo khoản 3 Điều 68, họ tự thỏa thuận số đại diện "
                   "của từng tổ chức. Nếu không thống nhất được, mỗi tổ chức xác định số đại diện theo tỷ lệ thành viên "
                   "của mình trên tổng số thành viên của các tổ chức tham gia.")]
        ids.extend([f"{LABOR}#d68-k2", f"{LABOR}#d68-k3"])
    if delegates:
        lines.append("Mỗi bên có thể mời tổ chức đại diện cấp trên cử người vào đoàn. Bên kia phải chấp nhận "
                     "việc mời này. Đoàn muốn vượt số người đã thỏa thuận thì phải được bên kia đồng ý.")
        ids.append(f"{LABOR}#d69-k3")
    guide = "\n\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))
    return LookupTopic("bargaining_participants", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def collective_vote(request: str, text: str, query: str) -> LookupTopic | None:
    agreement = bool(re.search(r"thoa uoc (?:lao dong )?tap the", request))
    strike = "dinh cong" in request
    if (agreement == strike or not re.search(r"dong y|tan thanh|bieu quyet|phieu thuan|lay y kien", request)
            or not re.search(r"ty le|bao nhieu|phan tram|\d+ (?:nguoi|phieu)|qua nua|toi thieu|50", request)
            or re.search(r"vo hieu|xu phat|thu tuc|huy bo|thoi han|ho so|bao truoc|cam dinh cong|"
                         r"ngung dinh cong|hoan dinh cong|bat hop phap|boi thuong|khoi kien", request)):
        return None
    if strike:
        guide = ("Phải có **trên 50% số người được lấy ý kiến** đồng ý với nội dung lấy ý kiến đình công. "
                 "Nếu đúng một nửa đồng ý thì chưa đạt ngưỡng. Khi đạt ngưỡng, tổ chức đại diện người lao động "
                 "ra quyết định đình công bằng văn bản theo khoản 1 Điều 202 Bộ luật Lao động.\n\n"
                 "Theo khoản 1 Điều 201, tổ chức đại diện có quyền tổ chức và lãnh đạo đình công lấy ý kiến của "
                 "**toàn thể người lao động** hoặc **thành viên ban lãnh đạo của các tổ chức đại diện người lao "
                 "động tham gia thương lượng**. Tỷ lệ được tính trên nhóm được lấy ý kiến theo quy định này.")
        sample = re.search(r"lay y kien (?:dinh cong )?(?:cua )?(?:ca |toan bo )?(\d{1,7}) (?:nguoi|thanh vien)\b", text)
        if sample and int(sample[1]) > 0:
            n = int(sample[1])
            guide += f" Nếu nhóm được lấy ý kiến đúng quy định gồm {n} người thì cần ít nhất **{n // 2 + 1} người** đồng ý."
        return LookupTopic("strike_vote", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d201-k1", f"{LABOR}#d202-k1"))
    sector = bool(re.search(r"(?:cap|tap the) nganh", request))
    multi = bool(re.search(r"(?:nhieu|nhom cac) (?:doanh nghiep|cong ty)", request))
    firm = bool(re.search(r"(?:tap the|thoa uoc) (?:cua |cap )?doanh nghiep", request)
                or (not sector and not multi and re.search(r"cong ty (?:toi|em|minh)", text)))
    if sum((sector, multi, firm)) > 1:
        return None
    refs = [f"{LABOR}#d76-k{2 if sector or multi else 1}"]
    if not any((sector, multi, firm)):
        guide = ("Nếu chưa đạt tỷ lệ tán thành theo Điều 76 Bộ luật Lao động, các bên **chưa đủ điều kiện ký** "
                 "thỏa ước. Ai được tính vào tỷ lệ này phụ thuộc vào loại thỏa ước.\n\n"
                 "1. **Thỏa ước doanh nghiệp.** Phải lấy ý kiến toàn bộ người lao động trong doanh nghiệp và có "
                 "trên 50% số người lao động của doanh nghiệp tán thành.\n\n"
                 "2. **Thỏa ước ngành.** Phải lấy ý kiến toàn bộ thành viên ban lãnh đạo các tổ chức đại diện "
                 "người lao động tại các doanh nghiệp tham gia thương lượng. Cần trên 50% số người được lấy ý kiến "
                 "tán thành.\n\n"
                 "3. **Thỏa ước có nhiều doanh nghiệp.** Có thể lấy ý kiến toàn bộ người lao động hoặc toàn bộ "
                 "thành viên ban lãnh đạo các tổ chức đại diện tại các doanh nghiệp tham gia thương lượng. Từng doanh "
                 "nghiệp chỉ tham gia ký khi trên 50% số người được lấy ý kiến tại doanh nghiệp mình tán thành.")
        refs.append(f"{LABOR}#d76-k2")
    elif sector:
        guide = ("Thỏa ước lao động tập thể ngành chỉ được ký khi **trên 50% tổng số người được lấy ý kiến** biểu "
                 "quyết tán thành. Phải lấy ý kiến toàn bộ thành viên ban lãnh đạo các tổ chức đại diện người lao "
                 "động tại các doanh nghiệp tham gia thương lượng (khoản 2 Điều 76 Bộ luật Lao động).")
    elif multi:
        guide = ("Với thỏa ước lao động tập thể có nhiều doanh nghiệp, **từng doanh nghiệp** chỉ tham gia ký nếu "
                 "**trên 50% số người được lấy ý kiến tại doanh nghiệp đó** biểu quyết tán thành. Có thể lấy ý kiến "
                 "toàn bộ người lao động hoặc toàn bộ thành viên ban lãnh đạo các tổ chức đại diện người lao động "
                 "tại các doanh nghiệp tham gia thương lượng (khoản 2 Điều 76 Bộ luật Lao động).")
    else:
        guide = ("Để ký thỏa ước lao động tập thể doanh nghiệp, phải có **trên 50% toàn bộ người lao động của doanh "
                 "nghiệp** biểu quyết tán thành. Trước khi ký, các bên phải lấy ý kiến toàn bộ người lao động về dự "
                 "thảo theo khoản 1 Điều 76 Bộ luật Lao động. Nếu đúng một nửa đồng ý thì chưa đủ để ký.")
        total = re.search(r"(?:cong ty|doanh nghiep)(?: (?:cua )?(?:toi|em|minh))? co (?:tong cong )?(\d+) "
                          r"(?:nguoi lao dong|nhan vien|lao dong)\b(?! (?:dong y|tham gia|bieu quyet|tan thanh))", text)
        if total and int(total[1]) > 0:
            n = int(total[1])
            guide += f" Với tổng số {n} người lao động, cần ít nhất **{n // 2 + 1} người** tán thành."
    if "hieu luc" in request:
        guide += ("\n\n**Ngày có hiệu lực.** Khi thỏa ước đã được ký đúng quy định, ngày có hiệu lực do các bên thỏa "
                  "thuận và ghi trong thỏa ước. Nếu các bên không thỏa thuận ngày này thì thỏa ước có hiệu lực từ ngày "
                  "ký kết, theo khoản 1 Điều 78.")
        refs.append(f"{LABOR}#d78-k1")
    return LookupTopic("collective_agreement_vote", "", (), guide, applicability_query=query,
                       exact_chunk_ids=tuple(refs))


def representation_rule(text: str, query: str) -> LookupTopic | None:
    sentences = re.split(r"[.!?]\s+", query.strip().rstrip("?"))
    request = fold_vietnamese(sentences[-1])
    if (re.fullmatch(r"(?:thuong luong tap the (?:la gi|duoc hieu (?:nhu )?the nao)"
                     r"(?: va (?:nham |co )?muc dich gi)?|muc dich cua thuong luong tap the la gi)", request)
            and not any(QUESTION_END.search(fold_vietnamese(s)) for s in sentences[:-1])):
        guide = ("Thương lượng tập thể là việc **đàm phán, thỏa thuận** giữa một hoặc nhiều tổ chức đại diện người "
                 "lao động với một hoặc nhiều người sử dụng lao động, hoặc với tổ chức đại diện người sử dụng lao động. "
                 "Theo Điều 65 Bộ luật Lao động, các bên thương lượng để thực hiện ba mục đích.\n\n"
                 "1. Xác lập điều kiện lao động.\n\n2. Quy định về mối quan hệ giữa các bên.\n\n"
                 "3. Xây dựng quan hệ lao động tiến bộ, hài hòa và ổn định.")
        return LookupTopic("collective_bargaining_definition", "", (), guide,
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d65",))
    if _has_separate_requests(query):
        return None
    from rag.labor_disputes import strike_leadership
    sector = bool(re.search(r"thuong luong tap the (?:cap )?nganh", request))
    multi = bool(re.search(r"thuong luong (?:tap the )?(?:co |giua )?(?:nhieu|nhom) doanh nghiep", request))
    if ((sector or multi) and re.search(r"la gi|thuc hien|tien hanh|quy trinh|dai dien|phan biet|khac nhau", request)
            and not re.search(r"thoa uoc|hieu luc|muc phat|chi phi|thoi han|bao lau|thanh lap|ty le|dinh cong", request)):
        parts = []
        if sector:
            parts.append("Ở **cấp ngành**, hai phía thương lượng về điều kiện lao động và quan hệ lao động trong "
                         "ngành. Công đoàn ngành và tổ chức đại diện người sử dụng lao động cấp ngành quyết định đại diện thương lượng.")
        if multi:
            parts.append("Khi **nhiều doanh nghiệp cùng tham gia**, các bên tự nguyện thỏa thuận và quyết định ai "
                         "đại diện thương lượng. Họ có thể thỏa thuận tiến hành thông qua Hội đồng thương lượng tập thể.")
        parts.append("Các bên thống nhất quy trình thương lượng. Họ phải tuân thủ các nguyên tắc tại Điều 66 và "
                     "chọn nội dung thương lượng theo Điều 67 Bộ luật Lao động (Điều 72).")
        parts.append("Khi các bên ký được thỏa ước, thỏa ước có hiệu lực đối với người sử dụng lao động và toàn bộ "
                     "người lao động của các doanh nghiệp tham gia theo khoản 2 Điều 78.")
        return LookupTopic("bargaining_scope", "", (), "\n\n".join(parts), applicability_query=query,
                           exact_chunk_ids=tuple(f"{LABOR}#{p}" for p in ("d72-k3", "d72-k2", "d72-k1", "d66", "d67", "d78-k2")))
    if ("thuong luong tap the khong thanh" in request
            and re.search(r"xu ly|lam gi|giai quyet|buoc (?:tiep|sau)|co duoc dinh cong", request)
            and not re.search(r"muc phat|boi thuong|thoi hieu|bao lau|nganh", request)):
        guide = ("**Khi thương lượng không thành, các bên chuyển sang thủ tục giải quyết tranh chấp lao động.** "
                 "Khoản 2 Điều 71 Bộ luật Lao động yêu cầu tổ chức đại diện người lao động chờ kết quả giải quyết, "
                 "không được tổ chức đình công trong thời gian này.\n\n"
                 "1. Thương lượng không thành khi một bên từ chối hoặc không tiến hành đúng hạn, khi hết hạn mà "
                 "chưa đạt thỏa thuận, hoặc khi hai bên cùng tuyên bố không đạt thỏa thuận trước khi hết hạn "
                 "(khoản 1 Điều 71).\n\n"
                 "2. Nếu đây là tranh chấp tập thể về lợi ích, tổ chức đại diện có quyền thương lượng chỉ được "
                 "tiến hành thủ tục đình công khi thuộc trường hợp tại Điều 199. Tổ chức phải lấy ý kiến, ra quyết "
                 "định và thông báo trước khi đình công theo các Điều 200, 201 và 202.")
        return LookupTopic("unsuccessful_bargaining", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{LABOR}#{p}" for p in
                               ("d71-k1", "d71-k2", "d199-k1", "d199-k2", "d200-k1", "d200-k2",
                                "d200-k3", "d201-k1", "d202-k1", "d202-k3")))
    strike = strike_leadership(request, query)
    if strike:
        return strike
    donations = wage_donations(request, query)
    if donations:
        return donations
    if ("quyet dinh dinh cong" in request
            and re.search(r"noi dung|(?:can|phai) (?:ghi|neu)|bao gom nhung gi", request)
            and not re.search(r"thoi han|bao truoc|gui (?:cho|den)|lay y kien (?:ve|cho)|"
                              r"khong (?:ghi|neu|du|day du)|thieu|huy|hoan|bat hop phap|muc phat", request)):
        guide = ("Theo khoản 2 Điều 202 Bộ luật Lao động, tổ chức đại diện người lao động phải ghi đủ năm nội dung "
                 "trong quyết định đình công.\n\n"
                 "1. Kết quả lấy ý kiến đình công.\n\n"
                 "2. Thời điểm bắt đầu và địa điểm đình công.\n\n"
                 "3. Phạm vi tiến hành đình công.\n\n"
                 "4. Yêu cầu của người lao động.\n\n"
                 "5. Họ tên và địa chỉ liên hệ của người đại diện cho tổ chức đại diện người lao động tổ chức và lãnh đạo đình công.")
        return LookupTopic("strike_decision_contents", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d202-k2",))
    vote = collective_vote(request, text, query)
    if vote:
        return vote
    if ("thoa uoc" in request and re.search(r"ky (?:ket )?bang hinh thuc|hinh thuc ky ket|"
                                            r"(?:nguoi|dai dien|ai).{0,24}ky ket thoa uoc", request)
            and not re.search(r"vo hieu|dien tu|chu ky so|uy quyen|ky lai|gui den dau|thoi han|tranh chap", request)):
        guide = ("**Các bên phải ký thỏa ước lao động tập thể bằng văn bản** theo khoản 1 Điều 75 Bộ luật Lao động. "
                 "Trước khi ký, dự thảo phải đạt tỷ lệ biểu quyết tán thành theo loại thỏa ước (khoản 1 và khoản 2 "
                 "Điều 76).\n\nNgười ký là **đại diện hợp pháp của các bên thương lượng**. Nếu nhiều doanh nghiệp "
                 "thương lượng thông qua Hội đồng thương lượng tập thể thì Chủ tịch Hội đồng và đại diện hợp pháp "
                 "các bên cùng ký theo khoản 4 Điều 76.")
        return LookupTopic("collective_agreement_signature", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{LABOR}#{p}" for p in ("d75-k1", "d76-k1", "d76-k2", "d76-k4")))
    if re.fullmatch(r"(?:thoa uoc lao dong tap the (?:la gi|duoc hieu (?:nhu )?the nao)|"
                    r"(?:the nao la|khai niem ve) thoa uoc lao dong tap the)", request):
        guide = ("**Thỏa ước lao động tập thể là thỏa thuận mà các bên đạt được qua thương lượng tập thể và ký "
                 "bằng văn bản.** Theo khoản 1 Điều 75 Bộ luật Lao động, thỏa ước có thể được ký ở cấp doanh nghiệp, "
                 "cấp ngành, có nhiều doanh nghiệp tham gia hoặc theo các hình thức thỏa ước lao động tập thể khác.")
        return LookupTopic("collective_agreement_definition", "", (), guide,
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d75-k1",))
    if ("hoi dong thuong luong tap the" in request and "thanh lap" in request
            and re.search(r"do ai|ai (?:duoc |co quyen |co tham quyen |quyet dinh )*thanh lap|"
                          r"co quan nao|thuoc tham quyen", request)
            and not re.search(r"chu tich hoi dong|thoi han|bao lau|so ngay|thu tuc|ho so|thanh phan|kinh phi", request)):
        guide = ("**Ủy ban nhân dân cấp tỉnh quyết định thành lập Hội đồng thương lượng tập thể** khi nhận được "
                 "yêu cầu của các bên tham gia thương lượng có nhiều doanh nghiệp (khoản 2 Điều 73 Bộ luật Lao động).\n\n"
                 "Các bên cùng thống nhất việc đề nghị thành lập Hội đồng. Nếu các doanh nghiệp đặt trụ sở chính "
                 "trong cùng một tỉnh, họ gửi yêu cầu đến UBND tỉnh đó. Nếu trụ sở chính ở nhiều tỉnh, thành phố, "
                 "các bên chọn nơi gửi yêu cầu theo khoản 1 Điều 73.")
        return LookupTopic("bargaining_council_formation", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d73-k2", f"{LABOR}#d73-k1"))
    bargaining = bargaining_participants(request, query)
    if bargaining:
        return bargaining
    dialogue = workplace_dialogue_rule(request, query)
    if dialogue:
        return dialogue
    if (re.search(r"\bdai dien(?: de)? bao ve (?:quyen|loi ich)", request)
            and re.search(r"thuoc ve ai|to chuc nao|ai (?:co quyen|chiu trach nhiem)", request)
            and not re.search(r"tai toa|khoi kien|nguoi chua thanh nien|nguoi khuyet tat|luat su|tai nan", text)):
        guide = ("**Tổ chức đại diện người lao động tại cơ sở** có quyền và trách nhiệm bảo vệ quyền, lợi ích "
                 "hợp pháp, chính đáng của người lao động trong quan hệ lao động. Công đoàn cơ sở và tổ chức của "
                 "người lao động tại doanh nghiệp bình đẳng khi thực hiện vai trò này (khoản 3 Điều 3 và khoản 3 "
                 "Điều 170 Bộ luật Lao động).\n\n"
                 "Tổ chức có thể thương lượng tập thể và đối thoại với người sử dụng lao động. Với khiếu nại hoặc "
                 "tranh chấp lao động cá nhân, tổ chức đại diện cho người lao động **khi được người đó ủy quyền** "
                 "(các khoản 1, 2 và 4 Điều 178).")
        return LookupTopic("representation_right_holder", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{LABOR}#{ref}" for ref in ("d3-k3", "d170-k3", "d178-k1", "d178-k2", "d178-k4")))
    subject = r"to chuc dai dien\b|to chuc (?:cua )?(?:nguoi lao dong|nld)|cong doan"
    if not re.search(subject, text):
        return None
    if re.search(r"muc phat|xu phat|khieu nai|khoi kien|boi thuong|che tai|tranh chap|thoi hieu", text):
        return None
    if not re.search(rf"{subject}|to chuc (?:nay|do)|ban lanh dao|doan vien", request):
        return None
    if employer_supports_union(request) and not _has_separate_requests(query):
        ids = tuple(f"VBHN_90_2025#d25-k{k}" for k in (1, 2, 4, 5, 6, 9))
        guide = ("**Có. Công ty phải tạo điều kiện để công đoàn cơ sở thực hiện quyền và trách nhiệm của mình.** "
                 "Điều 25 Luật Công đoàn quy định các nghĩa vụ liên quan trực tiếp đến hoạt động này.\n\n"
                 "1. Công ty phải tôn trọng quyền thành lập, gia nhập và hoạt động công đoàn hợp pháp của người lao động "
                 "và bảo đảm điều kiện hoạt động cho công đoàn, cán bộ công đoàn.\n\n"
                 "2. Khi công đoàn đề nghị, công ty phải cung cấp đầy đủ, chính xác và kịp thời thông tin liên quan "
                 "đến tổ chức và hoạt động, trừ trường hợp pháp luật có quy định khác.\n\n"
                 "3. Công ty phải phối hợp với công đoàn tổ chức đối thoại, thương lượng tập thể, ký kết và thực hiện "
                 "thỏa ước lao động tập thể.")
        return LookupTopic("employer_support_for_union", "", (), guide, applicability_query=query, exact_chunk_ids=ids)
    from rag.worker_organization_lifecycle import organization_lifecycle
    lifecycle = organization_lifecycle(request, query)
    if lifecycle:
        return lifecycle
    meeting = bool(re.search(r"(?:to chuc|trieu tap) (?:cuoc |buoi )?hop|hop (?:noi bo|ngoai gio)", request))
    access = bool(re.search(r"tiep can (?:noi lam viec|nguoi lao dong|nguoi su dung lao dong)|"
                            r"thu thap thong tin", request))
    if (meeting or access) and not re.search(r"lam them|tra luong|tang ca|thuong luong|doi thoai|"
                                              r"xu ly ky luat|xu ly boi thuong|so gio|kinh phi|bao lau", text):
        guide = ("Thành viên ban lãnh đạo được tiếp cận người lao động tại nơi làm việc để thực hiện nhiệm vụ "
                 "đại diện, với điều kiện không ảnh hưởng đến hoạt động bình thường của người sử dụng lao động. "
                 "Họ cũng có quyền tiếp cận người sử dụng lao động để thực hiện nhiệm vụ đó (điểm a và b khoản 1 "
                 "Điều 176 Bộ luật Lao động).\n\nCông ty phải bố trí nơi làm việc, cung cấp thông tin và bảo đảm "
                 "các điều kiện cần thiết cho tổ chức đại diện hoạt động (khoản 7 Điều 178).")
        if meeting:
            guide = ("Tổ chức đại diện có thể sắp xếp họp ngoài giờ để thực hiện nhiệm vụ. Nếu muốn họp tại nơi làm "
                     "việc, tổ chức cần phối hợp với công ty về thời gian, địa điểm để bảo đảm hoạt động bình thường. "
                     "Điểm a khoản 1 Điều 176 và khoản 7 Điều 178 không trao quyền sử dụng mọi địa điểm theo ý mình."
                     "\n\n" + guide)
        return LookupTopic("workplace_representation_access", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{LABOR}#{p}" for p in ("d176-k1", "d176-k1-a", "d176-k1-b", "d178-k7")))
    interference = re.search(r"can thiep|thao tung|tai tro (?:de )?chi phoi", request)
    if interference and re.search(r"co duoc|duoc phep|co quyen|co bi cam", request) and not re.search(
            r"muc phat|xu ly the nao|bi xu ly|tien phat|tinh huong .{1,30}tranh chap", text):
        return LookupTopic("representation_interference", "", (),
                           "Khoản 2 Điều 175 Bộ luật Lao động **cấm người sử dụng lao động can thiệp hoặc thao túng** "
                           "việc thành lập, bầu cử, lập kế hoạch và tổ chức hoạt động của tổ chức đại diện người lao "
                           "động. Lệnh cấm bao gồm việc dùng hỗ trợ tài chính hoặc biện pháp kinh tế nhằm vô hiệu hóa, "
                           "làm suy yếu chức năng đại diện hoặc phân biệt đối xử giữa các tổ chức.",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d175-k2",))
    if (re.search(r"tai chinh|nguon thu|nguon kinh phi", request)
            and re.search(r"nguon nao|nguon (?:thu )?gi|(?:lay|thu|hinh thanh) tu dau|bao gom|gom nhung", request)
            and not re.search(r"giai the|pha san|chia tach|di san|tich thu|xu ly|bao nhieu tien|mien giam", text)):
        generic = "to chuc dai dien" in request
        union = "cong doan" in request
        other = bool(re.search(r"to chuc (?:cua )?nguoi lao dong tai doanh nghiep", request))
        sections = []
        ids = []
        if generic or union:
            sections.append("**Công đoàn.** Khoản 1 Điều 29 Luật Công đoàn quy định bốn nguồn tài chính. "
                            "Đoàn viên đóng đoàn phí theo Điều lệ Công đoàn Việt Nam. Người sử dụng lao động thuộc "
                            "diện phải đóng kinh phí công đoàn đóng bằng **2% quỹ tiền lương làm căn cứ đóng BHXH "
                            "bắt buộc**. Công đoàn còn có nguồn hỗ trợ từ ngân sách nhà nước và các nguồn thu hợp "
                            "pháp khác, như hoạt động kinh tế, văn hóa, thể thao hoặc tài trợ hợp pháp.")
            ids.extend(f"VBHN_90_2025#d29-k1-{p}" for p in "abcd")
        if generic or other:
            sections.append("**Tổ chức của người lao động tại doanh nghiệp.** Điểm g khoản 1 Điều 174 Bộ luật Lao "
                            "động yêu cầu điều lệ quy định phí thành viên, nguồn tài sản, tài chính và cách quản lý, "
                            "sử dụng. Tổ chức phải theo dõi, lưu trữ thu chi và công khai hằng năm cho thành viên.")
            ids.append(f"{LABOR}#d174-k1-g")
        if sections:
            guide = sections[0] if len(sections) == 1 else "\n\n".join(f"{i}. {s}" for i, s in enumerate(sections, 1))
            return LookupTopic("representation_finances", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))
    if (re.search(r"don phuong cham dut|ky luat sa thai|chuyen (?:lam )?cong viec khac", request)
            and re.search(r"lay y kien|thoa thuan|bao cao|hoi y kien|tham khao y kien|xin y kien", request)
            and not re.search(r"thu viec|co cau|cat giam|tai co cau|tien luong|bo viec|nghi om|bao nhieu tien", text)):
        guide = ("Khoản 3 Điều 177 Bộ luật Lao động quy định thủ tục riêng khi **người bị đơn phương chấm dứt "
                 "hợp đồng, chuyển làm công việc khác hoặc kỷ luật sa thải là thành viên ban lãnh đạo tổ chức đại "
                 "diện người lao động tại cơ sở**. Với trường hợp đó, công ty phải thực hiện các bước sau.\n\n"
                 "1. Công ty phải thỏa thuận bằng văn bản với ban lãnh đạo của tổ chức đại diện người lao động.\n\n"
                 "2. Nếu không thỏa thuận được, hai bên phải báo cáo cơ quan chuyên môn về lao động thuộc UBND "
                 "cấp tỉnh. Công ty chỉ được quyết định **sau 30 ngày kể từ ngày báo cho cơ quan này biết**.\n\n"
                 "3. Nếu không đồng ý với quyết định, người lao động và ban lãnh đạo tổ chức có quyền yêu cầu "
                 "giải quyết tranh chấp lao động.")
        return LookupTopic("representation_board_protection", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d177-k3",))
    formation = re.search(r"to chuc (?:cua )?(?:nguoi lao dong|nld) (?:tai|trong) doanh nghiep", text)
    if (formation and re.search(r"thanh lap|dang ky", request) and re.search(r"dieu kien|thu tuc|trinh tu", request)
            and not re.search(r"thu hoi|giai the|sat nhap|sap nhap|tu choi|phi dang ky|bao nhieu ngay|dang ky lai|"
                              r"gia nhap|phan biet doi xu|chia tach|to chuc nuoc ngoai|\d+", request)):
        guide = ("1. **Điều kiện về thành viên.** Tại thời điểm đăng ký, tổ chức phải có đủ số thành viên tối thiểu "
                 "là người đang làm việc tại doanh nghiệp. Khoản 1 Điều 173 Bộ luật Lao động giao Chính phủ quy định "
                 "số lượng cụ thể.\n\n"
                 "2. **Điều kiện về ban lãnh đạo.** Các thành viên bầu ban lãnh đạo. Người được bầu phải là người "
                 "lao động Việt Nam đang làm việc tại doanh nghiệp và đáp ứng điều kiện về tình trạng truy cứu trách "
                 "nhiệm hình sự, chấp hành hình phạt và án tích đối với các nhóm tội nêu tại khoản 2 Điều 173.\n\n"
                 "3. **Đăng ký để hoạt động.** Tổ chức được thành lập và hoạt động hợp pháp sau khi cơ quan nhà nước "
                 "có thẩm quyền cấp đăng ký. Tổ chức phải tuân thủ Hiến pháp, pháp luật, điều lệ và hoạt động tự "
                 "nguyện, tự quản, dân chủ, minh bạch. Khoản 4 Điều 172 giao Chính phủ quy định hồ sơ, trình tự và "
                 "thẩm quyền cấp đăng ký.")
        return LookupTopic("worker_organization_registration", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{LABOR}#{ref}" for ref in ("d173-k1", "d173-k2", "d172-k1", "d172-k4")))
    union_membership = re.fullmatch(r"(?:quyen (?:cua (?:nguoi lao dong|nld) )?|(?:nguoi lao dong|nld) co quyen )"
                                   r"thanh lap gia nhap va (?:tham gia )?hoat dong cong doan(?: cua (?:nguoi lao dong|nld))?"
                                   r"(?: (?:duoc quy dinh )?(?:nhu the nao|ra sao|khong))?", request)
    if union_membership or re.fullmatch(r"(?:nguoi lao dong|nld)(?: tai doanh nghiep)? (?:co (?:duoc|quyen)|duoc) "
                    r"(?:thanh lap|gia nhap|tham gia)(?: (?:va |hoac )?(?:gia nhap|tham gia|hoat dong))*"
                    r" (?:trong )?to chuc dai dien (?:nguoi lao dong|nld)(?: tai co so)?(?: (?:hay )?khong)?", request):
        guide = ("**Có. Người lao động có quyền thành lập, gia nhập và tham gia hoạt động của tổ chức đại diện "
                 "người lao động.** Khoản 1 Điều 170 Bộ luật Lao động quy định quyền này đối với công đoàn. "
                 "Khoản 2 quy định quyền của người lao động trong doanh nghiệp đối với tổ chức của người lao động "
                 "tại doanh nghiệp.\n\nCông ty không được yêu cầu bạn tham gia, không tham gia hoặc rời khỏi tổ chức "
                 "làm điều kiện để được tuyển dụng, ký hợp đồng hoặc gia hạn hợp đồng (điểm a khoản 1 Điều 175).")
        return LookupTopic("employee_representation_membership", "", (), guide, applicability_query=query,
                           exact_chunk_ids=tuple(f"{LABOR}#{ref}" for ref in ("d170-k1", "d170-k2", "d175-k1-a")))
    if re.search(r"to chuc dai dien (?:nguoi lao dong|nld) (?:tai|o) co so (?:bao gom|gom|co) "
                 r"(?:(?:nhung|cac|may) )?(?:(?:loai|hinh thuc) )?to chuc(?: nao)?$", text):
        guide = ("Theo khoản 3 Điều 3 Bộ luật Lao động, có hai loại tổ chức đại diện người lao động tại cơ sở.\n\n"
                 "1. **Công đoàn cơ sở.** Người lao động có quyền thành lập, gia nhập và hoạt động công đoàn "
                 "theo Luật Công đoàn (khoản 1 Điều 170 Bộ luật Lao động).\n\n"
                 "2. **Tổ chức của người lao động tại doanh nghiệp.** Người lao động trong doanh nghiệp có "
                 "quyền thành lập, gia nhập và tham gia hoạt động của tổ chức này. Tổ chức được thành lập và "
                 "hoạt động hợp pháp sau khi cơ quan nhà nước có thẩm quyền cấp đăng ký.")
        clauses = ("d3-k3", "d170-k1", "d170-k2", "d172-k1")
    elif ("yeu cau" in request and ("doi thoai" in request or "thuong luong tap the" in request)
          and not re.search(r"thoi han|bao lau|bao nhieu|may ngay|noi dung|chi phi|thu tuc|quy trinh|"
                            r"ket qua|thoa uoc|tien luong|doi thoai dinh ky", request)):
        answers = []
        sources = []
        if "doi thoai" in request:
            answers.append("**Đối thoại tại nơi làm việc.** Tổ chức đại diện người lao động tại cơ sở có quyền tham "
                           "gia đối thoại. Khi một bên hoặc các bên yêu cầu, người sử dụng lao động phải tổ chức đối "
                           "thoại theo điểm b khoản 2 Điều 63 và khoản 2 Điều 178 Bộ luật Lao động.")
            sources.extend(("d178-k2", "d63-k2", "d63-k2-b"))
        if "thuong luong tap the" in request:
            answers.append("**Yêu cầu thương lượng tập thể.** Tổ chức có quyền thương lượng với người sử dụng lao động "
                           "theo khoản 1 Điều 178. Để yêu cầu thương lượng tại doanh nghiệp, tổ chức phải đạt tỷ lệ "
                           "thành viên tối thiểu trên tổng số người lao động theo quy định của Chính phủ (khoản 1 Điều 68).")
            answers.append("**Khi doanh nghiệp có nhiều tổ chức.** Nếu nhiều tổ chức cùng đạt ngưỡng thì tổ chức có "
                           "nhiều thành viên nhất có quyền yêu cầu. Tổ chức khác có thể tham gia khi được tổ chức đó "
                           "đồng ý. Nếu không tổ chức nào tự đạt ngưỡng, họ có thể tự nguyện kết hợp để tổng số thành "
                           "viên đạt tỷ lệ tối thiểu (khoản 2 và khoản 3 Điều 68).")
            sources.extend(("d178-k1", "d68-k1", "d68-k2", "d68-k3"))
        guide = answers[0] if len(answers) == 1 else "\n\n".join(f"{i}. {answer}" for i, answer in enumerate(answers, 1))
        clauses = tuple(sources)
    elif (re.search(r"thanh vien ban lanh dao|ung cu.{0,18}ban lanh dao", text)
          and re.search(r"dieu kien|tieu chuan|ai (?:co the|duoc)", text)
          and "to chuc cua nguoi lao dong tai doanh nghiep" in text
          and not re.search(r"bao nhieu (?:nguoi|thanh vien)|nhiem ky|gio lam viec|ky luat|cham dut", text)):
        guide = ("Các thành viên của tổ chức của người lao động tại doanh nghiệp **bầu ban lãnh đạo**. "
                 "Khoản 2 Điều 173 Bộ luật Lao động quy định hai điều kiện đối với người được bầu.\n\n"
                 "1. Người đó phải là **người lao động Việt Nam đang làm việc tại doanh nghiệp**.\n\n"
                 "2. Đối với các tội xâm phạm an ninh quốc gia, quyền tự do của con người, quyền tự do, dân chủ "
                 "của công dân hoặc quyền sở hữu theo Bộ luật Hình sự, người đó không được đang bị truy cứu trách "
                 "nhiệm hình sự, đang chấp hành hình phạt hoặc thuộc trường hợp chưa được xóa án tích do phạm các tội này.")
        clauses = ("d173-k2",)
    elif (re.search(r"phuong tien (?:lam viec|hoat dong)|(?:bo tri|ho tro|cung cap|bao dam) (?:noi lam viec|dia diem)|"
                    r"(?:dia diem|noi lam viec) (?:cho|cua) (?:to chuc|cong doan)", request)
          and re.search(r"trach nhiem|ho tro|bo tri|bao dam|cung cap|co (?:phai|duoc)", request)
          and not re.search(r"kinh phi|bao nhieu tien|dinh muc|su dung thoi gian|trong gio lam", text)):
        guide = ("1. **Công ty phải bố trí nơi làm việc.** Theo khoản 7 Điều 178 Bộ luật Lao động, tổ chức đại diện "
                 "người lao động tại cơ sở được công ty bố trí nơi làm việc, cung cấp thông tin và bảo đảm các điều "
                 "kiện cần thiết để hoạt động.\n\n"
                 "2. **Hai bên có thể thương lượng về phương tiện cụ thể.** Khoản 7 Điều 178 không ấn định danh mục "
                 "thiết bị phải cấp. Khoản 5 Điều 67 cho phép đưa điều kiện, phương tiện hoạt động của tổ chức vào "
                 "nội dung thương lượng tập thể.")
        clauses = ("d178-k7", "d67-k5")
    elif (re.search(r"quyen (?:thanh lap |tham gia |gia nhap )|nguoi lao dong (?:trong doanh nghiep )?co "
                    r"(?:duoc|quyen) (?:thanh lap|gia nhap|tham gia)", text)
          and re.search(r"to chuc cua (?:nguoi lao dong|nld) (?:tai|trong) doanh nghiep", text)
          and not re.search(r"nuoc ngoai|ban lanh dao|bao nhieu (?:tuoi|thanh vien)|ho so|dieu le|"
                            r"thu tuc dang ky|thu tuc gia nhap|ho tro tai chinh|can thiep", text)):
        guide = ("**Người lao động trong doanh nghiệp có quyền thành lập, gia nhập và tham gia hoạt động của "
                 "tổ chức của người lao động tại doanh nghiệp** theo khoản 2 Điều 170 Bộ luật Lao động.\n\n"
                 "1. **Điều kiện đối với tổ chức.** Tổ chức được thành lập và hoạt động hợp pháp sau khi cơ quan "
                 "nhà nước có thẩm quyền cấp đăng ký theo khoản 1 Điều 172. Với công đoàn, quyền thành lập, gia nhập "
                 "và hoạt động được thực hiện theo Luật Công đoàn (khoản 1 Điều 170).\n\n"
                 "2. **Bạn tự quyết định việc gia nhập.** Công ty không được buộc bạn tham gia, không tham gia "
                 "hoặc rời tổ chức để được tuyển dụng, ký hay gia hạn hợp đồng, theo điểm a khoản 1 Điều 175.")
        clauses = ("d170-k2", "d172-k1", "d170-k1", "d175-k1-a")
    elif (re.search(r"nguoi su dung lao dong|nsdld|cong ty|doanh nghiep", text)
          and re.search(r"(?:hanh vi|viec) nao.{0,24}(?:bi|nghiem) cam|(?:cam|nghiem cam) (?:nhung|cac) hanh vi|"
                        r"(?:khong duoc|bi cam) (?:lam|thuc hien) (?:nhung )?(?:gi|hanh vi nao)", text)):
        guide = ("Điều 175 Bộ luật Lao động cấm người sử dụng lao động thực hiện hai nhóm hành vi.\n\n"
                 "1. **Phân biệt đối xử vì người lao động thành lập, gia nhập hoặc hoạt động trong tổ chức đại diện.** "
                 "Công ty không được buộc người lao động tham gia, đứng ngoài hoặc rời tổ chức để được tuyển dụng, ký "
                 "hoặc gia hạn hợp đồng. Vì lý do này, công ty cũng không được sa thải, kỷ luật, đơn phương chấm dứt, "
                 "từ chối ký tiếp hay gia hạn hợp đồng, chuyển công việc hoặc đối xử khác biệt về lương, giờ làm và "
                 "các quyền, nghĩa vụ khác. Công ty cũng không được gây khó khăn trong công việc để làm suy yếu tổ chức. "
                 "Quy định bảo vệ cả người lao động và thành viên ban lãnh đạo của tổ chức.\n\n"
                 "2. **Can thiệp hoặc thao túng tổ chức đại diện.** Công ty không được chi phối việc thành lập, bầu cử, "
                 "lập kế hoạch hoặc tổ chức hoạt động. Lệnh cấm bao gồm việc dùng hỗ trợ tài chính hay biện pháp kinh tế "
                 "khác nhằm vô hiệu hóa, làm suy yếu chức năng đại diện hoặc phân biệt đối xử giữa các tổ chức.")
        clauses = ("d175-k1", "d175-k1-a", "d175-k1-b", "d175-k1-c", "d175-k1-d", "d175-k2")
    else:
        return None
    return LookupTopic("worker_representation", "", (), guide, applicability_query=query,
                       exact_chunk_ids=tuple(f"{LABOR}#{part}" for part in clauses))
