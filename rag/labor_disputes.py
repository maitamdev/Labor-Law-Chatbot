"""Answer procedural questions about labor disputes from the governing clauses."""
from __future__ import annotations

import re

from rag.context_builder import ContextBuilder
from rag.statutory_lookup import DECREE, LABOR, LookupTopic


def proof_in_employment_litigation(query: str) -> LookupTopic | None:
    from rag.conversational import fold_vietnamese
    from rag.statutory_lookup import _has_separate_requests
    text = fold_vietnamese(query)
    if (not re.search(r"nghia vu chung minh|ai (?:co nghia vu |phai )?chung minh|ai (?:phai )?cung cap (?:tai lieu|chung cu)", text)
            or not re.search(r"tranh chap|khoi kien|tai toa|to tung", text)
            or not re.search(r"sa thai|xu ly ky luat|don phuong cham dut", text)
            or re.search(r"hinh su|hinh phat|thoi hieu|boi thuong bao nhieu|bao lau", text)
            or _has_separate_requests(query)):
        return None
    guide = ("**Việc ai phải chứng minh phụ thuộc vào yêu cầu khởi kiện.** Theo khoản 1 Điều 91 Bộ luật Tố tụng "
             "dân sự, bên yêu cầu Tòa án bảo vệ quyền lợi của mình thường phải cung cấp chứng cứ cho yêu cầu đó.\n\n"
             "1. Nếu người lao động kiện vì công ty đơn phương chấm dứt hợp đồng trong trường hợp pháp luật cấm "
             "công ty làm vậy, hoặc xử lý kỷ luật trong thời gian, trường hợp pháp luật cấm xử lý, **công ty có "
             "nghĩa vụ chứng minh** theo điểm b khoản 1 Điều 91.\n\n"
             "2. Nếu người lao động không thể giao nộp tài liệu vì công ty đang lưu giữ hoặc quản lý, công ty "
             "phải cung cấp tài liệu đó cho Tòa án.\n\n"
             "3. Khi công ty **tiến hành xử lý kỷ luật** tại nơi làm việc, chính công ty phải chứng minh lỗi của "
             "người lao động theo điểm a khoản 1 Điều 122 Bộ luật Lao động.")
    return LookupTopic("proof_in_employment_litigation", "", (), guide, applicability_query=query,
                       exact_chunk_ids=("VBHN_99_2025#d91-k1-b", f"{LABOR}#d122-k1-a"))


def strike_pay(text: str, query: str) -> LookupTopic | None:
    if ("dinh cong" not in text or not re.search(r"tra luong|huong luong|tien luong|tinh luong|quyen loi|"
                                                 r"co (?:duoc )?luong", text)
            or re.search(r"muc phat|boi thuong|lanh dao|sa thai|ky luat|bat hop phap|bieu quyet|"
                         r"bao hiem|quy luong|luong toi thieu vung|\d+ (?:dong|trieu)", text)):
        return None
    outside = r"\bkhong (?:he |truc tiep )?(?:tham gia(?: (?:cuoc )?dinh cong)?|dinh cong)\b"
    not_joining = bool(re.search(outside, text))
    joining = bool(re.search(r"(?:tham gia|truc tiep) (?:cuoc )?dinh cong|nguoi dinh cong|dang dinh cong",
                             re.sub(outside, "", text)))
    bystander = ("Nếu bạn không tham gia đình công nhưng phải ngừng việc vì cuộc đình công, **công ty phải trả "
                 "lương ngừng việc cho bạn**. Hai bên thỏa thuận mức trả, nhưng mức đó **không được thấp hơn mức "
                 "lương tối thiểu**. Bạn vẫn được hưởng các quyền lợi khác theo pháp luật lao động "
                 "(khoản 1 Điều 207 và khoản 2 Điều 99 Bộ luật Lao động).")
    participant = ("Nếu bạn tham gia đình công, trong thời gian đình công **bạn không được trả lương và các quyền "
                   "lợi khác**, trừ khi các bên có thỏa thuận khác (khoản 2 Điều 207 Bộ luật Lao động).")
    bystander_ids = (f"{LABOR}#d207-k1", f"{LABOR}#d99-k2")
    participant_id = f"{LABOR}#d207-k2"
    if not_joining and not joining:
        guide, ids = bystander, bystander_ids
    elif joining and not not_joining:
        guide, ids = participant, (participant_id,)
    else:
        guide = f"Tiền lương trong thời gian đình công phụ thuộc vào việc bạn có tham gia hay không.\n\n1. {bystander}\n\n2. {participant}"
        ids = (*bystander_ids, participant_id)
    return LookupTopic("wages_during_strike", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def dispute_classification(text: str, query: str) -> LookupTopic | None:
    if ("tranh chap lao dong ca nhan" in text
            and not re.search(r"hoa giai|tham quyen|thoi hieu|thoi han|trong tai|toa an|thu tuc", text)):
        definition = re.fullmatch(r"(?:the nao la tranh chap lao dong ca nhan|tranh chap lao dong ca nhan la gi)", text)
        leased = re.search(r"(?:nguoi lao dong|nld) thue lai (?:voi|va) (?:nguoi su dung lao dong|nsdld|ben) thue lai", text)
        if definition or (leased and re.search(r"(?:duoc (?:coi|xem|xac dinh) |co phai )?la tranh chap lao dong ca nhan", text)):
            guide = ("**Có. Tranh chấp giữa người lao động thuê lại và người sử dụng lao động thuê lại là tranh chấp "
                     "lao động cá nhân.** Điểm a khoản 1 Điều 179 Bộ luật Lao động xếp tranh chấp giữa hai bên này "
                     "vào nhóm tranh chấp cá nhân." if leased else
                     "Điểm a khoản 1 Điều 179 Bộ luật Lao động xác định tranh chấp lao động cá nhân theo các bên xảy ra tranh chấp.\n\n"
                     "1. Người lao động và người sử dụng lao động.\n\n"
                     "2. Người lao động và doanh nghiệp, tổ chức đưa họ đi làm việc ở nước ngoài theo hợp đồng.\n\n"
                     "3. Người lao động thuê lại và người sử dụng lao động thuê lại.")
            return LookupTopic("individual_dispute_classification", "", (), guide, applicability_query=query,
                               exact_chunk_ids=(f"{LABOR}#d179-k1-a",))
    if ("tranh chap lao dong" not in text
            or not re.search(r"phan (?:loai|thanh|chia)|(?:gom|co|chia thanh) (?:may|bao nhieu|nhung|cac) (?:nhom|loai)", text)
            or re.search(r"tham quyen|thu tuc|thoi hieu|thoi han|hoa giai|trong tai|toa an|"
                         r"tranh chap (?:lao dong )?(?:ca nhan|tap the ve)|phat sinh tu|cua toi|truong hop (?:nay|cua)", text)):
        return None
    collective = "tranh chap lao dong tap the" in text
    rights = ("Tranh chấp tập thể **về quyền** có thể phát sinh khi hai bên hiểu hoặc thực hiện khác nhau một quy định "
              "đã có, chẳng hạn công ty và tổ chức đại diện người lao động hiểu khác nhau về khoản phụ cấp trong thỏa ước.")
    interests = ("Tranh chấp tập thể **về lợi ích** phát sinh trong quá trình thương lượng tập thể, hoặc khi một bên "
                 "từ chối thương lượng hay không thương lượng đúng hạn. Ví dụ, hai bên thương lượng mức phụ cấp mới và phát sinh tranh chấp.")
    if collective:
        guide = f"Điều 179 Bộ luật Lao động chia tranh chấp lao động tập thể thành hai loại.\n\n1. {rights}\n\n2. {interests}"
    else:
        guide = ("Khoản 1 Điều 179 Bộ luật Lao động chia tranh chấp lao động thành hai nhóm.\n\n"
                 "1. **Tranh chấp lao động cá nhân** thường xảy ra giữa người lao động và người sử dụng lao động. Luật còn "
                 "quy định tranh chấp của người đi làm việc ở nước ngoài theo hợp đồng với doanh nghiệp, tổ chức đưa họ đi, "
                 "và tranh chấp giữa người lao động thuê lại với người sử dụng lao động thuê lại.\n\n"
                 "2. **Tranh chấp lao động tập thể** xảy ra giữa một hoặc nhiều tổ chức đại diện người lao động với người "
                 "sử dụng lao động hoặc một hay nhiều tổ chức của người sử dụng lao động. Nhóm này có hai loại. "
                 f"{rights} {interests}")
    ids = tuple(f"{LABOR}#d179-k{k}" for k in (1, 2, 3))
    return LookupTopic("labor_dispute_classification", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def strike_notice(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    from rag.legal_time import query_event_time, resolve_source_version
    if ("dinh cong" not in text or not re.search(r"bao truoc|thong bao|gui (?:cho|den|quyet dinh|van ban)", text)
            or re.search(r"lay y kien|hoan|ngung|noi dung|muc phat|khong (?:gui|thong bao)|"
                         r"thu tuc.{0,18}toa|bat hop phap|boi thuong", text)):
        return None
    event = query_event_time(query)
    required = f"{LABOR}#d202-k3"
    implementing = "ND_129_2025#d68"
    required_row = builder._get_chunk_by_id(required)
    implementing_row = builder._get_chunk_by_id(implementing)
    if not required_row or not implementing_row:
        return None
    current = resolve_source_version(implementing_row, event, builder._get_chunk_by_id)
    if current:
        ids = (implementing, required)
        body = current["content"].split("\n", 1)[-1]
    elif event.explicit and event.end and event.end.isoformat() < implementing_row["effective_from"]:
        ids = (required,)
        body = re.sub(r"^3\.\s*", "", required_row["content"])
    else:
        return None
    recipients = re.search(r"phải gửi văn bản về việc quyết định đình công cho (.+?)(?: theo quy định tại|\.$)", " ".join(body.split()))
    limit = re.search(r"Ít nhất là (\d+ ngày làm việc) trước ngày bắt đầu đình công", body, re.I)
    if not recipients or not limit:
        return None
    guide = (f"Tổ chức đại diện người lao động tổ chức và lãnh đạo đình công phải gửi quyết định bằng văn bản "
             f"**ít nhất {limit[1]} trước ngày bắt đầu đình công**. Các nơi nhận gồm "
             f"{recipients[1]} (khoản 3 Điều 202 Bộ luật Lao động"
             + (" và Điều 68 Nghị định 129/2025/NĐ-CP)." if current else ")."))
    return LookupTopic("strike_notice", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def strike_restrictions(text: str, query: str) -> LookupTopic | None:
    from config.provision_validity import NO_STRIKE_APPENDIX
    if ("dinh cong" not in text or re.search(r"muc phat|boi thuong|tien luong|thoi hieu|"
                                             r"bao nhieu ngay|hoi nghi|don yeu cau", text)):
        return None
    prohibited = re.search(r"khong duoc (?:phep )?(?:tien hanh |to chuc )?dinh cong|cam dinh cong", text)
    if prohibited and re.search(r"noi nao|nhung noi|doanh nghiep nao|danh (?:sach|muc)|linh vuc nao", text):
        guide = ("**Người lao động không được đình công ở nơi mà việc đình công có thể đe dọa quốc phòng, an ninh, "
                 "trật tự công cộng hoặc sức khỏe con người** (Điều 209 Bộ luật Lao động). Điều 105 và Phụ lục VI "
                 "Nghị định 145/2020/NĐ-CP xác định doanh nghiệp hoặc bộ phận doanh nghiệp thuộc sáu nhóm.\n\n"
                 "1. Sản xuất, truyền tải, điều độ hệ thống điện.\n\n2. Thăm dò, khai thác, sản xuất, cung cấp dầu khí.\n\n"
                 "3. Bảo đảm an toàn hàng không, an toàn hàng hải.\n\n4. Cung cấp hạ tầng thông tin và truyền thông.\n\n"
                 "5. Cung cấp nước sạch, thoát nước, vệ sinh môi trường trực tiếp phục vụ thành phố trực thuộc trung ương.\n\n"
                 "6. Trực tiếp phục vụ quốc phòng, an ninh.\n\nĐể xác định một nơi làm việc cụ thể, cần đối chiếu "
                 "đúng doanh nghiệp hoặc bộ phận và phạm vi hoạt động ghi trong phụ lục.")
        return LookupTopic("no_strike_workplaces", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d209-k1", f"{LABOR}#d209-k2", f"{DECREE}#d105", NO_STRIKE_APPENDIX))
    if ("bat hop phap" in text and re.search(r"tuyen|quyet dinh cua toa", text)
            and re.search(r"tro lai lam viec|nguoi lao dong (?:phai|can) (?:lam gi|xu ly|lam the nao)", text)
            and not re.search(r"chua tuyen|khieu nai|khang cao|khong dong y|chua co quyet dinh", text)):
        guide = ("**Người lao động đang đình công phải ngừng ngay và trở lại làm việc** khi Tòa án đã quyết định "
                 "cuộc đình công là bất hợp pháp. Nếu vẫn tiếp tục đình công và không trở lại làm việc, người lao động "
                 "có thể bị xử lý kỷ luật tùy mức độ vi phạm theo khoản 2 Điều 217 Bộ luật Lao động. Công ty phải chứng minh "
                 "lỗi và tuân thủ nguyên tắc, thủ tục xử lý kỷ luật tại Điều 122.")
        return LookupTopic("strike_after_court_decision", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d217-k2", f"{LABOR}#d122-k1"))
    return None


def strike_hearing_deadlines(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    if ("dinh cong" not in text or not re.search(r"tinh hop phap|(?:co )?hop phap (?:hay |hoac )?khong", text)
            or not re.search(r"toa(?: an)?|phien hop|tham phan|nhan don", text)
            or not re.search(r"bao lau|bao nhieu ngay|may ngay|thoi han|cham nhat|khi nao", text)
            or re.search(r"phuc tham|khieu nai|khang cao|khang nghi|thoi hieu|nop don|hoan phien|"
                         r"gui (?:don|quyet dinh)|yeu cau boi thuong|thu ly vu an|\d+[/.-]\d+", text)):
        return None
    ids = ("VBHN_99_2025#d410-k2", "VBHN_99_2025#d410-k3")
    deadlines = []
    for cid in ids:
        content = " ".join((builder._get_chunk_by_id(cid) or {}).get("content", "").split())
        time = re.search(r"Trong thời hạn (\d+ ngày làm việc), kể từ ngày", content, re.I)
        if not time:
            return None
        deadlines.append(time[1])
    guide = ("Khoản 2 và khoản 3 Điều 410 Bộ luật Tố tụng dân sự quy định hai thời hạn riêng.\n\n"
             f"1. **Kể từ ngày Tòa án nhận đơn yêu cầu**, Thẩm phán được phân công có **{deadlines[0]}** "
             "để ra quyết định mở phiên họp xét tính hợp pháp của cuộc đình công.\n\n"
             f"2. **Kể từ ngày ra quyết định mở phiên họp**, Hội đồng xét tính hợp pháp của cuộc đình công "
             f"phải mở phiên họp trong **{deadlines[1]}**.")
    return LookupTopic("strike_hearing_deadlines", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def mentions_labor_arbitration_panel(text: str) -> bool:
    return ("truong ban trong tai" in text and "trong tai vien" in text
            and not re.search(r"thuong mai|the thao|bong da|tran dau|fifa", text))


def _dispute_kinds(text: str) -> tuple[bool, bool, bool]:
    individual = "ca nhan" in text
    right = bool(re.search(r"(?:tap the |tranh chap )(?:ve )?quyen\b(?! loi)", text))
    interest = bool(re.search(r"(?:tap the |tranh chap |\bva )(?:ve )?loi ich", text))
    if "tap the" in text and not (right or interest):
        return individual, True, True
    if not (individual or right or interest):
        return True, True, True
    return individual, right, interest


def mediation_deadline(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    if ("hoa giai vien" not in text or "tranh chap" not in text or "thoi hieu" in text
            or not re.search(r"hoan thanh|ket thuc", text)
            or not re.search(r"thoi han|bao lau|bao nhieu ngay|may ngay", text)
            or re.search(r"qua han|da het|khong tien hanh|trong lai|thuong mai", text)):
        return None
    individual, right, interest = _dispute_kinds(text)
    ids = [f"{LABOR}#d188-k2"]
    if right:
        ids.append(f"{LABOR}#d192-k1")
    if interest:
        ids.append(f"{LABOR}#d196-k1")
    row = builder._get_chunk_by_id(ids[0])
    source = " ".join((row or {}).get("content", "").split())
    limit = re.search(r"thời hạn (\d+ ngày làm việc) kể từ ngày hòa giải viên lao động nhận được yêu cầu", source, re.I)
    if not limit:
        return None
    guide = (f"Hòa giải viên lao động phải kết thúc việc hòa giải **trong {limit[1]} kể từ ngày nhận được yêu cầu "
             "giải quyết tranh chấp** từ bên yêu cầu hoặc cơ quan đầu mối theo khoản 3 Điều 181 Bộ luật Lao động. "
             "Thời hạn này được quy định tại khoản 2 Điều 188.")
    if right or interest:
        clauses = " và ".join(ref for active, ref in ((right, "khoản 1 Điều 192"), (interest, "khoản 1 Điều 196")) if active)
        guide += f" Đối với tranh chấp tập thể, {clauses} dẫn chiếu thủ tục hòa giải tại Điều 188."
    return LookupTopic("mediation_deadline", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def individual_mediation_exceptions(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    if (not re.search(r"tranh chap (?:lao dong )?ca nhan", text) or "hoa giai" not in text
            or not re.search(r"\b(?:moi|tat ca|luon|truong hop nao|nhung (?:loai |tranh chap )?nao|ngoai le|mien)\b", text)
            or not re.search(r"bat buoc|co phai|can phai|khong can|duoc mien", text)
            or re.search(r"thoi hieu|thoi han|bao lau|hoa giai (?:thanh|khong thanh)|bao nhieu tien", text)):
        return None
    from dataclasses import replace

    from rag.evidence_mapper import enumerated_clause_points
    from rag.statutory_lookup import complete_topic_context
    cid = f"{LABOR}#d188-k1"
    topic = LookupTopic("individual_mediation_exceptions", "", (), "", applicability_query=query, exact_chunk_ids=(cid,))
    context = complete_topic_context(builder, topic, query)
    if not context or context.available_chunk_ids != {cid}:
        return None
    items = enumerated_clause_points(context.evidence_blocks[0].content)
    if len(items) != 6:
        return None
    guide = ("**Không phải mọi tranh chấp lao động cá nhân đều bắt buộc hòa giải.** Thông thường, các bên phải "
             "qua hòa giải viên trước khi yêu cầu trọng tài hoặc Tòa án giải quyết. Khoản 1 Điều 188 Bộ luật Lao động "
             "cho phép bỏ qua bước hòa giải đối với sáu nhóm tranh chấp sau.\n\n")
    return replace(topic, guide=guide + "\n\n".join(f"{idx}. {item}." for idx, item in enumerate(items, 1)))


def collective_interest_after_mediation(text: str, query: str) -> LookupTopic | None:
    if ("tranh chap" not in text or "ve loi ich" not in text or "hoa giai" not in text
            or not re.search(r"khong thanh|het (?:thoi )?han|khong (?:tien hanh|thuc hien)", text)
            or not re.search(r"lam gi|lam the nao|quyen (?:gi|nao)|lua chon|dinh cong|yeu cau.{0,35}trong tai", text)
            or re.search(r"ve quyen|ca nhan|thoi hieu|muc phat|tien luong|boi thuong|lay y kien|bao truoc|"
                         r"quyet dinh cua (?:ban|hoi dong)|gia tri phap ly|noi dung bien ban", text)):
        return None
    guide = ("**Khi hòa giải tranh chấp tập thể về lợi ích không thành, có hai hướng giải quyết.** "
             "Các hướng này cũng áp dụng nếu hết hạn mà hòa giải viên chưa hòa giải hoặc một bên không thực hiện "
             "thỏa thuận trong biên bản hòa giải thành (khoản 3 Điều 196 Bộ luật Lao động).\n\n"
             "1. **Yêu cầu trọng tài.** Các bên có thể yêu cầu Hội đồng trọng tài lao động giải quyết nếu "
             "**hai bên đồng thuận** (khoản 1 Điều 197).\n\n"
             "2. **Tiến hành thủ tục đình công.** Tổ chức đại diện người lao động có quyền thương lượng tập thể "
             "và là bên tranh chấp có thể lấy ý kiến, ra quyết định, thông báo rồi tiến hành đình công theo "
             "các điều 198 đến 202. Nếu đã chọn trọng tài, tổ chức không được tiến hành đình công trong thời "
             "gian Hội đồng đang giải quyết (khoản 4 Điều 197).")
    refs = ("d196-k3", "d197-k1", "d197-k4", "d198", "d199")
    return LookupTopic("collective_interest_after_mediation", "", ((LABOR, 200, ()),), guide, applicability_query=query,
                       exact_chunk_ids=tuple(f"{LABOR}#{ref}" for ref in refs))


def arbitration_decision_deadline(text: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    if ("ban trong tai lao dong" not in text or "ra quyet dinh" not in text
            or not re.search(r"thoi han|bao lau|may ngay|bao nhieu ngay", text)
            or re.search(r"khong ra|chua ra|qua han|khieu nai|khong thuc hien|thoi hieu|bao nhieu nguoi", text)):
        return None
    sources = []
    terms = []
    for applies, article, kind in zip(_dispute_kinds(text), (189, 193, 197),
                                      ("cá nhân", "tập thể về quyền", "tập thể về lợi ích"), strict=True):
        if applies:
            cid = f"{LABOR}#d{article}-k3"
            row = builder._get_chunk_by_id(cid)
            sentence = " ".join((row or {}).get("content", "").split())
            limit = re.search(r"[Tt]rong thời hạn (\d+ ngày(?: làm việc)?) kể từ ngày (?:Ban trọng tài lao động )?được thành lập", sentence)
            if not limit or "phải" not in sentence or "quyết định" not in sentence:
                return None
            sources.append(cid)
            terms.append((article, kind, limit[1]))
    if len({t[2] for t in terms}) != 1:
        return None
    guide = (f"Thời hạn để Ban trọng tài lao động ra quyết định và gửi cho các bên là **{terms[0][2]} kể từ ngày Ban "
             "được thành lập**. Căn cứ áp dụng cho từng loại tranh chấp là " +
             ", ".join(f"khoản 3 Điều {a} (tranh chấp {kind})" for a, kind, _ in terms) + " Bộ luật Lao động.")
    if any(a == 193 for a, _, _ in terms):
        guide += ("\n\nRiêng với tranh chấp tập thể về quyền thuộc điểm b hoặc điểm c khoản 2 Điều 179, nếu xác định "
                  "có hành vi vi phạm pháp luật thì Ban lập biên bản và chuyển hồ sơ đến cơ quan có thẩm quyền xử lý.")
        sources.extend((f"{LABOR}#d179-k2-b", f"{LABOR}#d179-k2-c"))
    return LookupTopic("arbitration_decision_deadline", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(sources))


def arbitration_referral(text: str, query: str) -> LookupTopic | None:
    if ("trong tai lao dong" not in text or "tranh chap" not in text
            or not re.search(r"giai quyet.{0,48}(?:khi nao|trong (?:nhung )?truong hop nao)|"
                             r"khi nao.{0,50}(?:yeu cau|chuyen|giai quyet)|dieu kien.{0,40}(?:yeu cau|chuyen)", text)
            or re.search(r"toa an|doi tuong|thoi hieu|chuyen ho so|dong thoi|dinh cong|thuong mai|"
                         r"khong (?:thi hanh|thuc hien) quyet dinh|bao nhieu ngay", text)):
        return None
    individual, right, interest = _dispute_kinds(text)
    sections = []
    ids = []
    if individual:
        sections.append("**Tranh chấp lao động cá nhân.** Các bên có thể thống nhất yêu cầu trọng tài khi vụ việc "
                        "thuộc diện được miễn hòa giải, hòa giải không thành, hoặc đã hết hạn mà hòa giải viên chưa tiến hành "
                        "hòa giải (khoản 7 Điều 188 và khoản 1 Điều 189). Ngoài ra, nếu một bên không thực hiện thỏa thuận "
                        "trong biên bản hòa giải thành, khoản 6 Điều 188 cho bên kia quyền yêu cầu trọng tài hoặc Tòa án giải quyết.")
        ids.extend(("d188-k6", "d188-k7", "d189-k1"))
    if right or interest:
        who = ("về quyền hoặc về lợi ích" if right and interest else "về quyền" if right else "về lợi ích")
        sections.append(f"**Tranh chấp lao động tập thể {who}.** Các bên phải yêu cầu hòa giải trước. "
                        "Sau đó, các bên có thể đồng thuận chọn trọng tài nếu hòa giải không thành, hết hạn mà hòa giải viên "
                        "chưa tiến hành hòa giải, hoặc một bên không thực hiện thỏa thuận trong biên bản hòa giải thành.")
        if right:
            ids.extend(("d191-k2", "d193-k1"))
        if interest:
            ids.extend(("d195-k2", "d197-k1"))
    details = ("**Thời hạn giải quyết.** Ban trọng tài phải được thành lập trong 07 ngày làm việc kể từ ngày nhận yêu cầu. "
               "Kể từ ngày thành lập, Ban có 30 ngày để ra quyết định giải quyết và gửi cho các bên.")
    if right:
        details += (" Đối với tranh chấp tập thể về quyền thuộc điểm b hoặc c khoản 2 Điều 179, nếu xác định có hành vi "
                    "vi phạm pháp luật, Ban lập biên bản và chuyển hồ sơ đến cơ quan có thẩm quyền theo khoản 3 Điều 193.")
    sections.append(details)
    for active, article in ((individual, 189), (right, 193), (interest, 197)):
        if active:
            ids.extend((f"d{article}-k2", f"d{article}-k3"))
    guide = "Việc yêu cầu Hội đồng trọng tài lao động phụ thuộc vào loại tranh chấp.\n\n"
    guide += "\n\n".join(f"{i}. {section}" for i, section in enumerate(sections, 1))
    return LookupTopic("labor_arbitration_referral", "", (), guide, applicability_query=query,
                       exact_chunk_ids=tuple(f"{LABOR}#{part}" for part in ids))


def arbitration_appointment(text: str, query: str) -> LookupTopic | None:
    panel = "ban trong tai lao dong" in text
    council = "hoi dong trong tai lao dong" in text
    if ((panel or council) and re.search(r"may (?:nguoi|trong tai vien)|bao nhieu (?:nguoi|thanh vien|trong tai vien)|"
                                         r"thanh phan|co cau thanh vien|thuoc nhung co quan|gom nhung dai dien", text)
            and not re.search(r"luong|thu lao|thoi han|nhiem ky|ngay|bao lau|thuong mai|muc phat", text)):
        parts, refs = [], []
        if panel:
            parts.append("**Ban trọng tài giải quyết một vụ tranh chấp thường có 03 người.** Mỗi bên tranh chấp chọn "
                         "một trọng tài viên từ danh sách. Hai người này thống nhất chọn một trọng tài viên khác làm "
                         "Trưởng Ban. Nếu hai bên cùng chọn một trọng tài viên thì Ban chỉ có **01 người**, chính là "
                         "người đã được chọn (khoản 4 Điều 185 Bộ luật Lao động).")
            refs.append(f"{LABOR}#d185-k4")
        if council:
            parts.append("**Hội đồng trọng tài lao động có ít nhất 15 trọng tài viên.** Chủ tịch UBND cấp tỉnh quyết "
                         "định số lượng. Ba phía đề cử số người ngang nhau, mỗi phía ít nhất 05 người. Đó là cơ quan "
                         "chuyên môn về lao động thuộc UBND cấp tỉnh, công đoàn cấp tỉnh và các tổ chức đại diện người "
                         "sử dụng lao động trên địa bàn tỉnh (các tổ chức này thống nhất đề cử). Nhóm do cơ quan "
                         "chuyên môn đề cử có Chủ tịch Hội đồng là đại diện lãnh đạo và thư ký là công chức của "
                         "cơ quan này (khoản 2 Điều 185 Bộ luật Lao động).")
            refs.append(f"{LABOR}#d185-k2")
        return LookupTopic("labor_arbitration_membership", "", (), "\n\n".join(parts),
                           applicability_query=query, exact_chunk_ids=tuple(refs))
    if (panel and re.search(r"(?:lam viec|quyet dinh).{0,35}nguyen tac|nguyen tac.{0,35}(?:lam viec|ra quyet dinh)", text)
            and not re.search(r"thuong mai|thoi han|khoi kien|khong thi hanh", text)):
        guide = ("**Ban trọng tài lao động làm việc tập thể và quyết định theo đa số.** Nếu hai bên cùng chọn "
                 "một trọng tài viên, Ban chỉ có người đó và chính người đó quyết định. Căn cứ là khoản 5 và "
                 "điểm c khoản 4 Điều 185 Bộ luật Lao động.")
        return LookupTopic("labor_arbitration_voting", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d185-k5", f"{LABOR}#d185-k4-c"))
    if ("trong tai vien lao dong" in text and re.search(r"nhiem ky|thoi (?:gian|han) bo nhiem", text)
            and not re.search(r"thu lao|muc tien|tieu chuan|ho so|co quan nao|trong tai thuong mai|bao nhieu nguoi", text)):
        guide = ("**Thời gian bổ nhiệm của trọng tài viên lao động đi theo nhiệm kỳ của Hội đồng trọng tài lao động.** "
                 "Khoản 1 Điều 185 Bộ luật Lao động quy định Hội đồng có nhiệm kỳ **05 năm**.\n\n"
                 "Nếu một trọng tài viên được bổ sung hoặc thay thế giữa nhiệm kỳ thì người đó chỉ được bổ nhiệm "
                 "cho **phần thời gian còn lại của nhiệm kỳ Hội đồng**. Khi hết thời gian bổ nhiệm, họ có thể được "
                 "xem xét bổ nhiệm lại nếu đủ tiêu chuẩn, điều kiện và tiếp tục được đề cử theo khoản 4 Điều 99 "
                 "Nghị định 145/2020/NĐ-CP.")
        return LookupTopic("labor_arbitrator_term", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d185-k1", f"{DECREE}#d99-k4"))
    if ("trong tai" not in text or not re.search(r"\b(?:ai|co quan nao|nguoi nao|tham quyen)\b", text)
            or re.search(r"thu lao|tien luong|tien boi thuong|xet xu|phuc tham|thuong mai|the thao|bong da|tran dau|"
                         r"tieu chuan|thoi han|thoi hieu|tu cach|thay doi trong tai vien|mien nhiem", text)):
        return None
    if "truong ban trong tai" in text and re.search(r"chon|cu|chi dinh|quyet dinh", text):
        ordinary = ("Đại diện mỗi bên tranh chấp chọn một trọng tài viên. Hai trọng tài viên này thống nhất "
                    "chọn một trọng tài viên khác làm Trưởng Ban theo điểm a và điểm b khoản 4 Điều 185 Bộ luật Lao động.")
        deadlock = ("Nếu hai trọng tài viên đã được chọn không thống nhất được với nhau, **Chủ tịch Hội đồng trọng "
                    "tài lao động** quyết định chọn một trọng tài viên khác làm Trưởng Ban theo khoản 2 Điều 102 "
                    "Nghị định 145/2020/NĐ-CP.")
        guide = f"{deadlock}\n\n{ordinary}" if re.search(r"khong (?:thong nhat|thoa thuan|chon duoc)", text) else f"{ordinary}\n\n{deadlock}"
        if "lao dong" not in text:
            guide = "Đối với tranh chấp lao động, " + guide[:1].lower() + guide[1:]
        ids = (f"{LABOR}#d185-k4-a", f"{LABOR}#d185-k4-b", f"{DECREE}#d102-k2")
    elif ("hoi dong trong tai lao dong" in text and "thanh lap" in text
          and not re.search(r"ban trong tai|truong ban|thanh phan|bao nhieu|nhiem ky|trong tai vien", text)):
        guide = ("**Chủ tịch Ủy ban nhân dân cấp tỉnh** quyết định thành lập Hội đồng trọng tài lao động. "
                 "Chủ tịch UBND cấp tỉnh cũng bổ nhiệm Chủ tịch, thư ký và các trọng tài viên của Hội đồng "
                 "theo khoản 1 Điều 185 Bộ luật Lao động.")
        ids = (f"{LABOR}#d185-k1",)
    else:
        return None
    return LookupTopic("arbitration_appointment", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def arbitration_and_court(text: str, query: str) -> LookupTopic | None:
    nonperformance = bool(re.search(r"khong (?:thi hanh|thuc hien|chap hanh) quyet dinh", text))
    simultaneous = bool(re.search(r"dong thoi|cung (?:mot )?luc|song song", text))
    court = bool(re.search(r"toa an|khoi kien|ra toa", text))
    followup = nonperformance and "trong tai lao dong" in text and re.search(r"lam gi|xu ly|dinh cong|co quyen gi|yeu cau", text)
    if ("trong tai" not in text or not (court or followup)
            or not (nonperformance or simultaneous or re.search(r"(?:chua|khong) (?:duoc thanh lap|ra quyet dinh)", text))
            or re.search(r"thuong mai|thoi hieu|khieu nai|tinh hop phap cua (?:cuoc )?dinh cong|"
                         r"chuyen ho so|bien ban vi pham|khoi to|muc phat|xu phat|boi thuong", text)):
        return None
    after_decision = nonperformance and not simultaneous
    individual, right, interest = _dispute_kinds(text)
    parts = []
    ids = []
    if right or individual:
        scope = ("tranh chấp lao động cá nhân hoặc tranh chấp lao động tập thể về quyền" if right and individual
                 else "tranh chấp lao động tập thể về quyền" if right else "tranh chấp lao động cá nhân")
        articles = ("Điều 189 và Điều 193" if right and individual else "Điều 193" if right else "Điều 189")
        if individual:
            ids.extend(f"{LABOR}#d189-k{k}" for k in ((5,) if after_decision else (1, 2, 3, 4, 5)))
        if right:
            ids.extend(f"{LABOR}#d193-k{k}" for k in ((6,) if after_decision else (2, 3, 4, 5, 6)))
        if after_decision:
            parts.append(f"**Các bên có quyền yêu cầu Tòa án giải quyết** {scope} nếu một bên không thi hành "
                         f"quyết định của Ban trọng tài. Quyền này được quy định tại {articles} Bộ luật Lao động.")
        else:
            parts.append(f"**Với {scope}, hai bên không được đồng thời yêu cầu Tòa án giải quyết khi Hội đồng trọng "
                         f"tài lao động đang giải quyết vụ việc.** Theo {articles} Bộ luật Lao động, các bên có thể "
                         "yêu cầu Tòa án trong ba trường hợp sau.\n\n"
                         "1. Hết **07 ngày làm việc** kể từ ngày nhận được yêu cầu giải quyết mà Ban trọng tài chưa được thành lập.\n\n"
                         "2. Hết **30 ngày** kể từ ngày Ban trọng tài được thành lập mà Ban chưa ra quyết định.\n\n"
                         "3. Ban trọng tài đã ra quyết định nhưng một bên không thi hành.")
    if interest and after_decision:
        ids.append(f"{LABOR}#d197-k4")
        parts.append("Với **tranh chấp tập thể về lợi ích**, nếu người sử dụng lao động không thực hiện quyết định "
                     "thì tổ chức đại diện người lao động là bên tranh chấp có quyền tiến hành thủ tục đình công "
                     "theo khoản 4 Điều 197 Bộ luật Lao động.")
    elif interest:
        ids.extend(f"{LABOR}#{s}" for s in ("d195-k1", "d195-k2", "d197-k4"))
        parts.append("**Với tranh chấp lao động tập thể về lợi ích,** Điều 195 giao việc giải quyết cho hòa giải viên "
                     "lao động và Hội đồng trọng tài lao động. Các bên phải qua thủ tục hòa giải trước. Tòa án không "
                     "phải cơ quan giải quyết yêu cầu về lợi ích này. Trong lúc Hội đồng đang giải quyết, tổ chức đại "
                     "diện người lao động không được đình công. Nếu hết hạn mà Ban chưa được thành lập hoặc chưa ra "
                     "quyết định, hoặc người sử dụng lao động không thực hiện quyết định, tổ chức đại diện người lao "
                     "động là bên tranh chấp có quyền tiến hành thủ tục đình công theo khoản 4 Điều 197.")
    return LookupTopic("arbitration_and_court", "", (), "\n\n".join(parts), applicability_query=query, exact_chunk_ids=tuple(ids))


def strike_leadership(request: str, query: str) -> LookupTopic | None:
    dispute_type = re.search(r"(?:loai|nhung) tranh chap (?:lao dong )?(?:tap the )?nao|"
                             r"tranh chap (?:lao dong )?(?:tap the )?(?:ve quyen hay ve loi ich|nao)", request)
    leadership = re.search(
            r"lanh dao dinh cong|ai (?:co quyen |duoc )?to chuc dinh cong|to chuc nao.{0,32}dinh cong|"
            r"to chuc dai dien.{0,72}co (?:duoc|quyen) dinh cong", request)
    if ("dinh cong" not in request or not (dispute_type or leadership)
            or re.search(r"tien luong|muc phat|boi thuong|thu tuc yeu cau toa|toa an|bat hop phap|"
                         r"cam dinh cong|hoan dinh cong|ngung dinh cong|gui cho ai|gui den dau|noi dung quyet dinh", request)):
        return None
    first = ("**Chỉ tranh chấp lao động tập thể về lợi ích** mới có thể dẫn đến đình công theo Điều 199 Bộ luật Lao động."
             if dispute_type else "**Tổ chức đại diện người lao động** là chủ thể được tổ chức và lãnh đạo đình công.")
    answer = (first + "\n\n1. Tổ chức đại diện người lao động phải có quyền thương "
              "lượng tập thể và chính tổ chức đó phải là một bên của tranh chấp lao động tập thể **về lợi ích** "
              "(Điều 198 và Điều 199 Bộ luật Lao động).\n\n"
              "2. **Khi nào tổ chức được tiến hành thủ tục?** Khi hòa giải không thành hoặc hết thời hạn mà hòa giải "
              "viên chưa tiến hành hòa giải. Nếu các bên đã chọn trọng tài, tổ chức có quyền tiến hành thủ tục khi ban "
              "trọng tài không được thành lập, ban đã thành lập nhưng không ra quyết định, hoặc người sử dụng lao động "
              "không thực hiện quyết định. Khoản 3 Điều 196 cũng cho phép chọn trọng tài hoặc tiến hành thủ tục đình "
              "công khi một bên không thực hiện thỏa thuận trong biên bản hòa giải thành.\n\n"
              "3. **Trước khi ngừng việc**, tổ chức phải lấy ý kiến về đình công. Khi trên 50% số người được lấy ý kiến "
              "đồng ý, tổ chức ra quyết định bằng văn bản và gửi thông báo ít nhất **05 ngày làm việc** trước ngày "
              "bắt đầu. Đến thời điểm đó, nếu người sử dụng lao động vẫn không chấp nhận giải quyết yêu cầu thì tổ "
              "chức mới tiến hành đình công.")
    refs = ("d198", "d199", "d199-k1", "d199-k2", "d196-k3", "d196-k3-a", "d196-k3-b",
            "d200-k1", "d200-k2", "d201-k1", "d202-k1", "d202-k3", "d202-k4")
    return LookupTopic("strike_leadership", "", (), answer, applicability_query=query,
                       exact_chunk_ids=tuple(f"{LABOR}#{ref}" for ref in refs))
