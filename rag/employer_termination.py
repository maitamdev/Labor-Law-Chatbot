"""Apply the employer's statutory ground and notice rule to the facts actually asked about."""
from __future__ import annotations

import re

from rag.conversational import fold_vietnamese
from rag.employee_questions import notice_contract, notice_occupation
from rag.statutory_lookup import DECREE, LABOR, LookupTopic, _has_separate_requests, _question_fragments

_EMPLOYER = r"(?:nguoi su dung lao dong|nsdld|cong ty|doanh nghiep|chu su dung lao dong)"
_ACTION = r"(?:don phuong (?:cham dut|ket thuc)|cham dut (?:hop dong|hdld)|cho (?:toi |nhan vien |nguoi lao dong )?(?:thoi viec|nghi viec))"
_PERFORMANCE = r"(?:khong (?:hoan thanh|dat) (?:cong viec|nhiem vu|chi tieu|kpi)|danh gia muc do hoan thanh cong viec)"
_REMEDIES = re.compile(r"boi thuong|muc phat|xu phat|khieu nai|khoi kien|tro cap|mat viec lam|"
                       r"ky luat|sa thai|thoi hieu|tien luong|tien thuong|bao hiem|xin nghi viec|tranh chap|"
                       r"cham dut (?:hop dong |hdld )?trai (?:phap )?luat.*(?:nghia vu|hau qua|trach nhiem)")
_SPECIAL = re.compile(r"dac thu|to lai|tau bay|phi cong|thuyen vien|quan ly doanh nghiep")
_ILLNESS_AS_GROUND = re.compile(r"\bcan cu don phuong(?: cham dut(?: (?:hdld|hop dong(?: lao dong)?))?)? "
                                r"(?:do|vi) (?:om dau|tai nan)\b")
_WORKER_FACING_TERMINATION = re.compile(r"\b(?:nguoi lao dong|nld|nhan vien|toi|em)\b.{0,145}"
                                        r"\bbi (?:don phuong cham dut|cho thoi viec)\b")
_GROUNDS = (
    ("a", _PERFORMANCE),
    ("b", r"(?:om dau|bi om|tai nan|kha nang lao dong).{0,80}(?:dieu tri|hoi phuc|binh phuc)|"
          r"(?:dieu tri|binh phuc).{0,75}(?:om dau|tai nan|kha nang lao dong)|"
          r"\bdieu tri\b.{0,65}\bchua (?:hoi|binh) phuc\b|diem b khoan 1 dieu 36"),
    ("c", r"thien tai|hoa hoan|dich benh nguy hiem|dich hoa|di doi|thu hep san xuat"),
    ("đ", r"(?:du|den|toi) tuoi (?:nghi|ve) huu"),
    ("e", r"(?:tu y bo viec|tu y nghi viec|vang mat).{0,95}(?:lien tuc|lien tiep|ly do chinh dang)"),
    ("g", r"(?:nguoi lao dong|nld|ung vien).{0,55}(?:khong trung thuc|gian doi|sai su that)|"
          r"(?:khong trung thuc|gian doi).{0,65}(?:tuyen dung nguoi lao dong|anh huong den viec tuyen dung)"),
)


_TREATMENT_LENGTH = re.compile(r"\bdieu tri(?: lien tuc)? (?:it nhat |toi thieu )?(?:bao lau|may thang|bao nhieu thang)\b|"
                               r"\b(?:nguong|thoi gian) dieu tri\b.{0,35}\b(?:bao lau|the nao|bao nhieu|may thang)\b|"
                               r"\b(?:ty le|bao nhieu phan)\b.{0,30}\bthoi han (?:hop dong|hdld)\b")


def _medical_ground(text: str, contract: tuple[str, str, str, int | None] | None) -> str:
    limits = {
        "a": "điều trị đủ **12 tháng liên tục**",
        "b": "điều trị đủ **06 tháng liên tục**",
        "c": "điều trị **quá một nửa thời hạn hợp đồng**",
    }
    if contract:
        label, _, band, months = contract
        if _TREATMENT_LENGTH.search(text):
            return (f"Với {label}, người lao động phải {limits[band]}. Công ty chỉ có căn cứ đơn phương chấm dứt "
                    "hợp đồng khi hết thời gian điều trị đó mà **khả năng lao động vẫn chưa hồi phục** "
                    "(điểm b khoản 1 Điều 36 Bộ luật Lao động).")
        threshold = {"a": 12, "b": 6, "c": months / 2 if months else None}[band]
        actual = re.search(r"\bdieu tri (?:lien tuc )?(?:du |duoc |da )?(\d{1,2}) thang(?: lien tuc)?\b", text)
        if (actual and threshold is not None and "lien tuc" in actual[0]
                and not re.search(r"khong lien tuc|chua (?:duoc )?dieu tri|chua du \d+ thang|gian doan", text)):
            enough = int(actual[1]) > threshold if band == "c" else int(actual[1]) >= threshold
            if not enough:
                return (f"**Chưa đủ thời gian để công ty chấm dứt hợp đồng theo căn cứ ốm đau, tai nạn.** Với {label}, "
                        f"người lao động phải {limits[band]} và khả năng lao động vẫn chưa hồi phục. "
                        f"Thời gian điều trị liên tục {int(actual[1])} tháng bạn nêu chưa đạt điều kiện này.")
            if re.search(r"(?:kha nang lao dong|suc khoe) (?:van )?chua (?:hoi|binh) phuc", text):
                return (f"**Có. Công ty có căn cứ đơn phương chấm dứt hợp đồng** theo điểm b khoản 1 Điều 36. "
                        f"Với {label}, luật yêu cầu người lao động {limits[band]}. Người lao động trong tình huống "
                        f"đã điều trị liên tục {int(actual[1])} tháng và khả năng lao động vẫn chưa hồi phục.")
        return (f"Với {label}, công ty chỉ có thể dùng căn cứ ốm đau, tai nạn tại điểm b khoản 1 Điều 36 "
                f"khi người lao động đã {limits[band]} và **khả năng lao động vẫn chưa hồi phục**.")
    return ("Công ty có thể chấm dứt hợp đồng theo điểm b khoản 1 Điều 36 nếu người lao động bị ốm đau hoặc tai nạn, "
            "khả năng lao động vẫn chưa hồi phục và đã điều trị đủ thời gian tương ứng.\n\n"
            "1. Hợp đồng không xác định thời hạn yêu cầu **12 tháng điều trị liên tục**.\n"
            "2. Hợp đồng xác định thời hạn từ 12 đến 36 tháng yêu cầu **06 tháng điều trị liên tục**.\n"
            "3. Với hợp đồng dưới 12 tháng, thời gian điều trị phải **quá một nửa thời hạn hợp đồng**.")


def _employer_notice_rule(text: str, query: str) -> LookupTopic | None:
    contract = notice_contract(text)
    if not contract or "bao truoc" not in text or not re.search(r"bao lau|may ngay|bao nhieu ngay|thoi han", text):
        return None
    if (re.search(r"khong (?:can |phai )?bao truoc|mien bao truoc|vi pham|ly do|co duoc|"
                  r"trai luat|tam hoan|thu viec|om dau|tai nan|dieu tri|bo viec|khi nao", text)
            or _has_separate_requests(query)):
        return None
    contract_label, duration, band, _ = contract
    special_point = "b" if band == "c" else "a"
    special = "một phần tư thời hạn hợp đồng" if band == "c" else "120 ngày"
    role = notice_occupation(text)
    if role:
        if re.search(r"khong (?:lam|phai|thuoc)|co (?:phai|thuoc).{0,45}dac thu|chua ro", text):
            return None
        _, occupation_point, _ = role
        role_id = f"{DECREE}#d7-k1" + (f"-{occupation_point}" if occupation_point else "")
        guide = (f"Với {contract_label} trong ngành, nghề, công việc đặc thù tại khoản 1 Điều 7 Nghị định "
                 f"145/2020/NĐ-CP, **công ty phải báo trước ít nhất {special}** khi chấm dứt theo căn cứ phải "
                 f"báo trước. Thời hạn này được quy định tại điểm {special_point} khoản 2 Điều 7 theo điểm d khoản 2 "
                 f"Điều 36 Bộ luật Lao động. Với công việc thông thường, mức tương ứng của loại hợp đồng này là {duration}.")
        return LookupTopic("special_employer_notice", "", (), guide, applicability_query=query, exact_chunk_ids=(
            f"{LABOR}#d36-k2-d", role_id, f"{DECREE}#d7-k2-{special_point}", f"{LABOR}#d36-k2-{band}"))
    if _SPECIAL.search(text):
        return None
    ids = [f"{LABOR}#d36-k2", f"{LABOR}#d36-k2-{band}", f"{LABOR}#d36-k1-b"]
    if band != "c":
        ids.append(f"{LABOR}#d36-k2-c")
    ids.extend((f"{LABOR}#d36-k2-d", f"{DECREE}#d7-k2-{special_point}"))
    guide = (f"Với {contract_label} và công việc thông thường, **công ty phải báo trước ít nhất {duration}** "
             f"theo điểm {band} khoản 2 Điều 36 Bộ luật Lao động khi áp dụng căn cứ tại điểm a, c, đ hoặc g khoản 1.\n\n"
             "Nếu chấm dứt vì người lao động ốm đau, tai nạn đủ điều kiện tại điểm b khoản 1 Điều 36, "
             "công ty phải báo trước ít nhất **03 ngày làm việc**. "
             f"Riêng người làm ngành, nghề, công việc đặc thù quy định tại Điều 7 Nghị định 145/2020/NĐ-CP, "
             f"với loại hợp đồng này, công ty phải báo trước ít nhất {special}.")
    return LookupTopic("ordinary_employer_notice", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def _protected_period(text: str, query: str) -> LookupTopic | None:
    if (_has_separate_requests(query) or re.search(r"het han (?:hop dong|hdld)|thoa thuan cham dut|"
                                                  r"tinh ngay|bao nhieu ngay phep|tien phep|muc huong|"
                                                  r"da (?:het|hoi phuc)|sau khi (?:het|nghi xong)", text)):
        return None
    in_treatment = re.search(r"(?:dang|trong thoi gian) (?:duoc )?(?:dieu tri|dieu duong)|"
                             r"(?:om dau|tai nan|benh nghe nghiep).{0,45}(?:dieu tri|dieu duong)", text)
    sick = in_treatment and re.search(r"chi dinh|bac si|co so kham|co so y te", text)
    time_off = re.search(r"(?:dang|trong (?:luc|khi|thoi gian)) (?:duoc )?(?:nghi )?"
                         r"(?:phep nam|nghi phep|hang nam|viec rieng)|"
                         r"(?:ky|dot|thoi gian) nghi (?:hang nam|phep nam|viec rieng)|"
                         r"(?:ngay |ky |dot )?nghi (?:khac|khong (?:huong )?luong).{0,70}(?:dong y|chap thuan)", text)
    maternity = re.search(r"\b(?:dang )?(?:mang thai|nghi thai san|nuoi con (?:nho )?(?:duoi|chua du) 12 thang)\b", text)
    if maternity and re.search(r"(?:vo|chong|ban gai|con gai) (?:toi |em |minh )?(?:dang )?(?:mang thai|nghi thai san)|"
                               r"(?:khong|chua) (?:con |dang )?(?:mang thai|nghi thai san|nuoi con)|"
                               r"vi (?:ly do )?(?:ket hon|mang thai|nghi thai san)", text):
        return None
    if sum(bool(item) for item in (sick, time_off, maternity)) != 1:
        return None
    if sick:
        ids = (f"{LABOR}#d37-k1", f"{LABOR}#d36-k1-b")
        guide = ("**Trong thời gian người lao động đang điều trị, điều dưỡng theo chỉ định của cơ sở khám bệnh, "
                 "chữa bệnh có thẩm quyền, công ty không được đơn phương chấm dứt hợp đồng.** Khoản 1 Điều 37 "
                 "áp dụng khi người lao động ốm đau, bị tai nạn hoặc mắc bệnh nghề nghiệp.\n\n"
                 "Ngoại lệ tại điểm b khoản 1 Điều 36 chỉ áp dụng khi đã điều trị đủ thời gian luật định cho loại "
                 "hợp đồng và **khả năng lao động vẫn chưa hồi phục**.")
        if re.search(r"\d+ thang|bao lau|bao nhieu thang", text):
            guide += "\n\n" + _medical_ground(text, notice_contract(text))
    elif time_off:
        ids = (f"{LABOR}#d37-k2",)
        guide = ("**Công ty không được đơn phương chấm dứt hợp đồng trong thời gian người lao động đang nghỉ hằng năm, "
                 "nghỉ việc riêng hoặc nghỉ theo trường hợp khác đã được công ty đồng ý.** Khoản 2 Điều 37 Bộ luật Lao động "
                 "bảo vệ người lao động trong các khoảng thời gian này.")
    else:
        ids = (f"{LABOR}#d37-k3",)
        guide = ("**Công ty không được đơn phương chấm dứt hợp đồng** khi lao động nữ đang mang thai hoặc khi người lao động "
                 "đang nghỉ thai sản hay nuôi con dưới 12 tháng tuổi (khoản 3 Điều 37 Bộ luật Lao động). "
                 "Quy định về nuôi con dưới 12 tháng tuổi áp dụng cho cả người cha và người mẹ.")
    return LookupTopic("protected_employer_termination", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def _wrongful_termination(text: str, query: str) -> LookupTopic | None:
    if not (re.search(rf"{_EMPLOYER} (?:da )?don phuong cham dut", text)
            and re.search(r"trai (?:phap )?luat", text)
            and re.search(r"nghia vu|trach nhiem|quay lai|tro lai|nhan lai|tiep tuc lam viec|boi thuong", text)):
        return None
    if re.search(r"co (?:phai |bi coi la )?trai|trai (?:phap )?luat khong|"
                 r"khieu nai|khoi kien|thoi hieu|muc phat|xu phat|thue|tinh (?:tien|so tien)|\d+ (?:trieu|dong)", text):
        return None
    worker_declines = bool(re.search(r"(?:nguoi lao dong|nld|toi|em) khong (?:muon|dong y) "
                                     r"(?:tiep tuc|tro lai|quay lai|lam viec)", text))
    employer_declines = bool(re.search(rf"{_EMPLOYER} khong (?:muon |dong y )?nhan lai", text))
    returning = re.search(r"(?:muon|yeu cau|dong y) (?:duoc )?(?:quay lai|tro lai|tiep tuc lam viec)", text)
    ids = [f"{LABOR}#d41-k1"]
    if employer_declines:
        lead = ("Công ty chỉ có thể chấm dứt theo khoản 3 Điều 41 khi **người lao động đồng ý**. Nếu họ muốn trở lại "
                "và không đồng ý chấm dứt, công ty vẫn phải nhận họ trở lại theo hợp đồng.")
    elif worker_declines:
        lead = "Khi người lao động **không muốn tiếp tục làm việc**, khoản 2 Điều 41 quy định các khoản công ty phải trả để chấm dứt hợp đồng."
    else:
        lead = ("Khi công ty đơn phương chấm dứt hợp đồng trái pháp luật và người lao động muốn quay lại, "
                "**công ty phải nhận người lao động trở lại theo hợp đồng đã giao kết** theo khoản 1 Điều 41.")
    points = ["Công ty phải trả tiền lương và đóng bảo hiểm xã hội, bảo hiểm y tế, bảo hiểm thất nghiệp cho những ngày "
              "người lao động không được làm việc.",
              "Công ty phải trả thêm **ít nhất 02 tháng tiền lương theo hợp đồng**. Nếu công ty còn vi phạm thời hạn "
              "báo trước, công ty phải trả thêm tiền lương tương ứng với những ngày thiếu báo trước."]
    if returning and not (worker_declines or employer_declines):
        points.append("Nếu vị trí hoặc công việc cũ không còn, hai bên thỏa thuận sửa đổi, bổ sung hợp đồng. Khi được nhận "
                      "lại, người lao động phải hoàn trả trợ cấp thôi việc, trợ cấp mất việc làm mà công ty đã trả, nếu có.")
    else:
        if worker_declines or not employer_declines:
            points.append("Nếu người lao động không muốn tiếp tục làm việc, công ty còn phải trả **trợ cấp thôi việc** "
                          "theo Điều 46 khi đủ điều kiện (khoản 2 Điều 41).")
            ids.append(f"{LABOR}#d41-k2")
        if employer_declines or not worker_declines:
            points.append("Nếu công ty không muốn nhận lại và người lao động đồng ý, ngoài các khoản tại khoản 1 và trợ cấp "
                          "thôi việc theo Điều 46, hai bên phải thỏa thuận một khoản bồi thường thêm **ít nhất 02 tháng "
                          "tiền lương theo hợp đồng** (khoản 3 Điều 41).")
            ids.append(f"{LABOR}#d41-k3")
        ids.append(f"{LABOR}#d46-k1")
    guide = lead + "\n\n" + "\n\n".join(f"{index}. {p}" for index, p in enumerate(points, 1))
    return LookupTopic("employer_unlawful_termination", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))


def employer_termination_topic(query: str) -> LookupTopic | None:
    text = fold_vietnamese(query)
    if not _has_separate_requests(query):
        wrongful = _wrongful_termination(text, query)
        if wrongful:
            return wrongful
    if _REMEDIES.search(text) or len(text.split()) > 160:
        return None
    performance_policy = re.search(_PERFORMANCE, text) and re.search(r"quy che|tieu chi danh gia", text)
    illness_as_ground = bool(_ILLNESS_AS_GROUND.search(text))
    employer_action = bool(re.search(_EMPLOYER, text) and (re.search(_ACTION, text) or performance_policy))
    if not (employer_action or illness_as_ground or _WORKER_FACING_TERMINATION.search(text)):
        return None
    if re.search(r"(?:nguoi lao dong|nld|toi) (?:co the |co quyen |muon |tu )?(?:don phuong|cham dut|nghi ngay)", text):
        return None
    protection = _protected_period(text, query)
    if protection:
        return protection
    grounds = [point for point, signals in _GROUNDS if re.search(signals, text) or (point == "b" and illness_as_ground)]
    if re.search(r"thay doi co cau|sap nhap|thai san|mang thai|nuoi con|nghi phep|nghi hang nam", text):
        return None
    if not grounds and employer_action:
        return _employer_notice_rule(text, query)
    if len(grounds) != 1:
        return None
    if _has_separate_requests(query):
        scopes = _ACTION + r"|bao truoc|binh phuc|tham khao y kien|" + "|".join(pattern for _, pattern in _GROUNDS)
        if any(not re.search(scopes, fold_vietnamese(part)) for part in _question_fragments(query)):
            return None
    point = grounds[0]
    contract = notice_contract(text)
    ids = [f"{LABOR}#d36-k1-{point}"]
    if point == "a":
        guide = ("Công ty có thể đơn phương chấm dứt hợp đồng nếu người lao động **thường xuyên không hoàn thành công việc "
                 "theo hợp đồng**, căn cứ vào tiêu chí trong quy chế đánh giá của công ty (điểm a khoản 1 Điều 36). "
                 "Nhận xét riêng của người quản lý chưa đủ để kết luận người lao động thuộc trường hợp này.\n\n"
                 "Công ty ban hành quy chế đánh giá. Nếu tại nơi làm việc có tổ chức đại diện người lao động tại cơ sở, "
                 "công ty **phải tham khảo ý kiến của tổ chức này** khi ban hành quy chế.")
    elif point == "b":
        guide = _medical_ground(text, contract)
        if not _TREATMENT_LENGTH.search(text) or re.search(r"(?:sau|khi) (?:khi )?.{0,40}binh phuc", text):
            guide += " Khi sức khỏe người lao động bình phục, công ty có trách nhiệm xem xét việc tiếp tục giao kết hợp đồng với họ."
    elif point == "c":
        guide = ("Công ty chỉ có quyền chấm dứt hợp đồng theo điểm c khoản 1 Điều 36 nếu **đã tìm mọi biện pháp khắc phục "
                 "mà vẫn buộc phải giảm chỗ làm việc**. Nguyên nhân phải là thiên tai, hỏa hoạn, dịch bệnh nguy hiểm, "
                 "địch họa hoặc việc di dời, thu hẹp sản xuất, kinh doanh theo yêu cầu của cơ quan nhà nước có thẩm quyền.")
    elif point == "đ":
        guide = ("Khi người lao động **đủ tuổi nghỉ hưu theo Điều 169**, công ty có quyền đơn phương chấm dứt hợp đồng, "
                 "**trừ khi hai bên có thỏa thuận khác** (điểm đ khoản 1 Điều 36). Với người làm việc trong điều kiện "
                 "bình thường, tuổi nghỉ hưu áp dụng theo lộ trình cho lao động nam và nữ tại khoản 2 Điều 169.")
        ids.append(f"{LABOR}#d169-k2")
    elif point == "e":
        days = re.search(r"\b(\d+) ngay lam viec (?:lien tuc|lien tiep)\b", text)
        reason = re.search(r"\b(?:khong (?:co )?ly do chinh dang|vo ly do)\b", text)
        rule = ("Công ty được đơn phương chấm dứt hợp đồng **không cần báo trước** nếu người lao động tự ý "
                "bỏ việc **từ 05 ngày làm việc liên tục trở lên mà không có lý do chính đáng** "
                "(điểm e khoản 1 và khoản 3 Điều 36 Bộ luật Lao động).")
        # A quoted threshold, a bound and an established count are different evidence.
        bounded = bool(days and re.search(r"\b(?:duoi|hon|qua|chua (?:du|toi)|it hon|toi da) $", text[:days.start()]))
        disputed = re.search(r"nhung|benh vien|giay xac nhan|cho rang|gian doan|khong lien tuc", text)
        if not days or bounded or disputed:
            guide = rule
        elif int(days[1]) < 5:
            guide = f"**Chưa đủ.** {int(days[1])} ngày làm việc liên tục chưa đạt ngưỡng luật quy định. " + rule
        elif reason and "bao truoc" in text:
            guide = ("**Công ty không phải báo trước.** Khi người lao động tự ý bỏ việc từ 05 ngày làm việc liên tục "
                     "trở lên mà không có lý do chính đáng, điểm e khoản 1 Điều 36 cho phép công ty đơn phương chấm dứt "
                     "hợp đồng và khoản 3 Điều 36 miễn nghĩa vụ báo trước.")
        else:
            guide = ("**Có.** " if reason else "") + rule
        ids.append(f"{LABOR}#d36-k3")
    else:
        if re.search(r"\b(?:moi|bat (?:ky|cu)) (?:sai (?:lech|sot)|thong tin)|"
                     r"\bkhong (?:lam )?anh huong (?:den |toi )?(?:viec |ket qua |quyet dinh )?tuyen dung", text):
            lead = "**Không.** "
        else:
            lead = ""
        guide = (lead + "Công ty có thể đơn phương chấm dứt hợp đồng theo điểm g khoản 1 Điều 36 khi người lao động cung cấp "
                 "thông tin không trung thực lúc giao kết hợp đồng và **thông tin đó ảnh hưởng đến việc tuyển dụng**. "
                 "Theo khoản 2 Điều 16, đây phải là thông tin người lao động có nghĩa vụ cung cấp, chẳng hạn trình độ "
                 "học vấn, kỹ năng nghề hoặc tình trạng sức khỏe theo yêu cầu liên quan trực tiếp đến việc giao kết hợp đồng.")
        ids.append(f"{LABOR}#d16-k2")
    if ("bao truoc" in text or point == "đ" or (point == "b" and not _TREATMENT_LENGTH.search(text))) and point != "e":
        if _SPECIAL.search(text):
            return None
        notice = ("03 ngày làm việc", "c") if point == "b" else contract[1:3] if contract else None
        if notice:
            days, band = notice
            guide += f"\n\nVới công việc thông thường, công ty phải báo trước ít nhất **{days}** theo điểm {band} khoản 2 Điều 36."
            ids.append(f"{LABOR}#d36-k2-{band}")
        else:
            guide += ("\n\nVới công việc thông thường, công ty phải báo trước ít nhất 45 ngày nếu hợp đồng không xác định "
                      "thời hạn, 30 ngày nếu hợp đồng từ 12 đến 36 tháng, hoặc 03 ngày làm việc nếu hợp đồng dưới 12 tháng.")
            ids.extend(f"{LABOR}#d36-k2-{p}" for p in "abc")
        if point == "đ":
            guide += " Một số ngành, nghề, công việc đặc thù có thời hạn báo trước riêng theo điểm d khoản 2 Điều 36."
            ids.append(f"{LABOR}#d36-k2-d")
    return LookupTopic("employer_termination_ground", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))
