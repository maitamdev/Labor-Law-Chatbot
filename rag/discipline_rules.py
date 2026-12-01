"""Resolve a single question about disciplinary procedure from its applicable provision."""
from __future__ import annotations

import re

from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.statutory_lookup import DECREE, LABOR, LookupTopic, _has_separate_requests


def disciplinary_rule(query: str, builder: ContextBuilder | None = None) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (re.search(r"phat tien|phat moi lan|(?:cat|tru)(?: thang)?(?: vao)? luong|"
                  r"\b(?:cat|tru) \d+(?: \d+)* (?:nghin|ngan|trieu|dong)(?: dong)? (?:vao|tu|tren) (?:tien )?luong\b", q)
            and re.search(r"ky luat|di (?:muon|tre)", q)
            and re.search(r"cong ty|xuong|chu su dung|nguoi su dung lao dong|doanh nghiep|sep|noi quy", q)
            and not re.search(r"boi thuong|thiet hai|tai san|xu phat|muc phat|khieu nai|khoi kien|tra lai|sa thai", q)
            and not _has_separate_requests(query)):
        return LookupTopic("disciplinary_wage_deduction", "", (),
                           "**Công ty không được phạt tiền hoặc trừ lương bạn để xử lý kỷ luật.** "
                           "Khoản 2 Điều 127 Bộ luật Lao động cấm dùng phạt tiền, cắt lương thay việc xử lý kỷ luật. "
                           "Dù nội quy có ghi mức phạt, công ty cũng không thể dựa vào đó để trừ lương vì nội quy "
                           "phải phù hợp với pháp luật theo khoản 2 Điều 118.",
                           exact_chunk_ids=(f"{LABOR}#d127-k2", f"{LABOR}#d118-k2"))
    if ("tam dinh chi" in q and "luong" in q and re.search(r"khong (?:bi (?:xu ly )?|xu ly )ky luat", q)
            and re.search(r"tra (?:du|het|khong)|luong con lai|phai tra|tra luong|huong luong", q)
            and not re.search(r"bao lau|thoi han|boi thuong|khieu nai|khoi kien|trinh tu|thu tuc|thai san|phep nam", q)
            and not _has_separate_requests(query)):
        return LookupTopic("full_pay_after_suspension", "", (),
                           "**Công ty phải trả đủ lương cho thời gian bạn bị tạm đình chỉ** nếu sau đó bạn "
                           "không bị xử lý kỷ luật (khoản 4 Điều 128 Bộ luật Lao động). Khoản tiền bạn được "
                           "tạm ứng theo khoản 2 cùng điều là một phần của tiền lương này. Công ty phải trả "
                           "tiếp phần còn thiếu để bạn nhận đủ lương.",
                           exact_chunk_ids=(f"{LABOR}#d128-k4", f"{LABOR}#d128-k2"))
    if (re.search(r"(?:hop |xu ly |xem xet )+boi thuong thiet hai", q)
            and re.search(r"(?:dang (?:trong thoi gian )?(?:mang thai|nghi thai san)|nuoi con duoi 12 thang)", q)
            and re.search(r"co (?:duoc|the)|duoc phep|co quyen", q)
            and not re.search(r"khong (?:con |phai )?dang|da het|sau khi|chua mang thai|bao nhieu tien|thoi hieu", q)):
        return LookupTopic("material_liability_protected_period", "", (),
                           "**Không.** Công ty phải chờ hết thời gian được bảo vệ mới được xử lý bồi thường thiệt hại. "
                           "Khoản 2 Điều 72 Nghị định 145/2020/NĐ-CP áp dụng thời gian bảo vệ tại khoản 4 Điều 122 "
                           "Bộ luật Lao động cho việc xử lý bồi thường. Điểm d khoản này bảo vệ lao động nữ mang thai "
                           "và người lao động đang nghỉ thai sản hoặc nuôi con dưới 12 tháng tuổi.",
                           exact_chunk_ids=(f"{DECREE}#d72-k2", f"{LABOR}#d122-k4-d"))
    if ("thoi hieu" in q and "boi thuong" in q and re.search(r"tai san|thiet hai|vat chat", q)
            and re.search(r"xu ly|nguoi lao dong", q) and not _has_separate_requests(query)
            and not re.search(r"khoi kien|toa an|khieu nai|dan su|tranh chap|lai suat|tai nan|"
                              r"cham dut|sa thai|dao tao|tinh tu ngay nao neu|\d+[ /-]\d+", q)):
        return LookupTopic("material_liability_deadline", "", (),
                           "**Thời hiệu thông thường là 6 tháng** kể từ ngày người lao động có hành vi gây thiệt hại "
                           "tài sản (khoản 1 Điều 72 Nghị định 145/2020/NĐ-CP). Khi hết thời gian được bảo vệ theo "
                           "khoản 4 Điều 122 Bộ luật Lao động, nếu thời hiệu đã hết hoặc chỉ còn dưới 60 ngày thì "
                           "được kéo dài thời hiệu xử lý bồi thường, nhưng **không quá 60 ngày kể từ ngày kết thúc "
                           "thời gian được bảo vệ** (khoản 3 Điều 72).",
                           exact_chunk_ids=(f"{DECREE}#d72-k1", f"{DECREE}#d72-k2", f"{DECREE}#d72-k3", f"{LABOR}#d122-k4"))
    if ("ky luat" not in q or len(q.split()) > 65 or _has_separate_requests(query)
            or re.search(r"tranh chap|khieu nai|khoi kien|muc phat|boi thuong|bao nhieu tien|quyet dinh (?:so|ngay)|"
                         r"\d+[ /-]\d+[ /-]\d+|toi da vi pham|hom qua|chua ro|khong biet ro", q)):
        return None

    if (builder and re.search(r"xoa (?:bo |hinh thuc )?ky luat", q)
            and not re.search(r"giam thoi han|sa thai|vi pham moi|lai vi pham|tiep tuc vi pham|\d+", q)):
        cid = f"{LABOR}#d126-k1"
        provision = (builder._get_chunk_by_id(cid) or {}).get("content", "")
        forms = re.findall(r"(khiển trách|kéo dài thời hạn nâng lương|cách chức) sau (\d+) (tháng|năm)", provision)
        if len(forms) != 3 or "kể từ ngày bị xử lý, nếu không tiếp tục vi phạm" not in provision:
            return None
        requested = [form for form in forms if fold_vietnamese(form[0]) in q]
        if len(requested) == 1:
            name, value, unit = requested[0]
            guide = (f"Với hình thức {name}, người lao động đương nhiên được xóa kỷ luật **sau {int(value)} {unit} "
                     "kể từ ngày bị xử lý**, nếu trong thời gian đó người lao động không tiếp tục vi phạm kỷ luật lao động.")
        else:
            guide = ("Nếu người lao động không tiếp tục vi phạm kỷ luật lao động, thời gian để được đương nhiên "
                     "xóa kỷ luật được tính từ ngày bị xử lý và phụ thuộc vào hình thức kỷ luật.\n\n" +
                     "\n\n".join(f"{i}. **{name.capitalize()}** được xóa sau {int(value)} {unit}."
                                 for i, (name, value, unit) in enumerate(requested or forms, 1)))
        return LookupTopic("disciplinary_expungement", "", (), guide + " Căn cứ khoản 1 Điều 126 Bộ luật Lao động.",
                           applicability_query=query, exact_chunk_ids=(cid,))
    if (re.search(r"hop (?:xu ly )?ky luat", q) and re.search(r"bo (?:qua |luon )?(?:buoc )?hop|"
                                                               r"khong (?:can |phai )?hop", q)
            and "sa thai" in q and not re.search(r"khong co mat|vang mat|hoan hop|thay doi lich", q)):
        refs = [f"{LABOR}#d122-k1", "ND_145_2020#d70-k2-a", "ND_145_2020#d70-k2-c", "ND_145_2020#d70-k3"]
        guide = ("**Không. Công ty vẫn phải tổ chức họp xử lý kỷ luật.** Chứng cứ giúp công ty chứng minh lỗi của "
                 "người lao động. Công ty phải thông báo cuộc họp cho các thành phần phải tham dự ít nhất "
                 "5 ngày làm việc trước ngày họp, tiến hành cuộc họp và lập biên bản theo Điều 122 Bộ luật Lao động "
                 "và Điều 70 Nghị định 145/2020/NĐ-CP.")
        if re.search(r"trom cap|lay trom", q) and re.search(r"noi lam viec|noi .{0,20}lam viec", q):
            refs.insert(0, f"{LABOR}#d125-k1")
            guide += " Trộm cắp tại nơi làm việc có thể là căn cứ sa thải theo khoản 1 Điều 125."
        return LookupTopic("disciplinary_hearing", "", (), guide, exact_chunk_ids=tuple(refs))
    permission = re.search(r"co (?:bi |duoc |the )?(?:ra quyet dinh )?(?:xu ly )?ky luat|duoc phep xu ly ky luat|"
                           r"(?:co )?bi xu ly ky luat.{0,12}khong", q)
    protected = []
    if permission and not re.search(r"bo viec|sa thai|thoi hieu|tai pham|boi thuong|sau khi|chua tung|khong con|"
                                    r"(?:vo|con gai) (?:cua toi )?(?:dang )?mang thai|tro len|chia tay|hop dong", q):
        if re.search(r"(?:nghi|dieu tri) om dau|nghi om|dieu duong|nghi viec duoc.{0,26}dong y", q):
            protected.append(("a", "Công ty không được xử lý kỷ luật bạn trong thời gian bạn nghỉ ốm đau, điều dưỡng hoặc nghỉ việc được công ty đồng ý."))
        if re.search(r"tam giu|tam giam", q):
            protected.append(("b", "Công ty không được xử lý kỷ luật bạn trong thời gian bạn đang bị tạm giữ hoặc tạm giam."))
        if re.search(r"mang thai|nghi thai san|nuoi con (?:duoi|chua (?:du|tron)) 12 thang", q):
            protected.append(("d", "Công ty không được xử lý kỷ luật lao động nữ đang mang thai. Người lao động đang nghỉ thai sản hoặc đang nuôi con dưới 12 tháng tuổi cũng được bảo vệ trong thời gian đó."))
    if protected:
        lines = [f"{message} (Điểm {point} khoản 4 Điều 122 Bộ luật Lao động.)" for point, message in protected]
        guide = lines[0] if len(lines) == 1 else "\n\n".join(f"{i}. {s}" for i, s in enumerate(lines, 1))
        refs = ("d122-k4", *(f"d122-k4-{point}" for point, _ in protected))
    elif permission and "benh" in q and re.search(r"mat kha nang (?:nhan thuc|dieu khien hanh vi)", q):
        guide = ("Công ty không được xử lý kỷ luật nếu **tại thời điểm thực hiện hành vi vi phạm**, bạn đang mắc "
                 "bệnh tâm thần hoặc bệnh khác làm mất khả năng nhận thức hoặc khả năng điều khiển hành vi. "
                 "Khoản 5 Điều 122 Bộ luật Lao động yêu cầu xem xét ảnh hưởng của bệnh đúng vào thời điểm vi phạm.")
        refs = ("d122-k5",)
    elif (re.search(r"(?:nhieu|hai|2) hinh thuc|vua khien trach vua", q)
            and re.search(r"(?:mot|1|cung mot|nhieu) (?:hanh vi|vi pham)", q)):
        guide = ("**Công ty chỉ được áp dụng một hình thức kỷ luật cho một hành vi vi phạm.** Nếu bạn đồng thời có "
                 "nhiều hành vi vi phạm, công ty chỉ được áp dụng hình thức cao nhất tương ứng với hành vi nặng nhất "
                 "(khoản 2 và khoản 3 Điều 122 Bộ luật Lao động).")
        refs = ("d122-k2", "d122-k3")
    elif (re.search(r"luat su|tu bao chua|nho .{1,24}bao chua", q)
          and not re.search(r"phi|uy quyen|vang mat|bao truoc|khong co mat", q)):
        guide = ("Bạn có quyền **tự bào chữa, nhờ luật sư hoặc nhờ tổ chức đại diện người lao động bào chữa** tại "
                 "buổi xử lý kỷ luật. Nếu bạn chưa đủ 15 tuổi, người đại diện theo pháp luật của bạn cũng phải tham gia "
                 "(điểm c khoản 1 Điều 122 Bộ luật Lao động).")
        refs = ("d122-k1-c",)
    elif re.search(r"chung minh (?:duoc )?loi|thu thap chung cu", q) and re.search(r"chu the nao|(?:ben|nguoi) nao|ai (?:phai|co)", q):
        guide = ("**Công ty phải chứng minh được lỗi của người lao động** trước khi xử lý kỷ luật, theo điểm a "
                 "khoản 1 Điều 122 Bộ luật Lao động. Nếu công ty không chứng minh được lỗi thì chưa đủ điều kiện "
                 "để xử lý kỷ luật bạn về hành vi đó.")
        refs = ("d122-k1-a",)
    elif ("tham gia" in q and re.search(r"to chuc dai dien nguoi lao dong|cong doan", q)
          and re.search(r"cuoc hop|hop xu ly", q) and not re.search(r"vang mat|xac nhan|tu choi|bi moi|thong bao", q)):
        guide = ("Nếu bạn là thành viên của tổ chức đại diện người lao động tại cơ sở, tổ chức đó phải được tham gia "
                 "việc xử lý kỷ luật bạn. Điểm b khoản 1 Điều 122 Bộ luật Lao động gắn yêu cầu này với tư cách "
                 "thành viên của người bị xử lý kỷ luật.")
        refs = ("d122-k1-b",)
    elif ("noi lam viec" in q and ("sa thai" in q or "hinh thuc ky luat nao cao nhat" in q)
          and re.search(r"co (?:the|quyen|duoc)|hinh thuc.{0,25}cao nhat", q)
          and not re.search(r"khong (?:co|quy dinh|phai|chung minh)|chua|bi to|nghi ngo|gia mao|"
                            r"thu tuc|tham quyen|thoi hieu|tai pham|ngoai noi|thai san|mang thai|\d", q)):
        acts = {"trom cap": "trộm cắp", "tham o": "tham ô", "danh bac": "đánh bạc",
                "co y gay thuong tich": "cố ý gây thương tích", "su dung ma tuy": "sử dụng ma túy"}
        matched = [name for term, name in acts.items() if term in q]
        harassment = "quay roi tinh duc" in q
        if bool(matched) == harassment:
            return None
        if harassment:
            guide = ("**Có.** Công ty có thể sa thải người lao động có hành vi quấy rối tình dục tại nơi làm việc "
                     "nếu nội quy lao động của công ty có quy định về hành vi đó (khoản 2 Điều 125 Bộ luật Lao động).")
            refs = ("d125-k2", "d122-k1-a")
        else:
            guide = ("Công ty có thể áp dụng hình thức **sa thải** nếu người lao động có hành vi "
                     + " hoặc ".join(matched) + " tại nơi làm việc (khoản 1 Điều 125 Bộ luật Lao động).")
            refs = ("d125-k1", "d122-k1-a")
        guide += " Khi xử lý kỷ luật, công ty phải chứng minh lỗi của người lao động (điểm a khoản 1 Điều 122)."
    elif ("tam dinh chi" in q and re.search(r"bao lau|bao nhieu ngay|may ngay|thoi han|toi da", q)
          and not re.search(r"tien luong|tam ung|doi luong|tham quyen|to chuc dai dien|trinh tu|thu tuc", q)):
        guide = ("Trong trường hợp thông thường, công ty chỉ được tạm đình chỉ công việc **tối đa 15 ngày**. "
                 "Trong trường hợp đặc biệt, thời hạn tối đa là **90 ngày**. Khi hết thời hạn, công ty phải "
                 "nhận người lao động trở lại làm việc (khoản 2 Điều 128 Bộ luật Lao động).")
        refs = ("d128-k2",)
    elif "thoi hieu" in q and not re.search(r"xoa ky luat|tham quyen|bi huy|da het|da qua|sau khi|buoc thoi viec", q):
        sensitive = (re.search(r"tai chinh|tai san|bi mat cong nghe|bi mat kinh doanh", q)
                     and not re.search(r"khong (?:lien quan|thuoc)|ngoai (?:nhom|truong hop|cac hanh vi)", q))
        ordinary = "Thời hiệu xử lý kỷ luật thông thường là **6 tháng kể từ ngày xảy ra hành vi vi phạm**."
        special = ("Nếu vi phạm liên quan trực tiếp đến tài chính, tài sản hoặc tiết lộ bí mật công nghệ, bí mật "
                   "kinh doanh của công ty, thời hiệu là **12 tháng kể từ ngày xảy ra hành vi vi phạm**.")
        guide = (special if sensitive else ordinary) + " (Khoản 1 Điều 123 Bộ luật Lao động.)"
        refs = ("d123-k1",)
        ago = re.search(r"\b(?:cach day (\d+) (thang|nam)|(\d+) (thang|nam) (?:truoc|roi))\b", q)
        if ago:
            before = q[:ago.start()]
            after = q[ago.end():]
            if not (re.search(r"(?:vi pham|hanh vi|xay ra).{0,35}$", before)
                    or re.match(r"\s+(?:toi|ho|nhan vien|nguoi lao dong|anh ay|chi ay)?\s*(?:da )?vi pham", after)
                    or re.search(r"\bxay ra\s*$", before)):
                ago = None
        if ago and not re.search(r"(?:gan|hon|khoang|chua du) \d+|nghi (?:om|thai san)|tam (?:giu|giam)", q):
            count, unit = ago.group(1, 2) if ago[1] else ago.group(3, 4)
            elapsed_months = int(count) * (12 if unit == "nam" else 1)
            if elapsed_months > (12 if sensitive else 6):
                interval = f"{int(count)} " + ("năm" if unit == "nam" else "tháng")
                guide = (f"Với dữ kiện vi phạm xảy ra cách đây {interval}, **công ty đã hết thời hiệu thông thường** "
                         "nếu không có căn cứ kéo dài thời hiệu. " + guide)
        if not sensitive and (ago or not re.search(r"thong thuong|binh thuong", q)):
            guide += " " + special
        if ago or re.search(r"toi da|keo dai|gia han|nghi om|thai san|tam giam|tam giu", q):
            guide += (" Khi hết thời gian được bảo vệ theo khoản 4 Điều 122, nếu thời hiệu đã hết hoặc còn dưới "
                      "60 ngày, công ty được kéo dài thời hiệu nhưng tối đa 60 ngày kể từ ngày hết thời gian được "
                      "bảo vệ (khoản 2 Điều 123).")
            refs = ("d123-k1", "d123-k2", "d122-k4")
    else:
        return None
    return LookupTopic("disciplinary_procedure", "", (), guide, applicability_query=query,
                       exact_chunk_ids=tuple(f"{LABOR}#{r}" for r in refs))
