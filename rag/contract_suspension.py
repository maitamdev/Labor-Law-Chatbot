"""Identify the ground, pay and return-to-work rules for a suspended labor contract."""
from __future__ import annotations

import re

from rag.conversational import fold_vietnamese
from rag.statutory_lookup import LABOR, LookupTopic, _has_separate_requests, _question_fragments

_GROUNDS = (
    ("a", r"nghia vu quan su|nhap ngu|dan quan tu ve",
     "Bạn thuộc trường hợp tạm hoãn hợp đồng khi thực hiện nghĩa vụ quân sự hoặc nghĩa vụ tham gia Dân quân tự vệ."),
    ("b", r"tam giam|tam giu",
     "Nếu bạn bị tạm giữ hoặc tạm giam theo quy định về tố tụng hình sự, hợp đồng lao động được tạm hoãn trong thời gian này."),
    ("c", r"truong giao duong|co so giao duc bat buoc|cai nghien",
     "Khi người lao động phải chấp hành quyết định đưa vào trường giáo dưỡng, cơ sở cai nghiện bắt buộc hoặc "
     "cơ sở giáo dục bắt buộc, người lao động thuộc trường hợp tạm hoãn hợp đồng. Điều kiện là có quyết định áp dụng biện pháp bắt buộc."),
    ("d", r"mang thai|thai nhi|thai ky",
     "Nếu cơ sở khám bệnh, chữa bệnh có thẩm quyền xác nhận việc tiếp tục làm việc sẽ ảnh hưởng xấu tới thai nhi, "
     "lao động nữ mang thai có quyền tạm hoãn hợp đồng hoặc đơn phương chấm dứt hợp đồng. Người lao động phải "
     "thông báo cho công ty kèm theo xác nhận này (khoản 1 Điều 138)."),
    ("đ", r"bo nhiem.{0,45}(?:quan ly|giam doc)|quan ly doanh nghiep.{0,35}(?:mot thanh vien|nha nuoc)",
     "Bạn thuộc trường hợp tạm hoãn nếu được bổ nhiệm làm người quản lý doanh nghiệp của công ty trách nhiệm hữu hạn "
     "một thành viên do Nhà nước nắm giữ 100% vốn điều lệ. Chỉ giữ chức danh quản lý ở một doanh nghiệp có vốn nhà nước "
     "chưa đủ để áp dụng quy định này."),
    ("e", r"dai dien chu so huu nha nuoc|phan von nha nuoc|dai dien von nha nuoc",
     "Người lao động được tạm hoãn khi được ủy quyền thực hiện quyền, trách nhiệm của đại diện chủ sở hữu nhà nước "
     "đối với phần vốn nhà nước tại doanh nghiệp."),
    ("g", r"von (?:cua )?doanh nghiep.{0,55}(?:doanh nghiep|cong ty) khac|dau tu (?:tai|vao) doanh nghiep khac",
     "Người lao động được tạm hoãn khi được ủy quyền thực hiện quyền, trách nhiệm của doanh nghiệp đối với phần vốn "
     "của chính doanh nghiệp đầu tư tại doanh nghiệp khác."),
)


def contract_suspension_topic(query: str) -> LookupTopic | None:
    t = fold_vietnamese(query)
    if not re.search(r"hdld|hop dong|nguoi lao dong|quan he lao dong|noi lam viec|cong ty", t):
        return None
    grounds = [(point, guide) for point, signal, guide in _GROUNDS if re.search(signal, t)]
    status = re.search(r"xu ly (?:the nao|ra sao)|tinh trang|con hieu luc|tu (?:dong|cham dut)|"
                       r"nhan lai|tro lai lam|quay lai|tiep nhan|cham dut ngay", t)
    if "tam hoan" not in t and not (grounds and status):
        return None
    if re.search(r"dien tu|thong diep du lieu|bao hiem|bhxh|tro cap|thai san|tam dinh chi|"
                 r"thu viec|khieu nai|khoi kien|xu phat|boi thuong|ky luat|tinh tien|phep nam|lam them|"
                 r"phu luc|gia mao|tam hoan nghia vu quan su|thi hanh an|ket an|phat tu", t):
        return None
    if _has_separate_requests(query):
        # A second legal question must not be silently consumed as part of the first one.
        parts = [fold_vietnamese(x) for x in _question_fragments(query)]
        known = r"tam hoan|quyen loi|luong|loi ich|tro lai|nhan lai|quay lai|co mat|thoi han|thoi gian|thai nhi"
        if any(not re.search(known, x) for x in parts if re.search(r"(?:khong|the nao|bao lau|may ngay|bao nhieu|gi)$", x)):
            return None
    pay = re.search(r"luong|quyen loi|loi ich|quyen (?:theo|da (?:giao ket|thoa thuan))", t)
    back = re.search(r"tro lai|quay (?:tro )?lai|nhan (?:lai|vao lam)|co mat|tiep nhan|di lam lai", t)
    late = re.search(r"khong (?:den |quay |quay tro |tro )?(?:co mat|lai lam|tro lai|den lam)|vang mat|"
                     r"het .{0,32}(?:ma|van) khong (?:den|quay|tro|di lam)", t)
    expiry = re.search(r"(?:hop dong(?: lao dong)?|hdld) (?:da |lai |se |thi |cung )?het (?:thoi )?han(?! tam hoan)|"
                       r"het (?:thoi )?han (?:cua )?(?:hdld|hop dong)", t)
    end = re.search(r"cham dut|duoi viec|sa thai", t)
    custodial_measure = any(point in {"b", "c"} for point, _ in grounds)
    representation = any(point in {"đ", "e", "g"} for point, _ in grounds)
    if grounds and not end and (status or ((custodial_measure or representation) and not pay)):
        back = True
    other_ground = re.search(r"truong hop khac|ngoai (?:cac |nhung )?truong hop|hai ben (?:tu )?thoa thuan|"
                             r"hai ben (?:cung )?dong y|vi viec rieng|ly do (?:ca nhan|gia dinh)", t)
    if not grounds and other_ground and (not pay or re.search(r"ngoai (?:cac )?truong hop|truong hop khac", t)) and not (back or expiry):
        grounds.append(("h", "Với lý do ngoài các trường hợp luật liệt kê, hai bên vẫn có thể thỏa thuận tạm hoãn "
                             "hợp đồng. Cần có sự đồng ý của cả người lao động và công ty về việc tạm hoãn."))
    if not grounds and not (pay or back or late or expiry):
        return None
    if end and not (late or expiry or grounds):
        return None
    if end and not (late or expiry) and re.search(r"(?:cong ty|nguoi su dung lao dong).{0,30}(?:don phuong|sa thai|duoi viec)", t):
        return None

    sections, ids = [], []
    automatic = re.search(r"duong nhien|mac nhien|chi (?:vi|can)|tu dong", t)
    for point, guide in grounds:
        if point == "d" and automatic:
            guide = "Riêng việc đang mang thai chưa đủ để áp dụng quyền tạm hoãn theo Điều 138. " + guide
        sections.append(f"{guide} Căn cứ là điểm {point} khoản 1 Điều 30 Bộ luật Lao động.")
        ids.append(f"{LABOR}#d30-k1-{point}")
        if point == "d":
            ids.append(f"{LABOR}#d138-k1")
            if re.search(r"thoi (?:gian|han)|bao lau|toi thieu|bao nhieu ngay|may ngay|chi dinh tam nghi", t):
                sections.append("Bạn và công ty thỏa thuận thời gian tạm hoãn. Nếu cơ sở khám bệnh, chữa bệnh có thẩm "
                                "quyền chỉ định thời gian tạm nghỉ, thời gian hai bên thỏa thuận phải ít nhất bằng thời gian "
                                "được chỉ định. Nếu không có chỉ định về thời gian, hai bên thỏa thuận thời gian tạm hoãn "
                                "(khoản 2 Điều 138).")
                ids.append(f"{LABOR}#d138-k2")
    if end and grounds and not (late or expiry) and not any(p == "d" for p, _ in grounds):
        sections.append("Tạm hoãn chỉ làm gián đoạn việc thực hiện hợp đồng. Riêng sự kiện nêu trên chưa làm hợp đồng "
                        "tự động chấm dứt. Khi hết thời hạn tạm hoãn, việc trở lại làm việc thực hiện theo Điều 31.")
        back = True
    if pay or (grounds and not (back or end or expiry or automatic) and not re.search(r"thoi gian|thoi han|thu tuc|bao lau|bao nhieu", t)):
        agreed_benefit = pay and "thoa thuan" in t and re.search(r"van (?:tra|huong|nhan)|tiep tuc (?:tra|huong)|giu (?:lai|nguyen)", t)
        if agreed_benefit:
            sections.append("Có. Hai bên có thể thỏa thuận tiếp tục trả một khoản lương hoặc duy trì một quyền lợi cụ "
                            "thể trong thời gian tạm hoãn. Theo khoản 2 Điều 30 Bộ luật Lao động, người lao động không "
                            "mặc nhiên hưởng các khoản theo hợp đồng trong thời gian này, nhưng thỏa thuận khác của hai "
                            "bên hoặc quy định khác của pháp luật vẫn được áp dụng.")
        else:
            sections.append("Trong thời gian tạm hoãn, người lao động không hưởng lương và các quyền, lợi ích đã giao kết "
                            "trong hợp đồng, trừ khi hai bên có thỏa thuận khác hoặc pháp luật có quy định khác "
                            "(khoản 2 Điều 30 Bộ luật Lao động).")
        ids.append(f"{LABOR}#d30-k2")
    if expiry:
        sections.append("Nếu hợp đồng xác định thời hạn đã hết hạn trong lúc tạm hoãn, công ty không đương nhiên phải "
                        "nhận người lao động trở lại theo hợp đồng đó. Hết hạn là căn cứ chấm dứt tại khoản 1 Điều 34. "
                        "Riêng thành viên ban lãnh đạo tổ chức đại diện người lao động tại cơ sở đang trong nhiệm kỳ "
                        "được gia hạn hợp đồng đến hết nhiệm kỳ theo khoản 4 Điều 177.")
        ids.extend((f"{LABOR}#d34-k1", f"{LABOR}#d177-k4"))
    if back or late or expiry:
        continuity = "Hợp đồng không tự chấm dứt chỉ vì quyết định này. " if custodial_measure else ""
        sections.append(continuity + "Nếu hợp đồng còn thời hạn, người lao động phải có mặt tại nơi làm việc trong "
                        "**15 ngày kể từ ngày hết thời hạn tạm hoãn** và công ty phải nhận người lao động trở lại làm "
                        "công việc đã giao kết, trừ khi hai bên có thỏa thuận khác hoặc pháp luật quy định khác "
                        "(Điều 31 Bộ luật Lao động).")
        ids.append(f"{LABOR}#d31")
    if late and not expiry:
        sections.append("Nếu đã hết thời hạn phải có mặt mà người lao động vẫn không trở lại, công ty **có quyền "
                        "đơn phương chấm dứt hợp đồng và không phải báo trước** theo điểm d khoản 1 và khoản 3 Điều 36. "
                        "Công ty cần kiểm tra hai bên có thỏa thuận thời hạn khác hoặc pháp luật có quy định khác hay không.")
        ids.extend((f"{LABOR}#d36-k1-d", f"{LABOR}#d36-k3"))
        if re.search(r"mang thai|nuoi con duoi|dang nghi thai san", t):
            sections.append("Nếu tại thời điểm đó người lao động đang mang thai, nghỉ thai sản hoặc nuôi con dưới "
                            "12 tháng tuổi, công ty không được thực hiện quyền đơn phương chấm dứt hợp đồng "
                            "(khoản 3 Điều 37).")
            ids.append(f"{LABOR}#d37-k3")
    if not sections:
        return None
    guide = sections[0] if len(sections) == 1 else "\n\n".join(f"{i}. {s}" for i, s in enumerate(sections, 1))
    return LookupTopic("contract_suspension", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))
