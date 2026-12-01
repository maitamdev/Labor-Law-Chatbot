"""Verified ND135 full text & appendices (signed PDF pages 1–15) plus ND158/partial-validity sync."""
from __future__ import annotations

from typing import Any

from config.metadata_registry import VERIFIED_METADATA
from config.provision_validity import provision_metadata
from ingestion.schemas import LegalChunk
from scripts.repair_corpus_v3 import format_retrieval_text

DOC = "ND_135_2020"
SOURCE_FILE = "data/raw/official_digital/135_2020_ND_CP_signed.pdf"
SOURCE_SHA256 = "3e14d2e05041c12b6d71739dbb958015e0604eed41a6432e6d8cbbd4276455b0"
SOURCE_URL = "https://datafiles.chinhphu.vn/cpp/files/vbpq/2020/11/135.signed.pdf"
REPEAL_FILE = "data/raw/official_digital/158_2025_ND_CP_congbao.pdf"
REPEAL_SHA256 = "8510dd44ff77c794399b8bec9a228c0a4e6c7af671ea5367b597c04e2bce803f"

TITLES = {
    "1": "Phạm vi điều chỉnh",
    "2": "Đối tượng áp dụng",
    "3": "Thời điểm nghỉ hưu và thời điểm hưởng chế độ hưu trí",
    "4": "Tuổi nghỉ hưu trong điều kiện lao động bình thường",
    "5": "Nghỉ hưu ở tuổi thấp hơn tuổi nghỉ hưu trong điều kiện lao động bình thường",
    "6": "Nghỉ hưu ở tuổi cao hơn tuổi nghỉ hưu trong điều kiện lao động bình thường",
    "7": "Quy định chuyển tiếp",
    "8": "Hiệu lực thi hành",
    "9": "Trách nhiệm hướng dẫn thi hành",
    "Phụ lục I": "Lộ trình tuổi nghỉ hưu trong điều kiện lao động bình thường gắn với tháng, năm sinh tương ứng",
    "Phụ lục II": "Tuổi nghỉ hưu thấp nhất gắn với tháng, năm sinh tương ứng",
    "Phụ lục III": "Công việc khai thác than trong hầm lò",
}

UNDERGROUND_COAL_JOBS: tuple[str, ...] = (
    "1. Khai thác mỏ hầm lò.",
    "2. Khoan đá bằng búa máy cầm tay trong hầm lò.",
    "3. Đội viên cứu hộ mỏ.",
    "4. Sửa chữa cơ điện trong hầm lò.",
    "5. Vận hành trạm quạt khí nén, điện, diezel, trạm xạc ắc quy trong hầm lò.",
    "6. Thợ sắt, thợ thoát nước trong hầm lò.",
    "7. Vận tải than trong hầm lò.",
    "8. Đo khí, đo gió, trực cửa gió, trắc địa, KCS trong hầm lò.",
    "9. Công nhân vận hành, sửa chữa các thiết bị trong hầm lò.",
    "10. Vận hành và phụ tàu điện, tàu ắc quy trong hầm lò.",
    "11. Vận hành, sửa chữa, nạp ắc quy trong hầm lò.",
    "12. Nghiệm thu các sản phẩm trong hầm lò.",
    "13. Thủ kho các loại trong hầm lò.",
    "14. Bảo vệ kho trong hầm lò.",
    "15. Quét dọn hầm vệ sinh, nạo vét bùn trong hầm lò.",
    "16. Vận chuyển vật liệu trong hầm lò.",
    "17. Trực gác tín hiệu trong hầm lò.",
    "18. Phục vụ bồi dưỡng trong hầm lò.",
    "19. Lắp đặt, sửa chữa hệ thống thông tin liên lạc trong hầm lò.",
    "20. Vận hành trạm mạng trong hầm lò.",
    "21. Trực gác cửa gió trong hầm lò.",
    "22. Chỉ đạo kỹ thuật trực tiếp trong hầm lò.",
    "23. Chỉ đạo sản xuất trực tiếp trong hầm lò (quản đốc, phó quản đốc, đội trưởng lò, lò trưởng).",
    "24. Nhân viên, công nhân giám sát an toàn trong hầm lò.",
)


def _format_age(months_total: int) -> str:
    years, months = divmod(months_total, 12)
    return f"{years} tuổi" + (f" {months} tháng" if months else "")


def _build_birth_schedule(
    *,
    appendix_label: str,
    appendix_title: str,
    subject_label: str,
    start_year: int,
    base_age_months: int,
    step_months: int,
    group_size: int,
    num_groups: int,
    final_birth_from: str,
    final_age_years: int,
) -> tuple[str, list[dict[str, str]]]:
    """Build exact birth-month schedule verified against signed PDF pages 7–14."""
    table_rows: list[dict[str, str]] = []
    md_lines = [
        f"{appendix_label} - {appendix_title} ({subject_label}, ban hành kèm theo Nghị định số 135/2020/NĐ-CP ngày 18 tháng 11 năm 2020):",
        "",
        "| Thời điểm sinh | Tuổi nghỉ hưu | Thời điểm hưởng lương hưu |",
        "| --- | --- | --- |",
    ]
    for g in range(num_groups):
        age_months = base_age_months + step_months * g
        age_str = _format_age(age_months)
        for i in range(group_size):
            birth_idx = start_year * 12 + (group_size * g + i)
            b_year, b_m0 = divmod(birth_idx, 12)
            b_month = b_m0 + 1
            pension_idx = birth_idx + age_months + 1
            p_year, p_m0 = divmod(pension_idx, 12)
            p_month = p_m0 + 1
            birth_str = f"{b_month}/{b_year}"
            pension_str = f"{p_month}/{p_year}"
            table_rows.append(
                {
                    "birth_month_year": birth_str,
                    "retirement_age": age_str,
                    "pension_start_month_year": pension_str,
                }
            )
            md_lines.append(f"| {birth_str} | {age_str} | {pension_str} |")
    final_age_str = f"{final_age_years} tuổi"
    final_note = f"Tháng liền kề sau tháng người lao động đủ {final_age_years} tuổi"
    table_rows.append(
        {
            "birth_month_year": f"Từ tháng {final_birth_from} trở đi",
            "retirement_age": final_age_str,
            "pension_start_month_year": final_note,
        }
    )
    md_lines.append(f"| Từ tháng {final_birth_from} trở đi | {final_age_str} | {final_note} |")
    return "\n".join(md_lines), table_rows


# Article, clause, point, first/last signed-PDF page, exact prose/table transcription.
EXCERPTS: list[tuple[str, str, str, int, int, str]] = [
    ("1", "", "", 1, 1, "Nghị định này quy định chi tiết Điều 169 của Bộ luật Lao động về tuổi nghỉ hưu."),
    ("2", "1", "", 1, 1, "1. Người lao động và người sử dụng lao động quy định tại các khoản 1, 2 và 3 Điều 2 của Bộ luật Lao động."),
    ("2", "2", "", 1, 1, "2. Cơ quan, tổ chức và cá nhân có liên quan đến bảo hiểm xã hội."),
    (
        "3",
        "1",
        "",
        1,
        1,
        "1. Thời điểm nghỉ hưu là kết thúc ngày cuối cùng của tháng đủ tuổi nghỉ hưu theo quy định.\n"
        "Đối với trường hợp người lao động tiếp tục làm việc sau khi đã đủ tuổi nghỉ hưu theo quy định thì thời điểm nghỉ hưu là thời điểm chấm dứt hợp đồng lao động.",
    ),
    ("3", "2", "", 1, 1, "2. Thời điểm hưởng chế độ hưu trí là bắt đầu ngày đầu tiên của tháng liền kề sau thời điểm nghỉ hưu."),
    (
        "3",
        "3",
        "",
        1,
        1,
        "3. Trường hợp hồ sơ của người lao động không xác định được ngày, tháng sinh mà chỉ có năm sinh thì lấy ngày 01 tháng 01 của năm sinh để làm căn cứ xác định thời điểm nghỉ hưu và thời điểm hưởng chế độ hưu trí.",
    ),
    ("4", "", "", 2, 2, "Tuổi nghỉ hưu của người lao động trong điều kiện lao động bình thường theo khoản 2 Điều 169 của Bộ luật Lao động được quy định cụ thể như sau:"),
    (
        "4",
        "1",
        "",
        2,
        2,
        "1. Kể từ ngày 01 tháng 01 năm 2021, tuổi nghỉ hưu của người lao động trong điều kiện lao động bình thường là đủ 60 tuổi 03 tháng đối với lao động nam và đủ 55 tuổi 04 tháng đối với lao động nữ; sau đó, cứ mỗi năm tăng thêm 03 tháng đối với lao động nam cho đến khi đủ 62 tuổi vào năm 2028 và cứ mỗi năm tăng thêm 04 tháng đối với lao động nữ cho đến khi đủ 60 tuổi vào năm 2035.",
    ),
    (
        "4",
        "2",
        "",
        2,
        2,
        "2. Lộ trình điều chỉnh tuổi nghỉ hưu của người lao động quy định tại khoản 1 Điều này được thực hiện theo bảng dưới đây:\n\n"
        "| Năm nghỉ hưu (nam) | Tuổi nghỉ hưu (nam) | Năm nghỉ hưu (nữ) | Tuổi nghỉ hưu (nữ) |\n"
        "| --- | --- | --- | --- |\n"
        "| 2021 | 60 tuổi 3 tháng | 2021 | 55 tuổi 4 tháng |\n"
        "| 2022 | 60 tuổi 6 tháng | 2022 | 55 tuổi 8 tháng |\n"
        "| 2023 | 60 tuổi 9 tháng | 2023 | 56 tuổi |\n"
        "| 2024 | 61 tuổi | 2024 | 56 tuổi 4 tháng |\n"
        "| 2025 | 61 tuổi 3 tháng | 2025 | 56 tuổi 8 tháng |\n"
        "| 2026 | 61 tuổi 6 tháng | 2026 | 57 tuổi |\n"
        "| 2027 | 61 tuổi 9 tháng | 2027 | 57 tuổi 4 tháng |\n"
        "| Từ năm 2028 trở đi | 62 tuổi | 2028 | 57 tuổi 8 tháng |\n"
        "| | | 2029 | 58 tuổi |\n"
        "| | | 2030 | 58 tuổi 4 tháng |\n"
        "| | | 2031 | 58 tuổi 8 tháng |\n"
        "| | | 2032 | 59 tuổi |\n"
        "| | | 2033 | 59 tuổi 4 tháng |\n"
        "| | | 2034 | 59 tuổi 8 tháng |\n"
        "| | | Từ năm 2035 trở đi | 60 tuổi |\n\n"
        "Việc đối chiếu tháng, năm sinh của người lao động tương ứng với tuổi nghỉ hưu quy định tại khoản này theo Phụ lục I ban hành kèm theo Nghị định này.",
    ),
    ("5", "", "", 2, 2, "Nghỉ hưu ở tuổi thấp hơn tuổi nghỉ hưu trong điều kiện lao động bình thường của người lao động theo khoản 3 Điều 169 của Bộ luật Lao động được quy định cụ thể như sau:"),
    (
        "5",
        "1",
        "",
        3,
        3,
        "1. Người lao động thuộc các trường hợp dưới đây có thể nghỉ hưu ở tuổi thấp hơn nhưng không quá 05 tuổi so với tuổi nghỉ hưu quy định tại Điều 4 của Nghị định này tại thời điểm nghỉ hưu, trừ trường hợp pháp luật có quy định khác:",
    ),
    ("5", "1", "a", 3, 3, "a) Người lao động có từ đủ 15 năm trở lên làm nghề, công việc nặng nhọc, độc hại, nguy hiểm hoặc đặc biệt nặng nhọc, độc hại, nguy hiểm thuộc danh mục do Bộ Lao động - Thương binh và Xã hội ban hành."),
    (
        "5",
        "1",
        "b",
        3,
        3,
        "b) Người lao động có từ đủ 15 năm trở lên làm việc ở vùng có điều kiện kinh tế - xã hội đặc biệt khó khăn, bao gồm cả thời gian làm việc ở nơi có phụ cấp khu vực hệ số 0,7 trở lên trước ngày 01 tháng 01 năm 2021.\n"
        "Bộ trưởng Bộ Lao động - Thương binh và Xã hội ban hành danh mục vùng có điều kiện kinh tế - xã hội đặc biệt khó khăn.",
    ),
    ("5", "1", "c", 3, 3, "c) Người lao động bị suy giảm khả năng lao động từ 61% trở lên."),
    ("5", "1", "d", 3, 3, "d) Người lao động có tổng thời gian làm nghề, công việc quy định tại điểm a và thời gian làm việc ở vùng quy định tại điểm b khoản này từ đủ 15 năm trở lên."),
    (
        "5",
        "2",
        "",
        3,
        4,
        "2. Tuổi nghỉ hưu thấp nhất của người lao động quy định tại khoản 1 Điều này được thực hiện theo bảng dưới đây:\n\n"
        "| Năm nghỉ hưu (nam) | Tuổi nghỉ hưu thấp nhất (nam) | Năm nghỉ hưu (nữ) | Tuổi nghỉ hưu thấp nhất (nữ) |\n"
        "| --- | --- | --- | --- |\n"
        "| 2021 | 55 tuổi 3 tháng | 2021 | 50 tuổi 4 tháng |\n"
        "| 2022 | 55 tuổi 6 tháng | 2022 | 50 tuổi 8 tháng |\n"
        "| 2023 | 55 tuổi 9 tháng | 2023 | 51 tuổi |\n"
        "| 2024 | 56 tuổi | 2024 | 51 tuổi 4 tháng |\n"
        "| 2025 | 56 tuổi 3 tháng | 2025 | 51 tuổi 8 tháng |\n"
        "| 2026 | 56 tuổi 6 tháng | 2026 | 52 tuổi |\n"
        "| 2027 | 56 tuổi 9 tháng | 2027 | 52 tuổi 4 tháng |\n"
        "| Từ năm 2028 trở đi | 57 tuổi | 2028 | 52 tuổi 8 tháng |\n"
        "| | | 2029 | 53 tuổi |\n"
        "| | | 2030 | 53 tuổi 4 tháng |\n"
        "| | | 2031 | 53 tuổi 8 tháng |\n"
        "| | | 2032 | 54 tuổi |\n"
        "| | | 2033 | 54 tuổi 4 tháng |\n"
        "| | | 2034 | 54 tuổi 8 tháng |\n"
        "| | | Từ năm 2035 trở đi | 55 tuổi |\n\n"
        "Việc đối chiếu tháng, năm sinh của người lao động tương ứng với tuổi nghỉ hưu quy định tại khoản này theo Phụ lục II ban hành kèm theo Nghị định này.",
    ),
    ("6", "", "", 4, 4, "Nghỉ hưu ở tuổi cao hơn tuổi nghỉ hưu trong điều kiện lao động bình thường của người lao động theo khoản 4 Điều 169 của Bộ luật Lao động được quy định cụ thể như sau:"),
    ("6", "1", "", 4, 4, "1. Người lao động có thể nghỉ hưu ở tuổi cao hơn khi thỏa thuận với người sử dụng lao động tiếp tục làm việc sau tuổi nghỉ hưu quy định tại Điều 4 của Nghị định này."),
    ("6", "2", "", 4, 4, "2. Việc chấm dứt hợp đồng lao động và giải quyết chế độ bảo hiểm xã hội đối với người lao động quy định tại khoản 1 Điều này thực hiện theo quy định tại Mục 3 Chương III của Bộ luật Lao động và quy định của pháp luật về bảo hiểm xã hội."),
    (
        "7",
        "1",
        "",
        4,
        4,
        "1. Từ ngày 01 tháng 01 năm 2021, các quy định của chế độ hưu trí gắn với điều kiện về tuổi hưởng lương hưu theo Điều 54, Điều 55, khoản 1 Điều 73 của Luật Bảo hiểm xã hội được thực hiện theo tuổi nghỉ hưu và điều kiện về tuổi hưởng lương hưu tại Điều 169, khoản 1 Điều 219 của Bộ luật Lao động và quy định tại Nghị định này.",
    ),
    (
        "7",
        "2",
        "",
        4,
        4,
        "2. Đối với lao động nam sinh tháng 12 năm 1960 và lao động nữ sinh tháng 12 năm 1965 làm việc trong điều kiện lao động bình thường thì thời điểm nghỉ hưu là kết thúc ngày 31 tháng 12 năm 2020, thời điểm hưởng lương hưu là bắt đầu ngày 01 tháng 01 năm 2021.",
    ),
    (
        "7",
        "3",
        "",
        4,
        4,
        "3. Mốc tuổi để tính số năm nghỉ hưu trước tuổi làm cơ sở tính giảm tỷ lệ hưởng lương hưu quy định tại khoản 3 Điều 56 của Luật Bảo hiểm xã hội được xác định như sau:",
    ),
    (
        "7",
        "3",
        "a",
        4,
        5,
        "a) Đối với người lao động quy định tại các điểm a, b, c, d, g, h và i khoản 1 Điều 2 của Luật Bảo hiểm xã hội\n"
        "Người lao động trong điều kiện lao động bình thường thì lấy mốc tuổi theo điểm a khoản 1 Điều 54 của Luật Bảo hiểm xã hội được sửa đổi, bổ sung tại điểm a khoản 1 Điều 219 của Bộ luật Lao động và Điều 4 của Nghị định này.\n"
        "Người lao động làm nghề, công việc nặng nhọc, độc hại, nguy hiểm hoặc đặc biệt nặng nhọc, độc hại, nguy hiểm hoặc làm việc ở vùng có điều kiện kinh tế - xã hội đặc biệt khó khăn bao gồm cả thời gian làm việc ở nơi có phụ cấp khu vực hệ số 0,7 trở lên trước ngày 01 tháng 01 năm 2021 thì lấy mốc tuổi theo điểm b khoản 1 Điều 54 của Luật Bảo hiểm xã hội được sửa đổi, bổ sung tại điểm a khoản 1 Điều 219 của Bộ luật Lao động và Điều 5 của Nghị định này.\n"
        "Người lao động làm công việc khai thác than trong hầm lò theo quy định tại Phụ lục III ban hành kèm theo Nghị định này thì lấy mốc tuổi giảm 10 tuổi so với tuổi quy định tại điểm a khoản 1 Điều 54 của Luật Bảo hiểm xã hội được sửa đổi, bổ sung tại điểm a khoản 1 Điều 219 của Bộ luật Lao động và Điều 4 của Nghị định này.",
    ),
    (
        "7",
        "3",
        "b",
        5,
        5,
        "b) Đối với người lao động quy định tại điểm đ và điểm e khoản 1 Điều 2 của Luật Bảo hiểm xã hội\n"
        "Người lao động trong điều kiện lao động bình thường thì lấy mốc tuổi theo điểm a khoản 2 Điều 54 của Luật Bảo hiểm xã hội được sửa đổi, bổ sung tại điểm a khoản 1 Điều 219 của Bộ luật Lao động và Điều 4 của Nghị định này.\n"
        "Người lao động làm nghề, công việc nặng nhọc, độc hại, nguy hiểm hoặc đặc biệt nặng nhọc, độc hại, nguy hiểm hoặc làm việc ở vùng có điều kiện kinh tế - xã hội đặc biệt khó khăn bao gồm cả thời gian làm việc ở nơi có phụ cấp khu vực hệ số 0,7 trở lên trước ngày 01 tháng 01 năm 2021 thì lấy mốc tuổi theo điểm b khoản 2 Điều 54 của Luật Bảo hiểm xã hội được sửa đổi, bổ sung tại điểm a khoản 1 Điều 219 của Bộ luật Lao động và Điều 5 của Nghị định này.",
    ),
    ("8", "1", "", 5, 5, "1. Nghị định này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2021."),
    ("8", "2", "", 5, 5, "2. Kể từ ngày Nghị định này có hiệu lực thi hành, các quy định trước đây trái với Nghị định này và các quy định sau đây hết hiệu lực:"),
    ("8", "2", "a", 5, 5, "a) Điều 6; khoản 3 Điều 7 và khoản 2 Điều 11 của Nghị định số 115/2015/NĐ-CP ngày 11 tháng 11 năm 2015 của Chính phủ quy định chi tiết một số điều của Luật Bảo hiểm xã hội về bảo hiểm xã hội bắt buộc."),
    ("8", "2", "b", 5, 5, "b) Điểm a khoản 2 Điều 5 của Nghị định số 134/2015/NĐ-CP ngày 29 tháng 12 năm 2015 của Chính phủ quy định chi tiết một số điều của Luật Bảo hiểm xã hội về bảo hiểm xã hội tự nguyện."),
    (
        "8",
        "2",
        "c",
        5,
        5,
        "c) Các điểm a, b khoản 1 Điều 8; khoản 3 Điều 9 và khoản 2 Điều 12 của Nghị định số 33/2016/NĐ-CP ngày 10 tháng 5 năm 2016 của Chính phủ quy định chi tiết và hướng dẫn thi hành một số điều của Luật Bảo hiểm xã hội về bảo hiểm xã hội bắt buộc đối với quân nhân, công an nhân dân và người làm công tác cơ yếu hưởng lương như đối với quân nhân.",
    ),
    ("9", "", "", 6, 6, "Các Bộ trưởng, Thủ trưởng cơ quan ngang bộ, Thủ trưởng cơ quan thuộc Chính phủ, Chủ tịch Ủy ban nhân dân tỉnh, thành phố trực thuộc trung ương chịu trách nhiệm thi hành Nghị định này."),
]


def _appendix_specs() -> list[tuple[str, str, str, int, int, str, Any]]:
    pl1_male_md, pl1_male_rows = _build_birth_schedule(
        appendix_label="Phụ lục I",
        appendix_title=TITLES["Phụ lục I"],
        subject_label="Lao động nam",
        start_year=1961,
        base_age_months=60 * 12 + 3,
        step_months=3,
        group_size=9,
        num_groups=7,
        final_birth_from="4/1966",
        final_age_years=62,
    )
    pl1_female_md, pl1_female_rows = _build_birth_schedule(
        appendix_label="Phụ lục I",
        appendix_title=TITLES["Phụ lục I"],
        subject_label="Lao động nữ",
        start_year=1966,
        base_age_months=55 * 12 + 4,
        step_months=4,
        group_size=8,
        num_groups=14,
        final_birth_from="5/1975",
        final_age_years=60,
    )
    pl2_male_md, pl2_male_rows = _build_birth_schedule(
        appendix_label="Phụ lục II",
        appendix_title=TITLES["Phụ lục II"],
        subject_label="Lao động nam",
        start_year=1966,
        base_age_months=55 * 12 + 3,
        step_months=3,
        group_size=9,
        num_groups=7,
        final_birth_from="4/1971",
        final_age_years=57,
    )
    pl2_female_md, pl2_female_rows = _build_birth_schedule(
        appendix_label="Phụ lục II",
        appendix_title=TITLES["Phụ lục II"],
        subject_label="Lao động nữ",
        start_year=1971,
        base_age_months=50 * 12 + 4,
        step_months=4,
        group_size=8,
        num_groups=14,
        final_birth_from="5/1980",
        final_age_years=55,
    )
    pl3_text = (
        "Phụ lục III - Công việc khai thác than trong hầm lò "
        "(Ban hành kèm theo Nghị định số 135/2020/NĐ-CP ngày 18 tháng 11 năm 2020 của Chính phủ)\n"
        + "\n".join(UNDERGROUND_COAL_JOBS)
    )
    return [
        ("ND_135_2020#pl-i-1", "Phụ lục I", "1", 7, 9, pl1_male_md, pl1_male_rows),
        ("ND_135_2020#pl-i-2", "Phụ lục I", "2", 7, 10, pl1_female_md, pl1_female_rows),
        ("ND_135_2020#pl-ii-1", "Phụ lục II", "1", 11, 13, pl2_male_md, pl2_male_rows),
        ("ND_135_2020#pl-ii-2", "Phụ lục II", "2", 11, 14, pl2_female_md, pl2_female_rows),
        ("ND_135_2020#pl-iii", "Phụ lục III", "", 15, 15, pl3_text, list(UNDERGROUND_COAL_JOBS)),
    ]


def reviewed_retirement_records() -> list[dict]:
    rows: list[dict] = []
    for article, clause, point, first, last, text in EXCERPTS:
        cid = f"{DOC}#d{article}" + (f"-k{clause}" if clause else "") + (f"-{point}" if point else "")
        row = {
            **VERIFIED_METADATA[DOC],
            "chunk_id": cid,
            "article_number": article,
            "article_title": TITLES[article],
            "clause_number": clause,
            "point": point,
            "content": text if clause else f"Điều {article}. {TITLES[article]}\n{text}",
            "source_file": "135_2020_ND_CP_signed.pdf",
            "source_page_start": first,
            "source_page_end": last,
            "text_source_url": SOURCE_URL,
            "extraction_method": "manual_pdf_verified",
            "needs_review": False,
            "corpus_scope": "FULL_TEXT",
            "covered_domain": "RETIREMENT",
        }
        row.update(provision_metadata(row))
        row["retrieval_text"] = format_retrieval_text(row, enrich_parent=False)
        LegalChunk.model_validate(row)
        rows.append(row)

    for cid, appendix_art, clause, first, last, text, table_data in _appendix_specs():
        row = {
            **VERIFIED_METADATA[DOC],
            "chunk_id": cid,
            "chapter": appendix_art,
            "article_number": appendix_art,
            "article_title": TITLES[appendix_art],
            "clause_number": clause,
            "point": "",
            "content": text,
            "table_data": table_data,
            "source_file": "135_2020_ND_CP_signed.pdf",
            "source_page_start": first,
            "source_page_end": last,
            "text_source_url": SOURCE_URL,
            "extraction_method": "manual_pdf_verified",
            "needs_review": False,
            "corpus_scope": "FULL_TEXT",
            "covered_domain": "RETIREMENT",
        }
        row.update(provision_metadata(row))
        row["retrieval_text"] = format_retrieval_text(row, enrich_parent=False)
        LegalChunk.model_validate(row)
        rows.append(row)
    return rows


def repair_retirement_records(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    replacement = reviewed_retirement_records()
    old = {r["chunk_id"]: r for r in rows if r["doc_id"] == DOC}
    new = {r["chunk_id"]: r for r in replacement}
    changes = [
        {"chunk_id": cid, "before": old.get(cid), "after": new.get(cid)}
        for cid in sorted(old.keys() | new.keys())
        if old.get(cid) != new.get(cid)
    ]
    return [r for r in rows if r["doc_id"] != DOC] + replacement, changes


def repair_nd158_and_partial_validity_records(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Fix ND158 pages 54–56 split/appendix IDs and sync repealed/partial-validity metadata."""
    bogus_nd158_cid = (
        "ND_158_2025#ph-l-c-iii-ban-h-nh-k-m-theo-ngh-nh-s-135-2020-"
        "n-cp-ng-y-18-th-ng-11-n-m-2020-c-a-ch-nh-ph-quy-nh-v-tu-i-ngh-h-u"
    )
    old_nd158_pl1_cid = (
        "ND_158_2025#ph-l-c-i-c-ng-vi-c-khai-th-c-than-trong-h-m-l-"
        "k-m-theo-ngh-nh-s-158-2025-n-cp-ng-y-25-th-ng-6-n-m-2025-c-a-ch-nh-ph"
    )
    nd158_base = {
        **VERIFIED_METADATA["ND_158_2025"],
        "part": None,
        "section": None,
        "table_data": None,
        "source_file": "158_2025_ND_CP_congbao.pdf",
        "extraction_method": "manual_pdf_verified",
        "ocr_engine": None,
        "ocr_model": None,
        "text_source_url": "https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-158-2025-nd-cp-45240.htm",
        "extraction_timestamp": None,
        "amends": None,
        "amended_by": None,
        "replaced_by": None,
        "metadata_backfill_at": "2026-11-15T00:00:00+00:00",
    }

    def _make_nd158(
        cid: str,
        *,
        chapter: str,
        article: str,
        title: str,
        clause: str | None,
        point: str | None,
        p_start: int,
        p_end: int,
        content: str,
        table_data: Any = None,
    ) -> dict:
        rec = {
            **nd158_base,
            "chunk_id": cid,
            "chapter": chapter,
            "article_number": article,
            "article_title": title,
            "clause_number": clause,
            "point": point,
            "content": content,
            "table_data": table_data,
            "source_page_start": p_start,
            "source_page_end": p_end,
        }
        rec.update(provision_metadata(rec))
        rec["retrieval_text"] = format_retrieval_text(rec, enrich_parent=False)
        LegalChunk.model_validate(rec)
        return rec

    nd158_replacements = [
        _make_nd158(
            "ND_158_2025#d44-k2-c",
            chapter="Chương VII: ĐIỀU KHOẢN THI HÀNH",
            article="44",
            title="Hiệu lực thi hành",
            clause="2",
            point="c",
            p_start=54,
            p_end=55,
            content=(
                "c) Khoản 2 Điều 3; các khoản 1, 3 Điều 7 và khoản 2 Điều 8 của Nghị định số 135/2020/NĐ-CP "
                "ngày 18 tháng 11 năm 2020 của Chính phủ quy định về tuổi nghỉ hưu.\n"
                "Phụ lục III ban hành kèm theo Nghị định số 135/2020/NĐ-CP ngày 18 tháng 11 năm 2020 "
                "của Chính phủ quy định về tuổi nghỉ hưu;"
            ),
        ),
        _make_nd158(
            "ND_158_2025#d44-k2-d",
            chapter="Chương VII: ĐIỀU KHOẢN THI HÀNH",
            article="44",
            title="Hiệu lực thi hành",
            clause="2",
            point="d",
            p_start=55,
            p_end=55,
            content=(
                "d) Các khoản 7, 8 và 9 Điều 38 của Nghị định số 33/2023/NĐ-CP ngày 10 tháng 6 năm 2023 "
                "của Chính phủ quy định về cán bộ, công chức cấp xã và người hoạt động không chuyên trách "
                "ở cấp xã, ở thôn, tổ dân phố."
            ),
        ),
        _make_nd158(
            "ND_158_2025#d45-k1",
            chapter="Chương VII: ĐIỀU KHOẢN THI HÀNH",
            article="45",
            title="Trách nhiệm tổ chức thi hành",
            clause="1",
            point=None,
            p_start=55,
            p_end=55,
            content="1. Bộ trưởng Bộ Nội vụ có trách nhiệm hướng dẫn thi hành Nghị định này.",
        ),
        _make_nd158(
            "ND_158_2025#d45-k2",
            chapter="Chương VII: ĐIỀU KHOẢN THI HÀNH",
            article="45",
            title="Trách nhiệm tổ chức thi hành",
            clause="2",
            point=None,
            p_start=55,
            p_end=55,
            content="2. Bộ trưởng Bộ Tài chính có trách nhiệm chỉ đạo:",
        ),
        _make_nd158(
            "ND_158_2025#d45-k2-a",
            chapter="Chương VII: ĐIỀU KHOẢN THI HÀNH",
            article="45",
            title="Trách nhiệm tổ chức thi hành",
            clause="2",
            point="a",
            p_start=55,
            p_end=55,
            content=(
                "a) Hằng năm, Cục Thống kê có trách nhiệm cung cấp kịp thời cho Bảo hiểm xã hội Việt Nam "
                "chỉ số giá tiêu dùng bình quân năm tính theo gốc so sánh bình quân năm 1994 để xác định "
                "hệ số điều chỉnh tiền lương làm căn cứ đóng bảo hiểm xã hội theo quy định tại khoản 2 "
                "Điều 16 của Nghị định này;"
            ),
        ),
        _make_nd158(
            "ND_158_2025#d45-k2-b",
            chapter="Chương VII: ĐIỀU KHOẢN THI HÀNH",
            article="45",
            title="Trách nhiệm tổ chức thi hành",
            clause="2",
            point="b",
            p_start=55,
            p_end=55,
            content=(
                "b) Hằng năm, Bảo hiểm xã hội Việt Nam có trách nhiệm công khai hệ số điều chỉnh tiền lương "
                "làm căn cứ đóng bảo hiểm xã hội quy định tại khoản 2 Điều 16 của Nghị định này."
            ),
        ),
        _make_nd158(
            "ND_158_2025#d45-k3",
            chapter="Chương VII: ĐIỀU KHOẢN THI HÀNH",
            article="45",
            title="Trách nhiệm tổ chức thi hành",
            clause="3",
            point=None,
            p_start=55,
            p_end=55,
            content=(
                "3. Các Bộ trưởng, Thủ trưởng cơ quan ngang bộ, Thủ trưởng cơ quan thuộc Chính phủ, "
                "Chủ tịch Ủy ban nhân dân các cấp và tổ chức, cá nhân khác có liên quan chịu trách nhiệm "
                "thi hành Nghị định này."
            ),
        ),
        _make_nd158(
            "ND_158_2025#pl-i",
            chapter="Phụ lục I",
            article="Phụ lục I",
            title="Công việc khai thác than trong hầm lò",
            clause="",
            point="",
            p_start=56,
            p_end=56,
            content=(
                "Phụ lục I - Công việc khai thác than trong hầm lò "
                "(Kèm theo Nghị định số 158/2025/NĐ-CP ngày 25 tháng 6 năm 2025 của Chính phủ)\n"
                + "\n".join(UNDERGROUND_COAL_JOBS)
            ),
            table_data=list(UNDERGROUND_COAL_JOBS),
        ),
    ]

    drop_ids = {"ND_158_2025#d44-k2-c", bogus_nd158_cid, old_nd158_pl1_cid} | {
        r["chunk_id"] for r in nd158_replacements
    }
    sync_docs = {"TT_06_2021", "ND_35_2022", "TT_12_2025", "L_84_2015"}

    old_by_id = {r["chunk_id"]: r for r in rows}
    updated_rows: list[dict] = []
    inserted_nd158 = False

    for raw in rows:
        cid = raw["chunk_id"]
        if cid in drop_ids:
            if not inserted_nd158 and cid == "ND_158_2025#d44-k2-c":
                updated_rows.extend(nd158_replacements)
                inserted_nd158 = True
            continue
        doc_id = raw["doc_id"]
        if doc_id in sync_docs:
            merged = {**raw, **VERIFIED_METADATA[doc_id]}
            merged.update(provision_metadata(merged))
            LegalChunk.model_validate(merged)
            updated_rows.append(merged)
        else:
            updated_rows.append(raw)

    if not inserted_nd158:
        updated_rows.extend(nd158_replacements)

    new_by_id = {r["chunk_id"]: r for r in updated_rows}
    changes = [
        {"chunk_id": cid, "before": old_by_id.get(cid), "after": new_by_id.get(cid)}
        for cid in sorted(old_by_id.keys() | new_by_id.keys())
        if old_by_id.get(cid) != new_by_id.get(cid)
    ]
    return updated_rows, changes
