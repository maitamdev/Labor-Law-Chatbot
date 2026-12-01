"""Deterministic wage/severance arithmetic for explicit, verified inputs."""
from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from rag.legal_calculator import BenefitCalculator, CalculationResult

# Statutory regional minimum wages effective 01/01/2026 under Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP
REGIONAL_MINIMUM_WAGE_2026: dict[str, dict[str, int]] = {
    "I": {"month": 5_310_000, "hour": 25_500},
    "II": {"month": 4_730_000, "hour": 22_700},
    "III": {"month": 4_140_000, "hour": 20_000},
    "IV": {"month": 3_700_000, "hour": 17_800},
}


def _vnd_dot(amount: float | int) -> str:
    return f"{amount:,.0f}".replace(",", ".")


def _resolve_hourly_rate(
    benefit_type: str,
    hourly_salary: float | None,
    monthly_salary: float | None,
    standard_monthly_hours: float | None,
) -> tuple[Decimal | None, float | None, list[str], list[str], CalculationResult | None]:
    """Resolve exact Decimal hourly rate from explicit hourly_salary or (monthly_salary / standard_monthly_hours)."""
    if hourly_salary is not None:
        inv = BenefitCalculator._invalid_inputs(benefit_type, hourly_salary=(hourly_salary, 1, 1e15, False))
        if inv:
            return None, None, [], [], inv
    if monthly_salary is not None:
        inv_m = BenefitCalculator._invalid_inputs(benefit_type, monthly_salary=(monthly_salary, 1, 1e15, False))
        if inv_m:
            return None, None, [], [], inv_m
    if standard_monthly_hours is not None:
        inv_h = BenefitCalculator._invalid_inputs(
            benefit_type, standard_monthly_hours=(standard_monthly_hours, 1, 744, False)
        )
        if inv_h:
            return None, None, [], [], inv_h

    if hourly_salary is not None and monthly_salary is not None and standard_monthly_hours is not None:
        derived = Decimal(str(monthly_salary)) / Decimal(str(standard_monthly_hours))
        if abs(derived - Decimal(str(hourly_salary))) > Decimal("1"):
            return None, None, ["hourly_salary"], [], None

    if hourly_salary is not None:
        return Decimal(str(hourly_salary)), float(hourly_salary), [], [], None

    if monthly_salary is not None and standard_monthly_hours is not None:
        h_dec = Decimal(str(monthly_salary)) / Decimal(str(standard_monthly_hours))
        h_rounded = float(h_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        conv_note = [
            f"Quy đổi tiền lương giờ thực trả (điểm c khoản 1 Điều 54 Nghị định 145/2020/NĐ-CP): "
            f"{_vnd_dot(monthly_salary)} đồng/tháng ÷ {standard_monthly_hours:g} giờ chuẩn = {_vnd_dot(h_rounded)} đồng/giờ."
        ]
        return h_dec, h_rounded, [], conv_note, None

    if monthly_salary is not None and standard_monthly_hours is None:
        return None, None, ["hourly_salary"], [], None

    return None, None, ["hourly_salary"], [], None


def _append_payment_reconciliation(
    total: float,
    already_paid: float | None,
    breakdown: list[str],
    explanation: str,
    variables: dict,
) -> tuple[list[str], str, dict]:
    variables["unit"] = "đồng"
    variables["minimum_statutory_amount"] = total
    if already_paid is None:
        return breakdown, explanation, variables
    paid_dec = Decimal(str(already_paid)).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    tot_dec = Decimal(str(total)).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    rem_dec = max(Decimal(0), tot_dec - paid_dec)
    exc_dec = max(Decimal(0), paid_dec - tot_dec)
    rem = float(rem_dec)
    exc = float(exc_dec)
    paid_f = float(paid_dec)
    variables["already_paid"] = paid_f
    variables["remaining_due"] = rem
    variables["excess_paid"] = exc
    new_bd = list(breakdown)
    new_bd.append(f"Số tiền đã thanh toán: {_vnd_dot(paid_f)} đồng ({paid_f:,.0f} VNĐ).")
    if rem > 0:
        new_bd.append(
            f"Số tiền tối thiểu còn phải thanh toán bổ sung: {_vnd_dot(total)} − {_vnd_dot(paid_f)} = {_vnd_dot(rem)} đồng ({rem:,.0f} VNĐ)."
        )
        new_exp = (
            f"{explanation} Đã thanh toán {_vnd_dot(paid_f)} đồng; số tiền tối thiểu còn phải trả thêm là {_vnd_dot(rem)} đồng ({rem:,.0f} VNĐ)."
        )
    else:
        new_bd.append(
            f"Đối chiếu thanh toán: Đã trả {_vnd_dot(paid_f)} đồng ≥ mức tối thiểu {_vnd_dot(total)} đồng "
            f"(vượt +{_vnd_dot(exc)} đồng); số tiền còn thiếu theo mức sàn luật định là 0 đồng."
        )
        new_exp = (
            f"{explanation} Khoản đã thanh toán ({_vnd_dot(paid_f)} đồng) đã đáp ứng/vượt mức tối thiểu luật định; còn thiếu 0 đồng."
        )
    return new_bd, new_exp, variables


def calculate_night_wage(
    hourly_salary: float | None,
    hours: float | None,
    *,
    monthly_salary: float | None = None,
    standard_monthly_hours: float | None = None,
    already_paid: float | None = None,
) -> CalculationResult:
    """Regular night work: 100% base + at least 30%, never an overtime rate."""
    derived_monthly = hourly_salary is None and monthly_salary is not None and standard_monthly_hours is not None
    basis = (
        "Khoản 2 Điều 98 Bộ luật Lao động; điểm c khoản 1 Điều 54, khoản 1 Điều 56 Nghị định 145/2020/NĐ-CP"
        if derived_monthly
        else "Khoản 2 Điều 98 Bộ luật Lao động; khoản 1 Điều 56 Nghị định 145/2020/NĐ-CP"
    )
    if hours is not None:
        invalid_h = BenefitCalculator._invalid_inputs("NIGHT_WAGE", hours=(hours, 0.01, 744, False))
        if invalid_h:
            return invalid_h
    if already_paid is not None:
        invalid_p = BenefitCalculator._invalid_inputs("NIGHT_WAGE", already_paid=(already_paid, 0, 1e15, True))
        if invalid_p:
            return invalid_p

    h_dec, eff_hourly, rate_missing, conv_lines, inv_rate = _resolve_hourly_rate(
        "NIGHT_WAGE", hourly_salary, monthly_salary, standard_monthly_hours
    )
    if inv_rate:
        return inv_rate

    missing = list(rate_missing)
    if hours is None:
        missing.append("hours")
    if missing:
        needs_std_hours = monthly_salary is not None and standard_monthly_hours is None and hourly_salary is None
        msg = (
            "Chưa đủ dữ kiện để quy đổi tiền lương giờ thực trả từ lương tháng vì thiếu tổng số giờ làm việc bình thường trong tháng "
            "(điểm c khoản 1 Điều 54 và khoản 1 Điều 56 Nghị định 145/2020/NĐ-CP; không tự giả định 26 ngày hay 208 giờ chuẩn). "
            "Vui lòng cung cấp đơn giá lương giờ hoặc số ngày/giờ làm việc bình thường trong tháng."
            if needs_std_hours
            else "Cần lương giờ thực trả và số giờ làm việc ban đêm trong giờ làm việc bình thường."
        )
        vars_missing: dict = {"unit": "đồng"}
        if monthly_salary is not None:
            vars_missing["monthly_salary"] = monthly_salary
        if needs_std_hours:
            vars_missing["missing_standard_monthly_hours"] = True
        return CalculationResult(
            "NIGHT_WAGE",
            0,
            "Lương giờ × 130% × số giờ ban đêm (Đơn vị: đồng)",
            basis,
            vars_missing,
            needs_clarification=True,
            missing_fields=missing,
            explanation=msg,
        )
    assert h_dec is not None and eff_hourly is not None and hours is not None
    total = float((h_dec * Decimal(str(hours)) * Decimal("1.3")).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    premium = float((h_dec * Decimal(str(hours)) * Decimal("0.3")).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    vars_dict: dict = {
        "hourly_salary": eff_hourly,
        "hours": hours,
        "multiplier": 1.3,
        "night_premium": premium,
        "derived_from_monthly_salary": derived_monthly,
        "inputs": {
            "hourly_salary": hourly_salary,
            "monthly_salary": monthly_salary,
            "standard_monthly_hours": standard_monthly_hours,
            "hours": hours,
            "already_paid": already_paid,
        },
    }
    if monthly_salary is not None:
        vars_dict["monthly_salary"] = monthly_salary
    if standard_monthly_hours is not None:
        vars_dict["standard_monthly_hours"] = standard_monthly_hours
    bd = [
        *conv_lines,
        f"{eff_hourly:,.0f} × (100% + 30%) × {hours:g} = {total:,.0f} VNĐ ({_vnd_dot(total)} đồng).",
        f"Trong tổng số tiền trên, phần trả thêm ban đêm ít nhất 30% là {premium:,.0f} VNĐ ({_vnd_dot(premium)} đồng).",
    ]
    exp = "Tiền lương tối thiểu cho giờ làm việc bình thường vào ban đêm (22 giờ đến 06 giờ)."
    bd, exp, vars_dict = _append_payment_reconciliation(total, already_paid, bd, exp, vars_dict)
    return CalculationResult(
        "NIGHT_WAGE",
        total,
        "Lương giờ × (100% + 30%) × số giờ ban đêm (Đơn vị: đồng)",
        basis,
        vars_dict,
        formula_id="NIGHT_WAGE",
        breakdown=bd,
        explanation=exp,
    )


def overtime_rate_percent(day: str, night: bool, daytime_overtime: bool | None) -> tuple[int, int, int]:
    """Return the day floor, base for the extra 20%, and total as percentages of ordinary pay."""
    floor = {"normal": 150, "weekly_off": 200, "holiday": 300}[day]
    if night and day == "normal" and daytime_overtime is None:
        raise ValueError("Normal-night overtime needs the preceding daytime overtime status.")
    base = 100 if day == "normal" and not daytime_overtime else floor
    return floor, base, floor + 30 + base // 5 if night else floor


def calculate_overtime_wage(
    hourly_salary: float | None,
    hours: float | None,
    day_type: str | None,
    *,
    is_night: bool = False,
    daytime_overtime: bool | None = None,
    monthly_salary: float | None = None,
    standard_monthly_hours: float | None = None,
    already_paid: float | None = None,
) -> CalculationResult:
    """Article 98 Labor Code; Articles 54/55/57 Decree 145/2020.

    Holiday regular pay is separate. A Sunday is not automatically the
    employee's weekly rest day. Night work is not automatically overtime.
    """
    derived_monthly = hourly_salary is None and monthly_salary is not None and standard_monthly_hours is not None
    basis = (
        "Điều 98 Bộ luật Lao động; điểm c khoản 1 Điều 54, Điều 55, Điều 57 Nghị định 145/2020/NĐ-CP"
        if derived_monthly
        else "Điều 98 Bộ luật Lao động; Điều 55, Điều 57 Nghị định 145/2020/NĐ-CP"
    )
    if hours is not None:
        invalid_h = BenefitCalculator._invalid_inputs("OVERTIME_WAGE", hours=(hours, 0.01, 744, False))
        if invalid_h:
            return invalid_h
    if already_paid is not None:
        invalid_p = BenefitCalculator._invalid_inputs("OVERTIME_WAGE", already_paid=(already_paid, 0, 1e15, True))
        if invalid_p:
            return invalid_p

    h_dec, eff_hourly, rate_missing, conv_lines, inv_rate = _resolve_hourly_rate(
        "OVERTIME_WAGE", hourly_salary, monthly_salary, standard_monthly_hours
    )
    if inv_rate:
        return inv_rate

    missing = list(rate_missing)
    if hours is None:
        missing.append("hours")
    if day_type not in {"normal", "weekly_off", "holiday"}:
        missing.append("day_type")
    if is_night and day_type == "normal" and daytime_overtime is None:
        missing.append("daytime_overtime")
    if missing:
        # Case A (S082): Hourly salary (or converted monthly rate), hours, and normal-night context are all known; only prior daytime OT is unknown.
        if (
            missing == ["daytime_overtime"]
            and h_dec is not None
            and eff_hourly is not None
            and hours is not None
            and day_type == "normal"
        ):
            amt_200 = float((h_dec * Decimal(str(hours)) * Decimal("2.0")).quantize(Decimal(1), rounding=ROUND_HALF_UP))
            amt_210 = float((h_dec * Decimal(str(hours)) * Decimal("2.1")).quantize(Decimal(1), rounding=ROUND_HALF_UP))
            breakdown = [
                *conv_lines,
                f"Trường hợp 1 — Trước đó KHÔNG làm thêm giờ vào ban ngày (điểm b1 khoản 1 Điều 57 Nghị định 145/2020/NĐ-CP): Hệ số = 150% + 30% + 20% × 100% = 200% → {eff_hourly:,.0f} × 200% × {hours:g} = {amt_200:,.0f} VNĐ ({_vnd_dot(amt_200)} đồng).",
                f"Trường hợp 2 — Trước đó CÓ làm thêm giờ vào ban ngày (điểm b1 khoản 1 Điều 57 Nghị định 145/2020/NĐ-CP): Hệ số = 150% + 30% + 20% × 150% = 210% → {eff_hourly:,.0f} × 210% × {hours:g} = {amt_210:,.0f} VNĐ ({_vnd_dot(amt_210)} đồng).",
            ]
            explanation = (
                "Chưa thể chốt một mức duy nhất vì chưa biết trước đó trong ngày làm việc bình thường bạn có làm thêm giờ vào ban ngày hay không "
                "(điểm b1 khoản 1 Điều 57 Nghị định 145/2020/NĐ-CP). Cụ thể:\n"
                f"- Nếu trước đó KHÔNG làm thêm ban ngày (hệ số 200%): {amt_200:,.0f} VNĐ ({_vnd_dot(amt_200)} đồng).\n"
                f"- Nếu trước đó CÓ làm thêm ban ngày (hệ số 210%): {amt_210:,.0f} VNĐ ({_vnd_dot(amt_210)} đồng).\n"
                "Vui lòng xác nhận trong ban ngày hôm đó bạn có làm thêm giờ hay không."
            )
            return CalculationResult(
                "OVERTIME_WAGE",
                0,
                "Tiền lương giờ thực trả × (200% hoặc 210%) × số giờ làm thêm ban đêm (Đơn vị: đồng)",
                basis,
                {
                    "unit": "đồng",
                    "hourly_salary": eff_hourly,
                    "hours": hours,
                    "day_type": day_type,
                    "is_night": True,
                    "derived_from_monthly_salary": derived_monthly,
                    "rate_no_day_ot": 2.0,
                    "rate_with_day_ot": 2.1,
                    "amount_no_day_ot": amt_200,
                    "amount_with_day_ot": amt_210,
                },
                formula_id="OVERTIME_WAGE",
                breakdown=breakdown,
                needs_clarification=True,
                missing_fields=missing,
                explanation=explanation,
            )

        # Case B (S083): Monthly salary without standard working hours, or missing hourly rate when hours and day_type are known.
        if (
            "hourly_salary" in missing
            and hours is not None
            and day_type in {"normal", "weekly_off", "holiday"}
            and "daytime_overtime" not in missing
        ):
            _, _, percent = overtime_rate_percent(day_type, is_night, daytime_overtime)
            mult = Decimal(percent) / 100
            pct_str = f"{float(mult * 100):g}%"
            formula_str = f"Tiền lương giờ thực trả × {pct_str} × {hours:g} giờ"
            return CalculationResult(
                "OVERTIME_WAGE",
                0,
                formula_str,
                f"{basis}; Điều 54 Nghị định 145/2020/NĐ-CP",
                {
                    "unit": "đồng",
                    "hours": hours,
                    "multiplier": float(mult),
                    "day_type": day_type,
                    "monthly_salary": monthly_salary,
                    "missing_standard_monthly_hours": bool(
                        monthly_salary is not None and standard_monthly_hours is None and hourly_salary is None
                    ),
                },
                needs_clarification=True,
                missing_fields=missing,
                explanation=(
                    "Chưa đủ dữ kiện để tính ra số tiền cụ thể vì chưa có tiền lương giờ thực trả "
                    "(không được lấy tiền lương tháng nhân trực tiếp với hệ số làm thêm và không tự giả định 26 ngày hay 208 giờ chuẩn). "
                    "Theo Điều 54, Điều 55 Nghị định 145/2020/NĐ-CP: "
                    "Tiền lương giờ thực trả = Tiền lương thực trả của tháng / Tổng số giờ làm việc bình thường trong tháng; "
                    f"sau đó tính tiền làm thêm tối thiểu theo công thức: {formula_str}. "
                    "Vui lòng cung cấp đơn giá tiền lương giờ thực trả hoặc tổng số ngày và số giờ làm việc bình thường trong tháng của bạn."
                ),
            )

        missing_labels = {
            "hourly_salary": "tiền lương giờ thực trả",
            "standard_monthly_hours": "tổng số giờ làm việc bình thường trong tháng để quy đổi lương tháng ra lương giờ",
            "hours": "số giờ thực tế đã làm thêm", "day_type": "loại ngày làm thêm (ngày thường, nghỉ hằng tuần hay ngày lễ)",
            "daytime_overtime": "bạn có làm thêm ban ngày hôm đó hay không",
        }
        return CalculationResult(
            "OVERTIME_WAGE",
            0,
            "Lương giờ × hệ số × số giờ làm thêm (Đơn vị: đồng)",
            basis,
            {"unit": "đồng"},
            needs_clarification=True,
            missing_fields=missing,
            explanation="Để tính tiền làm thêm, bạn cho biết " + " và ".join(missing_labels[field] for field in missing) + " được không?",
        )
    assert day_type is not None and h_dec is not None and eff_hourly is not None and hours is not None
    floor, base, percent = overtime_rate_percent(day_type, is_night, daytime_overtime)
    multiplier = Decimal(percent) / 100
    rate_explanation = f"Hệ số làm thêm ban ngày: {percent}%."
    if is_night:
        rate_explanation = f"Hệ số ban đêm: {floor}% + 30% + 20% × {base}% = {percent}%."
    total = float((h_dec * Decimal(str(hours)) * multiplier).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    vars_dict: dict = {
        "hourly_salary": eff_hourly,
        "hours": hours,
        "multiplier": float(multiplier),
        "day_type": day_type,
        "is_night": is_night,
        "daytime_overtime": daytime_overtime,
        "derived_from_monthly_salary": derived_monthly,
        "inputs": {
            "hourly_salary": hourly_salary,
            "monthly_salary": monthly_salary,
            "standard_monthly_hours": standard_monthly_hours,
            "hours": hours,
            "day_type": day_type,
            "is_night": is_night,
            "daytime_overtime": daytime_overtime,
            "already_paid": already_paid,
        },
    }
    if monthly_salary is not None:
        vars_dict["monthly_salary"] = monthly_salary
    if standard_monthly_hours is not None:
        vars_dict["standard_monthly_hours"] = standard_monthly_hours
    bd = [
        *conv_lines,
        rate_explanation,
        f"{eff_hourly:,.0f} × {multiplier} × {hours} = {total:,.0f} VNĐ ({_vnd_dot(total)} đồng).",
    ]
    if day_type == "holiday":
        bd.append("Với người hưởng lương ngày, khoản trên chưa gồm tiền lương của ngày lễ, Tết hoặc ngày nghỉ có hưởng lương.")
    exp = f"Tiền làm thêm tối thiểu cho thời gian đã khai báo là {total:,.0f} VNĐ ({_vnd_dot(total)} đồng)."
    bd, exp, vars_dict = _append_payment_reconciliation(total, already_paid, bd, exp, vars_dict)
    return CalculationResult(
        "OVERTIME_WAGE",
        total,
        "Lương giờ × hệ số × số giờ làm thêm (Đơn vị: đồng)",
        basis,
        vars_dict,
        formula_id="OVERTIME_WAGE",
        breakdown=bd,
        explanation=exp,
    )


def calculate_minimum_wage_comparison(
    region: str | None,
    *,
    unit: str = "month",
    paid_wage: float | None = None,
    reference_date: date | None = None,
) -> CalculationResult:
    """Statutory regional minimum wage lookup and comparison under Nghị định 293/2025/NĐ-CP (effective 01/01/2026)."""
    if reference_date is not None and reference_date < date(2026, 1, 1):
        return calculate_historical_minimum_wage(region, unit=unit, paid_wage=paid_wage, reference_date=reference_date)
    basis = "Khoản 1 Điều 90, Khoản 1 Điều 91 Bộ luật Lao động; Khoản 1 Điều 3, Điều 4, Điều 5 Nghị định 293/2025/NĐ-CP"
    if paid_wage is not None:
        invalid = BenefitCalculator._invalid_inputs("MINIMUM_WAGE", paid_wage=(paid_wage, 1, 1e15, False))
        if invalid:
            return invalid
    norm_region = (region or "").strip().upper()
    if norm_region not in REGIONAL_MINIMUM_WAGE_2026:
        return CalculationResult(
            "MINIMUM_WAGE",
            0,
            "Tra cứu / đối chiếu mức lương tối thiểu vùng",
            basis,
            {},
            needs_clarification=True,
            missing_fields=["region"],
            explanation="Cần xác định địa bàn làm việc thuộc Vùng I, Vùng II, Vùng III hay Vùng IV theo Nghị định 293/2025/NĐ-CP.",
        )

    norm_unit = "hour" if unit == "hour" else "month"
    rates = REGIONAL_MINIMUM_WAGE_2026[norm_region]
    min_month = rates["month"]
    min_hour = rates["hour"]
    statutory_min = float(rates[norm_unit])
    unit_label = "tháng" if norm_unit == "month" else "giờ"

    if paid_wage is None:
        return CalculationResult(
            "MINIMUM_WAGE",
            statutory_min,
            f"Mức lương tối thiểu {unit_label} Vùng {norm_region} (Nghị định 293/2025/NĐ-CP)",
            basis,
            {
                "region": norm_region,
                "unit": norm_unit,
                "monthly_minimum": min_month,
                "hourly_minimum": min_hour,
                "effective_from": "2026-01-01",
                "mode": "lookup",
            },
            formula_id="MINIMUM_WAGE_293_2025",
            breakdown=[
                f"Mức lương tối thiểu tháng tại Vùng {norm_region}: {_vnd_dot(min_month)} đồng/tháng (Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP, hiệu lực từ ngày 01/01/2026).",
                f"Mức lương tối thiểu giờ tại Vùng {norm_region}: {_vnd_dot(min_hour)} đồng/giờ (Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP, hiệu lực từ ngày 01/01/2026).",
            ],
            explanation=(
                f"Theo Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP (có hiệu lực thi hành từ ngày 01/01/2026), "
                f"mức lương tối thiểu {unit_label} tại Vùng {norm_region} là {_vnd_dot(statutory_min)} đồng/{unit_label} "
                f"(mức tháng: {_vnd_dot(min_month)} đồng/tháng; mức giờ: {_vnd_dot(min_hour)} đồng/giờ)."
            ),
        )

    diff = float((Decimal(str(paid_wage)) - Decimal(str(statutory_min))).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    is_below = diff < 0
    shortfall = abs(diff) if is_below else 0.0
    if is_below:
        breakdown = [
            f"Mức lương tối thiểu {unit_label} tại Vùng {norm_region} (từ ngày 01/01/2026 theo Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP): {_vnd_dot(statutory_min)} đồng/{unit_label} (mức tháng: {_vnd_dot(min_month)} đồng/tháng; mức giờ: {_vnd_dot(min_hour)} đồng/giờ).",
            f"Mức lương đang thỏa thuận/chi trả: {_vnd_dot(paid_wage)} đồng/{unit_label} < {_vnd_dot(statutory_min)} đồng/{unit_label} (thấp hơn {_vnd_dot(shortfall)} đồng/{unit_label}).",
            "Kết luận: THẤP HƠN mức lương tối thiểu vùng; theo Khoản 1 Điều 90 Bộ luật Lao động và Điều 4 Nghị định 293/2025/NĐ-CP, mức lương theo công việc hoặc chức danh trả cho người lao động làm đủ thời giờ làm việc bình thường trong tháng và hoàn thành định mức lao động/công việc đã thỏa thuận không được thấp hơn mức lương tối thiểu.",
        ]
        explanation = (
            f"Mức lương {_vnd_dot(paid_wage)} đồng/{unit_label} tại Vùng {norm_region} THẤP HƠN mức lương tối thiểu {unit_label} hiện hành "
            f"là {_vnd_dot(statutory_min)} đồng/{unit_label} (thấp hơn {_vnd_dot(shortfall)} đồng/{unit_label}) theo Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP "
            "(hiệu lực từ ngày 01/01/2026) và Khoản 1 Điều 90 Bộ luật Lao động."
        )
    else:
        breakdown = [
            f"Mức lương tối thiểu {unit_label} tại Vùng {norm_region} (từ ngày 01/01/2026 theo Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP): {_vnd_dot(statutory_min)} đồng/{unit_label} (mức tháng: {_vnd_dot(min_month)} đồng/tháng; mức giờ: {_vnd_dot(min_hour)} đồng/giờ).",
            f"Mức lương đang thỏa thuận/chi trả: {_vnd_dot(paid_wage)} đồng/{unit_label} ≥ {_vnd_dot(statutory_min)} đồng/{unit_label} (chênh lệch +{_vnd_dot(diff)} đồng/{unit_label}).",
            "Kết luận: KHÔNG thấp hơn mức lương tối thiểu vùng theo Khoản 1 Điều 90 Bộ luật Lao động và Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP.",
        ]
        explanation = (
            f"Mức lương {_vnd_dot(paid_wage)} đồng/{unit_label} tại Vùng {norm_region} đảm bảo KHÔNG thấp hơn mức lương tối thiểu {unit_label} hiện hành "
            f"là {_vnd_dot(statutory_min)} đồng/{unit_label} theo Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP (hiệu lực từ ngày 01/01/2026)."
        )

    return CalculationResult(
        "MINIMUM_WAGE",
        statutory_min,
        f"Đối chiếu tiền lương với mức lương tối thiểu {unit_label} Vùng {norm_region}",
        basis,
        {
            "region": norm_region,
            "unit": norm_unit,
            "monthly_minimum": min_month,
            "hourly_minimum": min_hour,
            "paid_wage": paid_wage,
            "difference": diff,
            "shortfall": shortfall,
            "is_below_minimum": is_below,
            "compliant": not is_below,
            "effective_from": "2026-01-01",
            "mode": "comparison",
        },
        formula_id="MINIMUM_WAGE_293_2025",
        breakdown=breakdown,
        explanation=explanation,
    )


def calculate_historical_minimum_wage(
    region: str | None, *, unit: str, paid_wage: float | None, reference_date: date,
) -> CalculationResult:
    basis = "Khoản 1 Điều 3; khoản 1, 2 Điều 4; khoản 1 Điều 5 Nghị định 74/2024/NĐ-CP"
    table = {"I": (4_960_000, 23_800), "II": (4_410_000, 21_200),
             "III": (3_860_000, 18_600), "IV": (3_450_000, 16_600)}
    if not date(2024, 7, 1) <= reference_date <= date(2025, 12, 31):
        return CalculationResult("MINIMUM_WAGE", 0, "", "", {}, needs_clarification=True,
                                 missing_fields=["reference_date"],
                                 explanation="Chưa có bảng lương tối thiểu đã kiểm chứng cho thời điểm này; cần đối chiếu văn bản cũ trước khi tính.")
    norm_region = (region or "").upper().strip()
    if norm_region not in table or unit not in {"hour", "month"}:
        return CalculationResult("MINIMUM_WAGE", 0, "", basis, {}, needs_clarification=True,
                                 missing_fields=["region", "unit"], explanation="Cần vùng lương và đơn vị giờ/tháng tại thời điểm sự việc.")
    if paid_wage is not None:
        invalid = BenefitCalculator._invalid_inputs("MINIMUM_WAGE", paid_wage=(paid_wage, 1, 1e15, False))
        if invalid:
            return invalid
    monthly, hourly = table[norm_region]
    amount = monthly if unit == "month" else hourly
    label = "tháng" if unit == "month" else "giờ"
    text = (
        f"Mức lương tối thiểu vùng {norm_region} là {_vnd_dot(amount)} đồng/{label} "
        f"(mức tháng: {_vnd_dot(monthly)} đồng/tháng; mức giờ: {_vnd_dot(hourly)} đồng/giờ), "
        "theo Khoản 1 Điều 3 Nghị định 74/2024/NĐ-CP, giai đoạn 01/07/2024–31/12/2025."
    )
    breakdown = [
        f"Mức lương tối thiểu tháng tại Vùng {norm_region}: {_vnd_dot(monthly)} đồng/tháng (Khoản 1 Điều 3 Nghị định 74/2024/NĐ-CP, giai đoạn 01/07/2024–31/12/2025).",
        f"Mức lương tối thiểu giờ tại Vùng {norm_region}: {_vnd_dot(hourly)} đồng/giờ (Khoản 1 Điều 3 Nghị định 74/2024/NĐ-CP, giai đoạn 01/07/2024–31/12/2025).",
    ]
    variables = {"region": norm_region, "unit": unit, "monthly_minimum": monthly, "hourly_minimum": hourly,
                 "effective_from": "2024-07-01", "reference_date": reference_date.isoformat(),
                 "document_id": "ND_74_2024", "mode": "lookup" if paid_wage is None else "comparison"}
    if paid_wage is not None:
        shortfall = max(0, amount - paid_wage)
        variables.update(paid_wage=paid_wage, shortfall=shortfall, compliant=shortfall == 0,
                         is_below_minimum=shortfall > 0, difference=paid_wage - amount)
        cmp_line = (f"Lương {_vnd_dot(paid_wage)} đồng/{label} " +
                    (f"THẤP HƠN mức tối thiểu {_vnd_dot(shortfall)} đồng/{label}." if shortfall else "KHÔNG thấp hơn mức tối thiểu."))
        text += " " + cmp_line
        breakdown.append(cmp_line)
    return CalculationResult("MINIMUM_WAGE", float(amount), "Đối chiếu mức lương tại thời điểm sự việc", basis,
                             variables, formula_id="MINIMUM_WAGE_74_2024", breakdown=breakdown, explanation=text)


def calculate_severance_allowance(
    worked_months: int | None, insured_months: int | None, paid_months: int | None,
    avg_salary_6m: float | None, *, eligible_termination: bool | None = None,
) -> CalculationResult:
    """Article 46 and Article 8 Decree 145; eligibility is supplied explicitly.

    insured_months/paid_months are disjoint periods excluded from worked_months.
    The 12-month entry condition uses actual tenure, before these exclusions.
    """
    basis = "Điều 46 Bộ luật Lao động; khoản 1, 3, 5 Điều 8 Nghị định 145/2020/NĐ-CP"
    invalid = BenefitCalculator._invalid_inputs("SEVERANCE_ALLOWANCE", worked_months=(worked_months, 0, 1200, True),
                                               insured_months=(insured_months, 0, 1200, True),
                                               paid_months=(paid_months, 0, 1200, True),
                                               avg_salary_6m=(avg_salary_6m, 1, 1e15, False))
    if invalid:
        return invalid
    missing = [key for key, value in locals().copy().items()
               if key in {"worked_months", "insured_months", "paid_months", "avg_salary_6m", "eligible_termination"} and value is None]
    if missing:
        return CalculationResult("SEVERANCE_ALLOWANCE", 0, "1/2 × số năm được tính × lương bình quân", basis, {},
                                 needs_clarification=True, missing_fields=missing,
                                 explanation="Để chốt số tiền, cần biết tổng thời gian làm việc thực tế, phần thời gian "
                                             "đã tham gia bảo hiểm thất nghiệp (BHTN) và phần thời gian đã được chi trả "
                                             "trợ cấp thôi việc hoặc trợ cấp mất việc. Hai khoản thời gian bị trừ phải "
                                             "không trùng nhau. Bạn cho biết phần còn thiếu theo tháng, cùng lương bình "
                                             "quân 6 tháng cuối và căn cứ chấm dứt nếu chưa cung cấp nhé.")
    assert worked_months is not None and insured_months is not None and paid_months is not None and avg_salary_6m is not None
    if insured_months + paid_months > worked_months:
        return CalculationResult("SEVERANCE_ALLOWANCE", 0, "Thời gian loại trừ không hợp lệ", basis, {},
                                 needs_clarification=True, missing_fields=["excluded_periods"],
                                 explanation="Tổng thời gian loại trừ lớn hơn thời gian làm việc; cần kiểm tra lại các khoảng thời gian có bị trùng hay không.")
    if worked_months < 12 or eligible_termination is not True:
        return CalculationResult("SEVERANCE_ALLOWANCE", 0, "Chưa đáp ứng điều kiện trợ cấp thôi việc", basis, {},
                                 is_eligible=False, ineligibility_reason="Chưa đủ 12 tháng làm việc hoặc không thuộc trường hợp hưởng theo Điều 46.")
    months = worked_months - insured_months - paid_months
    years, remainder = divmod(months, 12)
    eligible_years = years + (0.5 if 0 < remainder <= 6 else 1 if remainder > 6 else 0)
    total = float((Decimal(str(avg_salary_6m)) * Decimal(str(eligible_years)) / 2).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    return CalculationResult("SEVERANCE_ALLOWANCE", total, "1/2 × số năm được tính × lương bình quân", basis,
                             {"eligible_months": months, "eligible_years": eligible_years}, formula_id="SEVERANCE_ALLOWANCE",
                             breakdown=[f"Thời gian sau loại trừ: {months} tháng; làm tròn: {eligible_years} năm.",
                                        f"0,5 × {eligible_years} × {avg_salary_6m:,.0f} = {total:,.0f} VNĐ."],
                             explanation=f"Trợ cấp thôi việc theo các dữ kiện đã xác nhận là {total:,.0f} VNĐ.")
