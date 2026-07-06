from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from pushups_engine import PlanBounds, generate_complex_plan_pdf


def _parse_int(prompt: str, default: int) -> int:
    while True:
        raw = input(f"{prompt} [default: {default}]: ").strip()
        if not raw:
            return default
        try:
            val = int(raw)
            if val <= 0:
                print("Please enter a positive integer.")
                continue
            return val
        except ValueError:
            print("Please enter a valid integer.")


def _parse_float(prompt: str, default: float) -> float:
    while True:
        raw = input(f"{prompt} [default: {default}]: ").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            print("Please enter a valid number.")


def _parse_date(prompt: str, default: datetime) -> datetime:
    while True:
        raw = input(f"{prompt} [default: {default.strftime('%Y-%m-%d')}]: ").strip()
        if not raw:
            return default
        try:
            return datetime.strptime(raw, "%Y-%m-%d")
        except ValueError:
            print("Invalid date format. Use YYYY-MM-DD.")


def _default_next_monday() -> datetime:
    today = datetime.now().date()
    days_until_monday = (7 - today.weekday()) % 7
    start = today + timedelta(days=days_until_monday)
    return datetime.combine(start, datetime.min.time())


def main() -> None:
    print("\nComplex push-up plan (constants.py-style) → PDF\n")

    sets_start = _parse_int("Start sets", 5)
    sets_end = _parse_int("End sets", 5)
    max_start = _parse_int("Start max-per-set", 3)
    max_end = _parse_int("End max-per-set", 100)
    total_start = _parse_int("Start total", 12)
    total_end = _parse_int("End total", 260)

    start_date = _parse_date("Start date (YYYY-MM-DD)", _default_next_monday())

    thr_max = _parse_float("Smoothing threshold: max increase %", 8.0)
    thr_total = _parse_float("Smoothing threshold: total increase %", 15.0)
    thr_avg = _parse_float("Smoothing threshold: avg/set increase %", 15.0)

    default_pdf = Path.cwd() / f"pushups_complex_{start_date.strftime('%Y-%m-%d')}.pdf"
    out_raw = input(f"Output PDF path [default: {default_pdf}]: ").strip()
    output_pdf = Path(out_raw) if out_raw else default_pdf

    bounds = PlanBounds(
        sets_start=sets_start,
        sets_end=sets_end,
        max_start=max_start,
        max_end=max_end,
        total_start=total_start,
        total_end=total_end,
    )

    out = generate_complex_plan_pdf(
        bounds=bounds,
        start_date=start_date,
        output_pdf=output_pdf,
        threshold_max_increase_pct=thr_max,
        threshold_total_increase_pct=thr_total,
        threshold_avg_increase_pct=thr_avg,
    )
    print(f"\n✅ PDF created: {out}\n")


if __name__ == "__main__":
    main()
