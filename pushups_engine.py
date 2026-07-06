from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle

# --- Original lookup table (from constants.py) ---
# NOTE: Kept verbatim-ish in structure. This is the "canonical" table your smoothing/distribution
# logic references.
DF_ORIGINAL = pl.DataFrame(
    {
        "week": list(range(1, 25)),
        "sets": [5] * 13 + [8] * 2 + [5] + [9] + [6] + [9] + [6] * 2 + [7] * 3,
        "max": [3, 4, 5, 6, 7, 8, 12, 12, 13, 16, 18, 20, 20, 25, 30, 40, 44, 45, 50, 50, 50, 60, 60, 70],
        "total": [
            12,
            16,
            22,
            24,
            26,
            30,
            45,
            50,
            55,
            63,
            72,
            80,
            86,
            100,
            120,
            130,
            150,
            160,
            170,
            200,
            220,
            230,
            240,
            250,
        ],
        "avg": [
            2.40,
            3.20,
            4.40,
            4.80,
            5.20,
            6.00,
            9.00,
            10.00,
            11.00,
            12.60,
            14.40,
            16.00,
            17.20,
            12.50,
            15.00,
            26.00,
            16.67,
            26.67,
            18.89,
            33.33,
            36.67,
            32.86,
            34.29,
            35.71,
        ],
        "set1": [2, 3, 4, 4, 5, 5, 10, 10, 11, 12, 14, 16, 17, 10, 13, 25, 14, 20, 13, 20, 20, 20, 20, 20],
        "set2": [2, 4, 5, 6, 7, 8, 7, 8, 9, 16, 18, 20, 20, 10, 13, 30, 14, 20, 13, 40, 35, 30, 30, 30],
        "set3": [3, 3, 4, 4, 4, 5, 12, 12, 13, 11, 12, 13, 15, 13, 15, 20, 15, 45, 17, 30, 50, 60, 60, 70],
        "set4": [2, 2, 4, 4, 4, 5, 7, 8, 9, 10, 12, 13, 15, 13, 15, 15, 15, 20, 17, 50, 45, 30, 40, 40],
        "set5": [3, 4, 5, 6, 6, 7, 9, 12, 13, 14, 16, 18, 19, 10, 12, 40, 14, 35, 16, 30, 40, 40, 40, 40],
        "set6": [None] * 13 + [10, 12] + [None] + [14, 20, 16, 30, 30, 30, 30, 30],
        "set7": [None] * 13 + [9, 10] + [None] + [10] + [None] + [14] + [None] * 2 + [20, 20, 20],
        "set8": [None] * 13 + [25, 30] + [None] + [10] + [None] + [14] + [None] * 5,
        "set9": [None] * 16 + [44] + [None] + [50] + [None] * 5,
    }
)

SETS_LOOKUP = {
    (row["max"], row["total"]): row["sets"]
    for row in DF_ORIGINAL.select(["max", "total", "sets"]).iter_rows(named=True)
}

PROPORTIONS: Dict[Tuple[int, str], List[float]] = {
    (1, "A"): [1.00],
    (2, "A"): [0.89, 1.11],
    (3, "A"): [0.88, 1.14, 0.98],
    (4, "A"): [0.92, 1.18, 0.88, 1.02],
    (5, "A"): [0.95, 1.25, 0.84, 0.80, 1.16],
    (6, "A"): [0.75, 0.75, 1.69, 0.75, 1.31, 0.75],
    (6, "B"): [0.60, 1.20, 0.90, 1.50, 0.90, 0.90],
    (6, "C"): [0.55, 0.95, 1.36, 1.23, 1.09, 0.82],
    (7, "A"): [0.61, 0.91, 1.83, 0.91, 1.22, 0.91, 0.61],
    (8, "A"): [0.835, 0.835, 1.02, 1.02, 0.80, 0.80, 0.69, 2.0],
    (9, "A"): [0.765, 0.765, 0.90, 0.90, 0.845, 0.845, 0.67, 0.67, 2.64],
}


def smooth_large_increases(
    df: pl.DataFrame,
    threshold_max_increase_pct: float = 8.0,
    threshold_total_increase_pct: float = 15.0,
    threshold_avg_increase_pct: float = 15.0,
) -> pl.DataFrame:
    """Add rows to smooth out large increases until no increases exceed thresholds."""
    iteration = 0
    while True:
        iteration += 1

        df = df.with_columns(
            (pl.col("total") / pl.col("sets")).alias("avg_per_set"),
            pl.col("max").diff().alias("max_increase"),
            (pl.col("max").diff() / pl.col("max").shift(1) * 100).alias("max_increase_pct"),
            pl.col("total").diff().alias("total_increase"),
            (pl.col("total").diff() / pl.col("total").shift(1) * 100).alias("total_increase_pct"),
            (pl.col("total") / pl.col("sets")).diff().alias("avg_increase"),
            (
                (pl.col("total") / pl.col("sets")).diff()
                / (pl.col("total") / pl.col("sets")).shift(1)
                * 100
            ).alias("avg_increase_pct"),
            (pl.col("sets") < pl.col("sets").shift(1)).alias("sets_decreased"),
        ).with_columns(
            (
                (pl.col("max_increase").is_not_null())
                & (pl.col("sets") >= 4)
                & (
                    (
                        (~pl.col("sets_decreased"))
                        & (pl.col("max_increase_pct") > threshold_max_increase_pct)
                        & (pl.col("max_increase") > 1)
                    )
                    | (
                        (pl.col("sets_decreased"))
                        & (pl.col("max_increase_pct") >= threshold_max_increase_pct * 1.25)
                        & (pl.col("max_increase") > 2)
                    )
                )
            ).alias("large_increase_max"),
            (
                (pl.col("max_increase").is_not_null())
                & (pl.col("sets") >= 4)
                & (
                    (
                        (~pl.col("sets_decreased"))
                        & (pl.col("total_increase_pct") > threshold_total_increase_pct)
                        & (pl.col("total_increase") > 5)
                    )
                    | (
                        (pl.col("sets_decreased"))
                        & (pl.col("total_increase_pct") > threshold_total_increase_pct * 1.5)
                        & (pl.col("total_increase") > 5)
                    )
                )
            ).alias("large_increase_total"),
            (
                (pl.col("max_increase").is_not_null())
                & (pl.col("sets") >= 4)
                & (
                    (
                        (~pl.col("sets_decreased"))
                        & (pl.col("avg_increase_pct") > threshold_avg_increase_pct)
                        & (pl.col("avg_increase") > 1.5)
                    )
                    | (
                        (pl.col("sets_decreased"))
                        & (pl.col("sets") >= 4)
                        & (pl.col("avg_increase_pct") > threshold_avg_increase_pct * 2)
                        & (pl.col("avg_increase") > 3)
                    )
                    | (
                        (pl.col("sets_decreased"))
                        & (pl.col("sets") < 4)
                        & (
                            pl.col("avg_increase_pct")
                            > (threshold_avg_increase_pct + ((9 - pl.col("sets") * (4 + (8 - pl.col("sets"))))))
                        )
                        & (pl.col("avg_increase") > 3)
                    )
                )
            ).alias("large_increase_avg"),
        )

        large_increases = df.filter(
            (pl.col("max_increase").is_not_null())
            & (pl.col("total") > 30)
            & (pl.col("large_increase_max") | pl.col("large_increase_total") | pl.col("large_increase_avg"))
        )

        if large_increases.height == 0:
            return df.drop(["sets_decreased", "large_increase_max", "large_increase_total", "large_increase_avg"])

        new_rows: list[dict[str, int | float]] = []
        for row in large_increases.iter_rows(named=True):
            prev_row = df.filter(pl.col("week") == row["week"] - 1).row(0, named=True)

            new_max = (
                int(
                    round(
                        min(
                            max((prev_row["max"] + 2), (2 * np.floor((prev_row["max"] / 2) * 1.05))),
                            ((prev_row["max"] + row["max"]) / 2),
                        )
                    )
                )
                if row["large_increase_max"]
                else row["max"]
            )

            new_total = (
                int(
                    round(
                        prev_row["total"]
                        + (((new_max - prev_row["max"]) / (row["max"] - prev_row["max"])) * (row["total"] - prev_row["total"]))
                    )
                )
                if row["large_increase_max"]
                else int(round(min((prev_row["total"] * 1.1), ((prev_row["total"] + row["total"]) / 2))))
            )

            new_sets = (
                int(round(max(np.ceil((prev_row["sets"] + row["sets"]) / 2), prev_row["sets"] - 1)))
                if (prev_row["sets"] < 5 or row["sets"] < 5)
                else int(np.floor((prev_row["sets"] + row["sets"]) / 2))
            )

            sets_val = SETS_LOOKUP.get((new_max, new_total), new_sets)

            new_rows.append({"week": row["week"] - 0.5, "sets": sets_val, "max": new_max, "total": new_total})

        new_df = pl.DataFrame(new_rows).with_columns(
            pl.col("sets").cast(pl.Int64),
            pl.col("max").cast(pl.Int64),
            pl.col("total").cast(pl.Int64),
        )

        df = pl.concat([df, new_df], how="diagonal_relaxed").sort("week")
        df = df.with_columns(pl.arange(1, df.height + 1).cast(pl.Int64).alias("week"))

        df = df.drop(
            [
                "avg_per_set",
                "max_increase",
                "max_increase_pct",
                "total_increase",
                "total_increase_pct",
                "avg_increase",
                "avg_increase_pct",
                "sets_decreased",
                "large_increase_max",
                "large_increase_total",
                "large_increase_avg",
            ]
        )

        if iteration > 10:
            # Safety stop: return with derived cols recomputed.
            return df


def distribute_pushups_vectorized(df: pl.DataFrame) -> Dict[str, pl.Series]:
    """Vectorized distribution. Matches the behavior in constants.py."""
    max_sets = df["sets"].max()
    set_values: dict[str, list[int | None]] = {f"set{i+1}": [None] * len(df) for i in range(max_sets)}

    six_set_count = 0

    for i, row in enumerate(df.iter_rows(named=True)):
        matching = DF_ORIGINAL.filter((pl.col("max") == row["max"]) & (pl.col("total") == row["total"]))
        if matching.height > 0:
            for set_num in range(max_sets):
                col = f"set{set_num + 1}"
                if col in matching.columns:
                    set_values[col][i] = matching[0, col]
            continue

        sets_count = int(row["sets"])
        avg_per_set = float(row["total"]) / float(row["sets"])

        if sets_count <= 4:
            values = [int(row["total"]) // sets_count] * sets_count
            remainder = int(row["total"]) % sets_count
            mid = sets_count // 2
            for j in range(remainder):
                values[(mid + j) % sets_count] += 1

            if max(values) < int(row["max"]):
                values[mid] = int(row["max"])
                diff = sum(values) - int(row["total"])
                if diff > 0:
                    for j in range(sets_count):
                        if j != mid and values[j] > diff:
                            values[j] -= diff
                            break
        else:
            if sets_count == 6:
                variation = ["A", "B", "C"][six_set_count % 3]
                six_set_count += 1
            else:
                variation = "A"

            proportions = PROPORTIONS[(sets_count, variation)]
            values = [min(int(round(avg_per_set * p)), int(row["max"])) for p in proportions]

            max_idx = proportions.index(max(proportions))
            if values[max_idx] != int(row["max"]):
                values[max_idx] = int(row["max"])

            while sum(values) != int(row["total"]):
                errors = [(k, values[k] / avg_per_set - proportions[k]) for k in range(sets_count) if k != max_idx]
                non_max_indices = [k for k in range(sets_count) if k != max_idx]

                if sum(values) > int(row["total"]):
                    error_idx = max(range(len(errors)), key=lambda x: errors[x][1])
                    idx = non_max_indices[error_idx]
                    if values[idx] > 1:
                        values[idx] -= 1
                else:
                    error_idx = min(range(len(errors)), key=lambda x: errors[x][1])
                    idx = non_max_indices[error_idx]
                    if values[idx] < int(row["max"]):
                        values[idx] += 1

        for set_num, v in enumerate(values):
            set_values[f"set{set_num + 1}"][i] = v

    return {name: pl.Series(vals) for name, vals in set_values.items()}


def expand_to_workouts(df: pl.DataFrame, start_date: datetime) -> pl.DataFrame:
    """Expand weekly rows into M/W/F workout rows."""
    set_cols = [col for col in df.columns if col.startswith("set") and col != "sets"]
    max_sets = max(int(col.replace("set", "")) for col in set_cols)

    dates: list[datetime] = []
    set_values: dict[str, list[int | None]] = {f"set{i+1}": [] for i in range(max_sets)}

    for row in df.iter_rows(named=True):
        week_start = start_date + timedelta(weeks=int(row["week"]) - 1)
        workout_dates = [week_start, week_start + timedelta(days=2), week_start + timedelta(days=4)]

        for dt in workout_dates:
            dates.append(dt)
            for i in range(max_sets):
                col = f"set{i+1}"
                set_values[col].append(row.get(col, None))

    data: dict[str, object] = {"date": dates}
    data.update(set_values)

    return pl.DataFrame(data).with_columns(
        [
            pl.col("^set[0-9]+$").cast(pl.Int64),
            pl.col("date").dt.strftime("%b %-d, %Y"),
        ]
    )


def export_df_to_pdf(df: pl.DataFrame, output_path: Path) -> None:
    """Export a (date + set columns) DataFrame to a printable PDF matching constants.py formatting.

    Matches the historical behavior:
    - 48 rows per chunk
    - Up to 3 chunks side-by-side per page
    - Drop setN columns that are entirely null
    - Render null/NaN as blank cells
    """
    # Convert inches to points (1 inch = 72 points)
    INCHES_TO_POINTS = 72

    # Define page dimensions in inches
    PAGE_WIDTH = 11.0
    PAGE_HEIGHT = 8.5
    MARGIN = 0.1
    CHUNK_PADDING = 0.15 * INCHES_TO_POINTS  # padding between chunks

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create the PDF document
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=(PAGE_WIDTH * INCHES_TO_POINTS, PAGE_HEIGHT * INCHES_TO_POINTS),
        leftMargin=MARGIN * INCHES_TO_POINTS,
        rightMargin=MARGIN * INCHES_TO_POINTS,
        topMargin=MARGIN * INCHES_TO_POINTS,
        bottomMargin=MARGIN * INCHES_TO_POINTS,
    )

    # Define row height and column width in inches
    ROW_HEIGHT = 0.162 * INCHES_TO_POINTS
    DATE_COL_WIDTH = 0.75 * INCHES_TO_POINTS  # Wider column for dates
    SET_COL_WIDTH = 0.35 * INCHES_TO_POINTS  # Narrower columns for sets

    # Preprocess DataFrame: format numbers and replace NaN
    df = df.with_columns(
        [
            # Keep date column as is
            pl.col("date"),
            # Format set columns: replace NaN with empty string and format as integer
            pl.col("^set[0-9]+$")
            .cast(pl.Float64)
            .fill_null("")
            .map_elements(lambda x: "" if x == "" else f"{round(float(x))}", return_dtype=pl.String),
        ]
    )

    # Set fixed number of rows per chunk
    rows_per_chunk = 48
    total_rows = len(df)

    # Split dataframe into chunks
    chunks = []
    for i in range(0, total_rows, rows_per_chunk):
        chunk = df.slice(i, min(rows_per_chunk, total_rows - i))
        # Drop columns that are all empty
        chunk = chunk.select(
            [col for col in chunk.columns if not chunk[col].cast(pl.String).is_in(["", "None"]).all()]
        )
        chunks.append(chunk)

    # Create tables for chunks
    elements = []
    chunk_tables = []
    chunks_per_row = 3

    for chunk_idx, chunk in enumerate(chunks):
        # Calculate this chunk's width
        chunk_width = DATE_COL_WIDTH + (SET_COL_WIDTH * (len(chunk.columns) - 1))

        # Convert chunk to list format
        data = [list(chunk.columns)] + chunk.to_numpy().tolist()

        # Calculate column widths - date column wider than set columns
        col_widths = [DATE_COL_WIDTH if i == 0 else SET_COL_WIDTH for i in range(len(chunk.columns))]

        # Create table
        table = Table(
            data,
            colWidths=col_widths,
            rowHeights=[ROW_HEIGHT] * len(data),
            repeatRows=1,
        )

        # Add style to the table
        style = TableStyle(
            [
                # Grid and colors
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                # Header row styling (row 0)
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8),
                # Data rows styling (row 1 onwards)
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 7),
                # Alignment for all cells
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                # Explicit vertical alignment for data rows
                ("VALIGN", (0, 1), (-1, -1), "TOP"),
                # Cell padding
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ("LEFTPADDING", (0, 0), (-1, -1), 1),
                ("RIGHTPADDING", (0, 0), (-1, -1), 1),
            ]
        )
        table.setStyle(style)
        chunk_tables.append((table, chunk_width))

        # When we have enough tables for a row (or it's the last chunk)
        if len(chunk_tables) == chunks_per_row or chunk_idx == len(chunks) - 1:
            # Calculate total width of this row including padding
            total_row_width = sum(width for _, width in chunk_tables) + (len(chunk_tables) - 1) * CHUNK_PADDING

            # Calculate remaining space on page
            available_width = (PAGE_WIDTH * INCHES_TO_POINTS) - (2 * MARGIN * INCHES_TO_POINTS)
            side_margin = (available_width - total_row_width) / 2

            # Create widths list with padding between chunks and side margins
            row_widths = [side_margin]  # Start with left margin
            row_data = [None]  # Corresponding empty cell

            for i, (table, width) in enumerate(chunk_tables):
                row_widths.append(width)
                row_data.append(table)
                if i < len(chunk_tables) - 1:  # Don't add padding after last chunk
                    row_widths.append(CHUNK_PADDING)
                    row_data.append(None)

            row_widths.append(side_margin)  # End with right margin
            row_data.append(None)  # Corresponding empty cell

            # Create a row of tables with padding and margins
            row = Table(
                [row_data],
                colWidths=row_widths,
                spaceBefore=CHUNK_PADDING / 2,
                spaceAfter=CHUNK_PADDING / 2,
            )

            # Add style to center the row
            row_style = TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
            row.setStyle(row_style)

            elements.append(row)
            chunk_tables = []  # Reset for next row

    # Build the PDF
    doc.build(elements)


@dataclass(frozen=True)
class PlanBounds: # these are just default values - running in CLI will prompt for actual values you want to use.
    sets_start: int = 5
    sets_end: int = 5
    max_start: int = 3
    max_end: int = 100
    total_start: int = 12
    total_end: int = 260


def build_weekly_df(bounds: PlanBounds) -> pl.DataFrame:
    """Build initial weekly DF with your complex filtering + endpoint rows."""
    df = DF_ORIGINAL.filter(
        ((pl.col("max") > bounds.max_start) & (pl.col("max") < bounds.max_end))
        | ((pl.col("total") > bounds.total_start) & (pl.col("total") < bounds.total_end))
    ).select(["week", "sets", "max", "total"])

    # This mirrors your constants.py endpoint-row logic
    sets = [bounds.sets_start, bounds.sets_end]
    max_per_set = [bounds.max_start, bounds.max_end]
    total = [bounds.total_start, bounds.total_end]

    if sets[0] < 4 or sets[-1] < 4:
        if sets[0] < 4:
            extra_start = 4 - sets[0]
            df_start = pl.DataFrame(
                {
                    "week": [int(df["week"].min()) - (1 + extra_start - i) for i in range(0, extra_start + 1)],
                    "sets": [sets[0] + i for i in range(0, extra_start + 1)],
                    "max": [
                        max_per_set[0]
                        + int(round(i * ((int(df["max"].min()) - max_per_set[0]) / (extra_start + 1))))
                        for i in range(0, extra_start + 1)
                    ],
                    "total": [
                        total[0] + int(np.floor(i * ((int(df["total"].min()) - total[0]) / (extra_start + 1))))
                        for i in range(0, extra_start + 1)
                    ],
                }
            )
        else:
            df_start = pl.DataFrame({"week": [int(df["week"].min()) - 1], "sets": [sets[0]], "max": [max_per_set[0]], "total": [total[0]]})

        if sets[-1] < 4:
            extra_end = 4 - sets[-1]
            df_end = pl.DataFrame(
                {
                    "week": [int(df["week"].max()) + i for i in range(1, extra_end + 2)],
                    "sets": [sets[-1] + extra_end - i for i in range(0, extra_end + 1)],
                    "max": [int(round(max_per_set[-1] * 0.96 ** (extra_end - i))) for i in range(0, extra_end + 1)],
                    "total": [int(round(total[-1] + (total[-1] * 0.4 * (extra_end - i)))) for i in range(0, extra_end + 1)],
                }
            )
        else:
            df_end = pl.DataFrame({"week": [int(df["week"].max()) + 1], "sets": [sets[-1]], "max": [max_per_set[-1]], "total": [total[-1]]})

        df0 = pl.concat([df_start, df_end], how="diagonal_relaxed")
    else:
        df0 = pl.DataFrame(
            {
                "week": [int(df["week"].min()) - 1, int(df["week"].max()) + 1],
                "sets": sets,
                "max": max_per_set,
                "total": total,
            }
        )

    df = pl.concat([df, df0], how="diagonal_relaxed").sort("week")
    df = df.with_columns(pl.arange(1, df.height + 1).cast(pl.Int64).alias("week"))
    return df


def generate_complex_plan_pdf(
    *,
    bounds: PlanBounds,
    start_date: datetime,
    output_pdf: Path,
    threshold_max_increase_pct: float = 8.0,
    threshold_total_increase_pct: float = 15.0,
    threshold_avg_increase_pct: float = 15.0,
) -> Path:
    """End-to-end: build weekly DF -> smooth -> distribute -> expand -> export PDF."""
    df = build_weekly_df(bounds)
    df = smooth_large_increases(
        df,
        threshold_max_increase_pct=threshold_max_increase_pct,
        threshold_total_increase_pct=threshold_total_increase_pct,
        threshold_avg_increase_pct=threshold_avg_increase_pct,
    )

    set_values = distribute_pushups_vectorized(df)
    df = df.with_columns([pl.Series(name, values) for name, values in set_values.items()])

    expanded = expand_to_workouts(df, start_date=start_date)
    export_df_to_pdf(expanded, Path(output_pdf))
    return Path(output_pdf)
