import polars as pl
import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime, timedelta
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Spacer
from reportlab.lib.units import inch

sets = [5, 5]
max_per_set = [3, 100]
total = [12, 260]

df_original = pl.DataFrame({
    "week": list(range(1, 25)),
    "sets": [5]*13 + [8]*2 + [5] + [9] + [6] + [9] + [6]*2 + [7]*3,
    "max": [3,4,5,6,7,8,12,12,13,16,18,20,20,25,30,40,44,45,50,50,50,60,60,70],
    "total": [12,16,22,24,26,30,45,50,55,63,72,80,86,100,120,130,150,160,170,200,220,230,240,250],
    "avg": [2.40,3.20,4.40,4.80,5.20,6.00,9.00,10.00,11.00,12.60,14.40,16.00,17.20,12.50,15.00,26.00,16.67,26.67,18.89,33.33,36.67,32.86,34.29,35.71],
    "set1": [2,3,4,4,5,5,10,10,11,12,14,16,17,10,13,25,14,20,13,20,20,20,20,20],
    "set2": [2,4,5,6,7,8,7,8,9,16,18,20,20,10,13,30,14,20,13,40,35,30,30,30],
    "set3": [3,3,4,4,4,5,12,12,13,11,12,13,15,13,15,20,15,45,17,30,50,60,60,70],
    "set4": [2,2,4,4,4,5,7,8,9,10,12,13,15,13,15,15,15,20,17,50,45,30,40,40],
    "set5": [3,4,5,6,6,7,9,12,13,14,16,18,19,10,12,40,14,35,16,30,40,40,40,40],
    "set6": [None]*13 + [10,12] + [None] + [14,20,16,30,30,30,30,30],
    "set7": [None]*13 + [9,10] + [None] + [10] + [None] + [14] + [None]*2 + [20,20,20],
    "set8": [None]*13 + [25,30] + [None] + [10] + [None] + [14] + [None]*5,
    "set9": [None]*16 + [44] + [None] + [50] + [None]*5
})

df = df_original.filter(((pl.col("max") > min(max_per_set))&(pl.col("max") < max(max_per_set))) | ((pl.col("total") > min(total))&(pl.col("total") < max(total)))).select(["week", "sets", "max", "total"])

# Check if we need additional rows for initial or final sets < 4
if sets[0] < 4 or sets[-1] < 4:
    # Handle initial sets < 4
    if sets[0] < 4:
        extra_rows_needed_start = 4 - sets[0]
        df_start = pl.DataFrame({
            "week": [min(df["week"]) - (1 + extra_rows_needed_start - i) for i in range(0, extra_rows_needed_start + 1)],
            "sets": [sets[0] + i for i in range(0, extra_rows_needed_start + 1)],
            "max": [max_per_set[0] + int(round(i*((min(df["max"]) - max_per_set[0])/(extra_rows_needed_start+1)))) for i in range(0, extra_rows_needed_start + 1)],
            "total": [total[0] + int(np.floor(i*((min(df["total"]) - total[0])/(extra_rows_needed_start+1)))) for i in range(0, extra_rows_needed_start + 1)]
        })
    else:
        df_start = pl.DataFrame({
            "week": [min(df["week"]) - 1],
            "sets": [sets[0]],
            "max": [max_per_set[0]],
            "total": [total[0]]
        })

    # Handle final sets < 4
    if sets[-1] < 4:
        extra_rows_needed_end = 4 - sets[-1]
        df_end = pl.DataFrame({
            "week": [max(df["week"]) + i for i in range(1, extra_rows_needed_end + 2)],
            "sets": [sets[-1] + extra_rows_needed_end - i for i in range(0, extra_rows_needed_end + 1)],
            "max": [int(round(max_per_set[-1]*0.96**(extra_rows_needed_end - i))) for i in range(0, extra_rows_needed_end + 1)],
            "total": [int(round(total[-1] + (total[-1] * 0.4*(extra_rows_needed_end - i)))) for i in range(0, extra_rows_needed_end + 1)]
        })
    else:
        df_end = pl.DataFrame({
            "week": [max(df["week"]) + 1],
            "sets": [sets[-1]],
            "max": [max_per_set[-1]],
            "total": [total[-1]]
        })

    # Combine start and end DataFrames
    df0 = pl.concat([df_start, df_end], how="diagonal_relaxed")
else:
    df0 = pl.DataFrame({
        "week": [(min(df["week"])-1), (max(df["week"])+1)],
        "sets": sets,
        "max": max_per_set,
        "total": total
    })

df = pl.concat([df, df0], how="diagonal_relaxed").sort("week")

# Reset week numbers to be sequential from 1 to n
df = df.with_columns(
    pl.arange(1, df.height + 1).cast(pl.Int64).alias("week")
)

# Create lookup dictionary for max/total combinations
SETS_LOOKUP = {(row['max'], row['total']): row['sets'] 
              for row in df_original.select(['max', 'total', 'sets']).iter_rows(named=True)}

def smooth_large_increases(df: pl.DataFrame, threshold_max_increase_pct: float = 8.0, threshold_total_increase_pct: float = 15.0, threshold_avg_increase_pct: float = 15.0) -> pl.DataFrame:
    """Add rows to smooth out large increases until no increases exceed the thresholds."""
    
    iteration = 0
    while True:
        # print(f"Iteration {iteration}: Processing {df.height} rows...")
        iteration += 1
        
        # Add average per set and increase columns
        df = df.with_columns(
            (pl.col("total") / pl.col("sets")).alias("avg_per_set"),
            pl.col("max").diff().alias("max_increase"),
            (pl.col("max").diff() / pl.col("max").shift(1) * 100).alias("max_increase_pct"),
            pl.col("total").diff().alias("total_increase"),
            (pl.col("total").diff() / pl.col("total").shift(1) * 100).alias("total_increase_pct"),
            (pl.col("total") / pl.col("sets")).diff().alias("avg_increase"),
            ((pl.col("total") / pl.col("sets")).diff() / (pl.col("total") / pl.col("sets")).shift(1) * 100).alias("avg_increase_pct"),
            # Add set change indicator
            (pl.col("sets") < pl.col("sets").shift(1)).alias("sets_decreased"),
        ).with_columns(
            # Add large increase indicators
            (
                (pl.col("max_increase").is_not_null()) &
                (pl.col("sets") >= 4) &
                (
                    (~pl.col("sets_decreased") & (pl.col("max_increase_pct") > threshold_max_increase_pct) & (pl.col("max_increase") > 1)) |
                    (pl.col("sets_decreased") & (pl.col("max_increase_pct") >= threshold_max_increase_pct * 1.25) & (pl.col("max_increase") > 2))
                )
            ).alias("large_increase_max"),
            (
                (pl.col("max_increase").is_not_null()) &
                (pl.col("sets") >= 4) &
                (
                    (~pl.col("sets_decreased") & (pl.col("total_increase_pct") > threshold_total_increase_pct) & (pl.col("total_increase") > 5)) |
                    (pl.col("sets_decreased") & (pl.col("total_increase_pct") > threshold_total_increase_pct * 1.5) & (pl.col("total_increase") > 5))
                )
            ).alias("large_increase_total"),
            (
                (pl.col("max_increase").is_not_null()) &
                (pl.col("sets") >= 4) &
                (
                    (~pl.col("sets_decreased") & (pl.col("avg_increase_pct") > threshold_avg_increase_pct) & (pl.col("avg_increase") > 1.5)) |
                    (pl.col("sets_decreased") & (pl.col("sets") >= 4) & (pl.col("avg_increase_pct") > threshold_avg_increase_pct * 2) & (pl.col("avg_increase") > 3)) |
                    (pl.col("sets_decreased") & (pl.col("sets") < 4) & (pl.col("avg_increase_pct") > (threshold_avg_increase_pct + ((9-pl.col("sets")*(4+(8-pl.col("sets"))))))) & (pl.col("avg_increase") > 3))
                )
            ).alias("large_increase_avg")
        )
        
        # Check if any increases exceed thresholds
        large_increases = df.filter(
            (pl.col("max_increase").is_not_null())  # Ensure we don't process the first row
            & (pl.col("total") > 30)
            & (
                pl.col("large_increase_max") |
                pl.col("large_increase_total") |
                pl.col("large_increase_avg")
            )
        )
        
        # print(f"Found {large_increases.height} rows with large increases")
        
        if large_increases.height == 0:
            print("No more large increases found. Done!")
            # Drop the temporary columns before returning
            return df.drop(["sets_decreased", "large_increase_max", "large_increase_total", "large_increase_avg"])
            
        # Create new rows with midpoint values
        new_rows = []
        for row in large_increases.iter_rows(named=True):
            prev_row = df.filter(pl.col("week") == row["week"] - 1).row(0, named=True)
            
            # Calculate midpoint values only when needed
            new_max = int(round(min(max((prev_row["max"]+2), (2*np.floor((prev_row["max"]/2)*1.05))),((prev_row["max"] + row["max"]) / 2)))) if row["large_increase_max"] else row["max"]
            
            new_total = int(round(prev_row["total"]+(((new_max - prev_row["max"])/(row["max"] - prev_row["max"]))*(row["total"]-prev_row["total"])))) if row["large_increase_max"] else int(round(min((prev_row["total"]*1.1),((prev_row["total"] + row["total"]) / 2))))
            
            new_sets = int(round(max(np.ceil((prev_row["sets"] + row["sets"]) / 2), prev_row["sets"]-1))) if (prev_row["sets"] < 5 or row["sets"] < 5) else int(np.floor((prev_row["sets"] + row["sets"]) / 2))
            
            # Use lookup dictionary instead of filtering
            sets = SETS_LOOKUP.get((new_max, new_total), new_sets)
            
            new_row = {
                "week": row["week"] - 0.5,  # Insert between weeks
                "sets": sets,
                "max": new_max,
                "total": new_total
            }
            new_rows.append(new_row)
        
        # Add new rows to DataFrame
        if new_rows:
            new_df = pl.DataFrame(new_rows)
            
            # Cast columns to match original DataFrame types
            new_df = new_df.with_columns([
                pl.col("sets").cast(pl.Int64),
                pl.col("max").cast(pl.Int64),
                pl.col("total").cast(pl.Int64)
            ])
            
            # Combine and sort
            df = pl.concat([df, new_df], how="diagonal_relaxed").sort("week")
            
            # Renumber weeks from 1 to n (as integers)
            df = df.with_columns(
                pl.arange(1, df.height + 1).cast(pl.Int64).alias("week")
            )
            tmp = df.drop(["sets_decreased", "large_increase_max", "large_increase_total", "large_increase_avg"])
            # Drop the derived columns so they'll be recalculated in the next iteration
            df = df.drop(["avg_per_set", "max_increase", "max_increase_pct", 
                         "total_increase", "total_increase_pct", 
                         "avg_increase", "avg_increase_pct", "sets_decreased", "large_increase_max", "large_increase_total", "large_increase_avg"])
            
            # print(f"Added {len(new_rows)} new rows")
        
        if iteration > 10:  # Safety limit
            print("Reached maximum iterations. Stopping.")
            # Calculate final values before returning
            tmp = df.with_columns([
                (pl.col("total") / pl.col("sets")).alias("avg_per_set"),
                pl.col("max").diff().alias("max_increase"),
                (pl.col("max").diff() / pl.col("max").shift(1) * 100).alias("max_increase_pct"),
                pl.col("total").diff().alias("total_increase"),
                (pl.col("total").diff() / pl.col("total").shift(1) * 100).alias("total_increase_pct"),
                (pl.col("total") / pl.col("sets")).diff().alias("avg_increase"),
                ((pl.col("total") / pl.col("sets")).diff() / (pl.col("total") / pl.col("sets")).shift(1) * 100).alias("avg_increase_pct")
            ])
            return tmp

    return df

# Proportions for different set configurations
PROPORTIONS: Dict[Tuple[int, str], List[float]] = {
    (1, 'A'): [1.00],
    (2, 'A'): [0.89, 1.11],
    (3, 'A'): [0.88, 1.14, 0.98],
    (4, 'A'): [0.92, 1.18, 0.88, 1.02],
    (5, 'A'): [0.95, 1.25, 0.84, 0.80, 1.16],
    (6, 'A'): [0.75, 0.75, 1.69, 0.75, 1.31, 0.75],
    (6, 'B'): [0.60, 1.20, 0.90, 1.50, 0.90, 0.90],
    (6, 'C'): [0.55, 0.95, 1.36, 1.23, 1.09, 0.82],
    (7, 'A'): [0.61, 0.91, 1.83, 0.91, 1.22, 0.91, 0.61],
    (8, 'A'): [0.835, 0.835, 1.02, 1.02, 0.80, 0.80, 0.69, 2.0],
    (9, 'A'): [0.765, 0.765, 0.90, 0.90, 0.845, 0.845, 0.67, 0.67, 2.64]
}

def distribute_pushups(total: int, sets: int, max_per_set: int, variation: str = 'A') -> List[int]:
    """
    Distribute pushups across sets using predefined proportions while respecting maximum per set.
    Proportions are multipliers of the average (total/sets).
    Ensures at least one set hits the maximum value and maintains relative rankings (ties allowed).
    Minimizes maximum absolute error from target proportions for non-max values.
    
    Args:
        total: Target total number of pushups
        sets: Number of sets to distribute across
        max_per_set: Maximum pushups allowed in any single set
        variation: Which variation of proportions to use ('A', '1', '2', '0')
    
    Returns:
        List of pushup counts per set
    """
    if (sets, variation) not in PROPORTIONS:
        raise ValueError(f"No proportions defined for {sets} sets with variation {variation}")
    
    proportions = PROPORTIONS[(sets, variation)]
    avg_per_set = total / sets
    
    # Apply proportions to average and round
    result = [round(avg_per_set * p) for p in proportions]
    
    # If no value equals max_per_set, set the highest proportion's value to max_per_set
    max_idx = proportions.index(max(proportions))
    if result[max_idx] != max_per_set:
        result[max_idx] = max_per_set
    
    # Adjust non-max values to match total while minimizing error from proportions
    while sum(result) != total:
        # Calculate errors for non-max values
        errors = [(result[i] / avg_per_set - proportions[i]) 
                 for i in range(sets) if i != max_idx]
        non_max_indices = [i for i in range(sets) if i != max_idx]
        
        if sum(result) > total:
            # Need to decrease - find largest positive error
            error_idx = max(range(len(errors)), key=lambda i: errors[i])
            idx_to_adjust = non_max_indices[error_idx]
            if result[idx_to_adjust] > 1:
                result[idx_to_adjust] -= 1
        else:
            # Need to increase - find largest negative error
            error_idx = min(range(len(errors)), key=lambda i: errors[i])
            idx_to_adjust = non_max_indices[error_idx]
            if result[idx_to_adjust] < max_per_set:
                result[idx_to_adjust] += 1
    
    return result

def distribute_pushups_vectorized(df: pl.DataFrame) -> Dict[str, pl.Series]:
    """
    Vectorized version of distribute_pushups that operates on entire DataFrame at once.
    Returns a dictionary of Series for each set column.
    """
    # print("Processing set counts:", df["sets"].unique())
    max_sets = df["sets"].max()
    avg_per_set = df["total"] / df["sets"]
    print(f"Total rows to process: {df.height}")
    
    # Create result dictionary
    set_values = {}
    
    # Initialize all columns with None
    for set_num in range(max_sets):
        set_values[f"set{set_num + 1}"] = [None] * len(df)
    
    # Keep track of how many 6-set rows we've seen
    six_set_count = 0
    
    # First pass: check for exact matches in df_original
    print("Starting row processing...")
    for i, row in enumerate(df.iter_rows(named=True)):
        if i % 10 == 0:  # Print progress every 10 rows
            print(f"Processing row {i} of {df.height}")
            
        matching_row = df_original.filter(
            (pl.col("max") == row["max"]) & 
            (pl.col("total") == row["total"])
        )
        
        if matching_row.height > 0:
            # print(f"Found exact match for row {i}")
            # Use the set values from df_original
            for set_num in range(max_sets):
                col_name = f"set{set_num + 1}"
                if col_name in matching_row.columns:
                    set_values[col_name][i] = matching_row[0, col_name]
            continue
            
        # For rows without matches, calculate using proportions
        sets_count = row["sets"]
        
        # Special handling for small set counts
        if sets_count <= 4:
            # Simple distribution for small set counts
            values = [row["total"] // sets_count] * sets_count
            remainder = row["total"] % sets_count
            
            # Distribute remainder starting with the middle set
            mid = sets_count // 2
            for j in range(remainder):
                values[(mid + j) % sets_count] += 1
                
            # Ensure at least one set equals max_per_set
            if max(values) < row["max"]:
                values[mid] = row["max"]
                # Redistribute the difference
                diff = sum(values) - row["total"]
                if diff > 0:
                    for j in range(sets_count):
                        if j != mid and values[j] > diff:
                            values[j] -= diff
                            break
        else:
            # Regular proportion-based distribution for larger set counts
            if sets_count == 6:
                variation = ['A', 'B', 'C'][six_set_count % 3]
                six_set_count += 1
            else:
                variation = 'A'
                
            proportions = PROPORTIONS[(sets_count, variation)]
            # Calculate initial values
            values = [min(round(row["avg_per_set"] * p), row["max"]) for p in proportions]
            
            # Ensure at least one set equals max_per_set
            max_idx = proportions.index(max(proportions))
            if values[max_idx] != row["max"]:
                values[max_idx] = row["max"]
            
            # Adjust non-max values to match total while minimizing error from proportions
            while sum(values) != row["total"]:
                # Calculate errors for non-max values
                errors = [(i, values[i] / row["avg_per_set"] - proportions[i]) 
                         for i in range(sets_count) if i != max_idx]
                non_max_indices = [i for i in range(sets_count) if i != max_idx]
                
                if sum(values) > row["total"]:
                    # Need to decrease - find largest positive error
                    error_idx = max(range(len(errors)), key=lambda i: errors[i][1])
                    idx_to_adjust = non_max_indices[error_idx]
                    if values[idx_to_adjust] > 1:
                        values[idx_to_adjust] -= 1
                else:
                    # Need to increase - find largest negative error
                    error_idx = min(range(len(errors)), key=lambda i: errors[i][1])
                    idx_to_adjust = non_max_indices[error_idx]
                    if values[idx_to_adjust] < row["max"]:
                        values[idx_to_adjust] += 1
        
        # Store the calculated values
        for set_num, value in enumerate(values):
            col_name = f"set{set_num + 1}"
            set_values[col_name][i] = value
    
    # Convert lists to Series
    return {name: pl.Series(values) for name, values in set_values.items()}

print("Starting smooth_large_increases...")
df = smooth_large_increases(df)
print("Finished smooth_large_increases")

print("\nStarting distribute_pushups_vectorized...")
set_values = distribute_pushups_vectorized(df)
df = df.with_columns([pl.Series(name, values) for name, values in set_values.items()])
print("Finished distribute_pushups_vectorized")

# # Print with all columns visible
# with pl.Config() as cfg:
#     cfg.set_tbl_cols(-1)
#     cfg.set_tbl_rows(-1)
#     print("\nFinal DataFrame:")
#     print(df)

def expand_to_workouts(df: pl.DataFrame, start_date: datetime) -> pl.DataFrame:
    # Get all set columns (set1, set2, etc.)
    set_cols = [col for col in df.columns if col.startswith("set") and col != "sets"]
    max_sets = max(int(col.replace("set", "")) for col in set_cols)
    print(f"Total rows to process: {df.height}")
    
    # Create lists for each column
    dates = []
    set_values = {f"set{i+1}": [] for i in range(max_sets)}
    
    # Fill the lists
    for row in df.iter_rows(named=True):
        week_start = start_date + timedelta(weeks=row['week']-1)
        
        # Monday, Wednesday, Friday
        workout_dates = [
            week_start,  # Monday
            week_start + timedelta(days=2),  # Wednesday
            week_start + timedelta(days=4),  # Friday
        ]
        
        for date in workout_dates:
            dates.append(date)
            for i in range(max_sets):
                col = f"set{i+1}"
                value = row.get(col, None)
                set_values[col].append(value)
    
    # Create DataFrame from the lists
    data = {"date": dates}
    data.update(set_values)
    
    return pl.DataFrame(data).with_columns([
        pl.col("^set[0-9]+$").cast(pl.Int64),
        pl.col("date").dt.strftime("%b %-d, %Y")
    ])

# Example usage:
start_date = datetime(2025, 3, 5)  # Start from first Monday of March 2025
de = expand_to_workouts(df, start_date)

# Print with all columns visible
with pl.Config() as cfg:
    cfg.set_tbl_cols(-1)
    cfg.set_tbl_rows(-1)
    print("\nExpanded DataFrame:")
    print(de)

def export_df_to_pdf(df, output_path):
    # Convert inches to points (1 inch = 72 points)
    INCHES_TO_POINTS = 72
    
    # Define page dimensions in inches
    PAGE_WIDTH = 11.0
    PAGE_HEIGHT = 8.5
    MARGIN = 0.1
    CHUNK_PADDING = 0.15 * INCHES_TO_POINTS  # padding between chunks
    
    # Create the PDF document
    doc = SimpleDocTemplate(
        output_path,
        pagesize=(PAGE_WIDTH * INCHES_TO_POINTS, PAGE_HEIGHT * INCHES_TO_POINTS),
        leftMargin=MARGIN * INCHES_TO_POINTS,
        rightMargin=MARGIN * INCHES_TO_POINTS,
        topMargin=MARGIN * INCHES_TO_POINTS,
        bottomMargin=MARGIN * INCHES_TO_POINTS
    )
    
    # Define row height and column width in inches
    ROW_HEIGHT = 0.162 * INCHES_TO_POINTS
    DATE_COL_WIDTH = 0.75 * INCHES_TO_POINTS  # Wider column for dates
    SET_COL_WIDTH = 0.35 * INCHES_TO_POINTS   # Narrower columns for sets
    
    # Preprocess DataFrame: format numbers and replace NaN
    df = df.with_columns([
        # Keep date column as is
        pl.col("date"),
        # Format set columns: replace NaN with empty string and format as integer
        pl.col("^set[0-9]+$").cast(pl.Float64).fill_null("").map_elements(
            lambda x: "" if x == "" else f"{round(float(x))}", return_dtype=pl.String
        )
    ])
    
    # Set fixed number of rows per chunk
    rows_per_chunk = 48
    total_rows = len(df)
    
    # Split dataframe into chunks
    chunks = []
    for i in range(0, total_rows, rows_per_chunk):
        chunk = df.slice(i, min(rows_per_chunk, total_rows - i))
        # Drop columns that are all empty
        chunk = chunk.select([
            col for col in chunk.columns 
            if not chunk[col].cast(pl.String).is_in(['', 'None']).all()
        ])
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
        col_widths = [DATE_COL_WIDTH if i == 0 else SET_COL_WIDTH 
                     for i in range(len(chunk.columns))]
        
        # Create table
        table = Table(
            data, 
            colWidths=col_widths, 
            rowHeights=[ROW_HEIGHT] * len(data),
            repeatRows=1
        )
        
        # Add style to the table
        style = TableStyle([
            # Grid and colors
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            
            # Header row styling (row 0)
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 8),
            
            # Data rows styling (row 1 onwards)
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 7),
            
            # Alignment for all cells
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            
            # Explicit vertical alignment for data rows
            ('VALIGN', (0, 1), (-1, -1), 'TOP'),
            
            # Cell padding
            ('TOPPADDING', (0, 0), (-1, -1), 1),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 1),
            ('LEFTPADDING', (0, 0), (-1, -1), 1),
            ('RIGHTPADDING', (0, 0), (-1, -1), 1),
        ])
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
                spaceBefore=CHUNK_PADDING/2,
                spaceAfter=CHUNK_PADDING/2
            )
            
            # Add style to center the row
            row_style = TableStyle([
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ])
            row.setStyle(row_style)
            
            elements.append(row)
            chunk_tables = []  # Reset for next row
    
    # Build the PDF
    doc.build(elements)

# Usage example:
export_df_to_pdf(de, "pushups_output_new.pdf")

