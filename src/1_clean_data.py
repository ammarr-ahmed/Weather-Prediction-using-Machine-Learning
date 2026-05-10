# clean_data.py
# PURPOSE: Load raw weather CSV, clean it, filter to recent years,
#          handle missing values, and save for feature engineering.

import pandas as pd

# ── CONFIG ──────────────────────────────────────────────────────────────────
RAW_PATH     = "data/weather.csv"
CLEANED_PATH = "data/weather_cleaned.csv"
FILTER_FROM_YEAR = 2000          # Keep only data from this year onwards
                                 # Change to 2015 if you want more history
# ────────────────────────────────────────────────────────────────────────────


# ── STEP 1: READ RAW CSV ─────────────────────────────────────────────────────
# FIX 1: Added encoding='utf-8' so the degree symbol ° is read correctly.
#         Without this, pandas on many systems loads "°C" as "Â°C",
#         which silently breaks the rename() dict below.
# FIX 2: skiprows=3 is correct for this CSV structure:
#         Row 0 → location metadata headers (latitude, longitude …)
#         Row 1 → location metadata values  (31.52, 74.38 …)
#         Row 2 → blank separator row
#         Row 3 → actual column headers     (time, temperature_2m …)  ← used
#         Row 4+ → hourlys data rows
df = pd.read_csv(RAW_PATH, skiprows=3, encoding="utf-8")

print("📋 Raw columns loaded:")
print(df.columns.tolist())


# ── STEP 2: DROP LOCATION METADATA COLUMNS ──────────────────────────────────
# These appear only in the header area; after skiprows=3 they may still
# show up as unnamed or residual columns depending on CSV export format.
# errors="ignore" safely skips any that aren't present.
df.drop(
    columns=["latitude", "longitude", "elevation",
             "utc_offset_seconds", "timezone",
             "timezone_abbreviation"],
    inplace=True,
    errors="ignore"
)


# ── STEP 3: NORMALIZE COLUMN NAMES (encoding-safe) ──────────────────────────
# FIX 3: Normalize column names BEFORE renaming.
#         If UTF-8 encoding artifacts slipped through (e.g. "Â°C" instead of
#         "°C"), this replacement fixes them so the rename dict works reliably.
df.columns = (
    df.columns
      .str.replace("Â°", "°",  regex=False)   # fix double-encoded degree sign
      .str.replace("\xa0",  " ", regex=False)  # replace non-breaking spaces
      .str.strip()                              # remove leading/trailing spaces
)

# Rename to short, clean names used by all downstream scripts
df.rename(columns={
    "time":                      "time",
    "temperature_2m (°C)":       "temperature",
    "relative_humidity_2m (%)":  "humidity",
    "precipitation (mm)":        "precipitation",
    "surface_pressure (hPa)":    "pressure",
    "cloud_cover (%)":           "cloud_cover",
    "wind_speed_10m (km/h)":     "wind_speed",
    "dew_point_2m (°C)":         "dew_point"
}, inplace=True)

# Verify all expected columns are present after renaming
EXPECTED_COLS = ["time", "temperature", "humidity", "precipitation",
                 "pressure", "cloud_cover", "wind_speed", "dew_point"]
missing_cols = [c for c in EXPECTED_COLS if c not in df.columns]
if missing_cols:
    raise ValueError(
        f"❌ Column rename failed. Missing columns: {missing_cols}\n"
        f"   Actual columns found: {df.columns.tolist()}\n"
        f"   → Check CSV encoding or column name format."
    )

print("\n✅ Columns after rename:")
print(df.columns.tolist())


# ── STEP 4: PARSE & SORT TIME COLUMN ────────────────────────────────────────
# FIX 4: Parse datetime explicitly and sort.
#         Time-series models REQUIRE data to be in chronological order.
#         Unsorted data causes data leakage in train/test splits.
df["time"] = pd.to_datetime(df["time"], errors="coerce")

# Drop rows where time itself couldn't be parsed (corrupted rows)
bad_time_rows = df["time"].isna().sum()
if bad_time_rows > 0:
    print(f"⚠️  Dropped {bad_time_rows} rows with unparseable timestamps.")
df.dropna(subset=["time"], inplace=True)

# Sort chronologically — essential for time-series pipeline
df.sort_values("time", inplace=True)
df.reset_index(drop=True, inplace=True)


# ── STEP 5: FILTER TO RECENT YEARS ONLY ─────────────────────────────────────
# FIX 5: Requirement says "last few years only".
#         Keeping data from year 2000 adds 18+ years of potentially
#         non-representative climate patterns and slows training unnecessarily.
original_len = len(df)
df = df[df["time"].dt.year >= FILTER_FROM_YEAR].copy()
df.reset_index(drop=True, inplace=True)

print(f"\n📅 Date filter applied: keeping {FILTER_FROM_YEAR}–present")
print(f"   Rows before filter : {original_len:,}")
print(f"   Rows after filter  : {len(df):,}")
print(f"   Date range         : {df['time'].min()} → {df['time'].max()}")


# ── STEP 6: REMOVE DUPLICATE TIMESTAMPS ─────────────────────────────────────
# FIX 6: Duplicate hourly rows corrupt lag-feature engineering and model training.
#         Keep the last occurrence (more likely to be a corrected value).
dupes = df.duplicated(subset=["time"]).sum()
if dupes > 0:
    print(f"\n⚠️  Found {dupes} duplicate timestamps — removing (keeping last).")
    df.drop_duplicates(subset=["time"], keep="last", inplace=True)
    df.reset_index(drop=True, inplace=True)


# ── STEP 7: HANDLE MISSING VALUES ───────────────────────────────────────────
# FIX 7: For hourly time-series, simply dropping rows breaks continuity
#         (e.g. a missing 14:00 row creates a false 13:00→15:00 gap).
#         Instead: interpolate numerics linearly, then drop any still-NaN.
print(f"\n🔍 Missing values BEFORE cleaning:")
print(df.isnull().sum())

numeric_cols = df.select_dtypes(include="number").columns.tolist()

# Linear interpolation respects hourly continuity for short gaps
df[numeric_cols] = df[numeric_cols].interpolate(
    method="linear", limit=6, limit_direction="both"
    # limit=6 → fill gaps up to 6 consecutive hours max
    # beyond that, it's better to drop than invent data
)

# Drop any remaining NaNs (e.g. very long gaps at start/end of series)
rows_before = len(df)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)
rows_dropped = rows_before - len(df)

if rows_dropped > 0:
    print(f"⚠️  Dropped {rows_dropped} rows that could not be interpolated.")

print(f"\n✅ Missing values AFTER cleaning:")
print(df.isnull().sum())


# ── STEP 8: SAVE CLEANED FILE ────────────────────────────────────────────────
df.to_csv(CLEANED_PATH, index=False)

# FIX 8: Validate the saved file is readable and correct (sanity check)
validation = pd.read_csv(CLEANED_PATH)
assert list(validation.columns) == EXPECTED_COLS, \
    "❌ Saved file columns do not match expected schema!"
assert len(validation) == len(df), \
    "❌ Saved row count does not match in-memory dataframe!"

print(f"\n✅ Cleaned data saved to: {CLEANED_PATH}")
print(f"   Shape  : {df.shape}")
print(f"   Columns: {df.columns.tolist()}")
print(f"   Date range: {df['time'].min()} → {df['time'].max()}")
print(f"\nPreview:")
print(df.head())