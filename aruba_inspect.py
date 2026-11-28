# %% Imports
import re
from pathlib import Path
from pprint import pprint

import pandas as pd


# %% Configuration
# NOTE: processAruba.py must use the same INSPECT_DIR and COLUMNS.
dataPath = Path("../Data/Aruba/labeled")
INSPECT_DIR = Path("../ArubaInspected")          # <- processAruba.py reads from here
INSPECT_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = ["date", "time", "sensor", "value", "rawLabel"]

# A plain (un-flagged) label is propagated onto the following empty rows,
# but never for longer than this, and never past the next non-empty label.
MAX_FILL = pd.Timedelta(minutes=60)

FLAG_PATTERN = r'="(?:begin|end)"$'


# %% Helpers
def readRawCsv(filePath):
    """
    Robust reader for the CASAS files.
    Rows have 4 fields (no label) or 5 fields (with label), which makes
    pd.read_csv raise ParserError. Parse by hand and pad to 5 columns.
    Returns (dataframe, number_of_unusable_rows).
    """
    rows, badRows = [], 0

    with open(filePath, "r", encoding="utf-8", errors="replace") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            parts = [p.strip() for p in line.split(",")]

            if len(parts) < 4:
                badRows += 1
                continue

            label = ",".join(parts[4:]) if len(parts) > 4 else ""
            rows.append(parts[:4] + [label if label else None])

    return pd.DataFrame(rows, columns=COLUMNS), badRows


def parseTimestamps(df):
    """CASAS mixes '12:00:00' and '12:00:00.123456', so infer per row."""
    text = df["date"].astype(str) + " " + df["time"].astype(str)
    try:
        return pd.to_datetime(text, format="mixed", errors="coerce")
    except ValueError:  # pandas < 2.0 has no format="mixed"
        return pd.to_datetime(text, errors="coerce")


def isPlainLabel(series):
    """True where the label exists and has NO begin/end flag."""
    s = series.astype("string")
    result = s.notna() & ~s.str.contains(FLAG_PATTERN, regex=True, na=False)
    return result.fillna(False).astype(bool)


def fillPlainLabels(df, maxFill=MAX_FILL):
    """
    Copy a plain label into the following empty rows until:
      * the next non-empty label (of any kind) appears, or
      * maxFill has elapsed since the plain label.
    Labels with begin/end flags are left untouched.
    """
    original = df["rawLabel"]

    lastLabel = original.ffill()
    lastTime = df["timestamp"].where(original.notna()).ffill()
    elapsed = df["timestamp"] - lastTime

    propagate = original.isna() & isPlainLabel(lastLabel) & (elapsed <= maxFill)

    filled = original.copy()
    filled[propagate] = lastLabel[propagate]
    return filled


def getLabelDistribution(df, labelCol="rawLabel", collapseMarkers=False):
    """Count and percentage per label for one dataframe."""
    labels = df[labelCol].fillna("No_Label").astype(str)

    if collapseMarkers:
        labels = labels.str.replace(r'="(begin|end)"$', "", regex=True)

    counts = labels.value_counts()
    return pd.DataFrame({
        "count": counts,
        "percentage": (counts / len(labels) * 100).round(2),
    })


# %% Load and Inspect CSV Files
dataFrames = {}

for filePath in sorted(dataPath.glob("*.csv")):
    fileName = filePath.stem

    df, badRows = readRawCsv(filePath)

    df["timestamp"] = parseTimestamps(df)
    badTimestamps = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])

    # Stable sort keeps same-timestamp rows (e.g. begin/end) in file order
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)

    dataFrames[fileName] = df

    print(f"\n{'=' * 50}")
    print(f"Dataset: {fileName}")
    print(f"Shape: {df.shape}")
    print(f"Unusable rows skipped: {badRows} | bad timestamps dropped: {badTimestamps}")
    print(f"{'=' * 50}")


# %% Label Distribution Per File
baseDistributions = {}

for fileName, df in dataFrames.items():
    print(f"\n{'=' * 60}")
    print(f"Label Distribution - {fileName}  (rows: {len(df)})")
    print(f"{'=' * 60}")

    if df["rawLabel"].notna().sum() == 0:
        print("No labels in this file (e.g. mv001). Skipping distribution.")
        continue

    rawDist = getLabelDistribution(df)
    baseDist = getLabelDistribution(df, collapseMarkers=True)
    baseDistributions[fileName] = baseDist

    print("\n-- Base activities (begin/end merged) --")
    print(baseDist.to_string())

    print("\n-- Raw labels --")
    print(rawDist.to_string())

    rawDist.to_csv(INSPECT_DIR / f"{fileName}_label_distribution_raw.csv")
    baseDist.to_csv(INSPECT_DIR / f"{fileName}_label_distribution_base.csv")


# %% Combined Summary Across All Files
# NOTE: these are ROW counts of label markers (each activity instance appears
# on its begin and end rows), not time spent. Use processAruba.py output for
# the real per-class distribution.
summary = pd.DataFrame({
    fileName: dist["percentage"] for fileName, dist in baseDistributions.items()
}).fillna(0).round(2)

summary["mean_pct"] = summary.mean(axis=1).round(2)
summary = summary.sort_values("mean_pct", ascending=False)

pprint(summary.head(20))
summary.to_csv(INSPECT_DIR / "label_distribution_summary.csv")


# %% Find Labels Without begin/end Flag
plainLabelsPerFile = {}

for fileName, df in dataFrames.items():
    plainLabels = sorted(df.loc[isPlainLabel(df["rawLabel"]), "rawLabel"].unique())
    plainLabelsPerFile[fileName] = plainLabels

    print(f"\n{fileName}: {len(plainLabels)} labels without begin/end flag")
    pprint(plainLabels)


# %% Fill Plain Labels and Save (consumed by processAruba.py)
# Output columns: date,time,sensor,value,rawLabel,filledLabel,timestamp  (with header)
for fileName, df in dataFrames.items():
    df = df.copy()
    df["filledLabel"] = fillPlainLabels(df)

    addedRows = df["filledLabel"].notna().sum() - df["rawLabel"].notna().sum()
    print(f"{fileName}: filled {addedRows} rows "
          f"(labeled rows {df['rawLabel'].notna().sum()} -> {df['filledLabel'].notna().sum()})")

    df[COLUMNS + ["filledLabel", "timestamp"]].to_csv(
        INSPECT_DIR / f"{fileName}_filled.csv", index=False
    )

print(f"\nSaved filled files to: {INSPECT_DIR.resolve()}")
