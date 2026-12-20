# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd


# %% Configuration
dataPath = Path("../ArubaWindowed")
outputPath = Path("../ArubaAudit")

outputPath.mkdir(parents=True, exist_ok=True)

minRows = 100   # files with fewer windows are reported and skipped

labelNames = {
    0: "Other",
    1: "Sleeping",
    2: "Working",
    3: "Away",
    4: "Kitchen",
    5: "Relaxing",
    6: "Hygiene"
}

shareBins = [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]

shareLabels = [
    "<50%",
    "50-60%",
    "60-70%",
    "70-80%",
    "80-90%",
    "90-100%"
]


# %% Load Processed Files
files = sorted(dataPath.glob("*_windowed.csv"))

print(f"Files found: {len(files)}")

if not files:
    raise FileNotFoundError(f"No windowed CSV files found in {dataPath}")


# %% Collect Reports
classRows = []
shareRows = []
splitRows = []
sequenceRows = []
fileRows = []
skippedRows = []

for filePath in files:

    df = pd.read_csv(filePath)

    fileName = filePath.stem.replace("_windowed", "")

    # Guard: tiny files mean the processing step failed for this file
    if len(df) < minRows:
        print(f"WARNING {fileName}: only {len(df)} rows, skipping")
        skippedRows.append({
            "file": fileName,
            "rows": len(df),
            "columns": len(df.columns)
        })
        continue

    print(f"\nAuditing {fileName}...")

    fileRows.append({
        "file": fileName,
        "rows": len(df),
        "columns": len(df.columns),
        "classes": df["labelId"].nunique(),
        "gapFilledRows": int(df["gapFilled"].sum()),
        "gapFilledPct": round(df["gapFilled"].mean() * 100, 2)
    })

    # Class distribution
    for labelId, labelName in labelNames.items():

        classDf = df[df["labelId"] == labelId]

        if classDf.empty:
            continue

        classRows.append({
            "file": fileName,
            "label": labelName,
            "count": len(classDf),
            "percentage": round(len(classDf) / len(df) * 100, 2),
            "gapFilled": int(classDf["gapFilled"].sum()),
            "gapFilledPct": round(
                classDf["gapFilled"].mean() * 100, 2
            )
        })

    # Label share distribution (exclude gap-filled windows)
    originalLabels = df[df["gapFilled"] == 0].copy()

    originalLabels["shareBin"] = pd.cut(
        originalLabels["labelShare"],
        bins=shareBins,
        labels=shareLabels,
        include_lowest=True
    )

    for shareBin, count in originalLabels["shareBin"].value_counts(
        sort=False
    ).items():

        shareRows.append({
            "file": fileName,
            "shareRange": str(shareBin),
            "count": int(count),
            "percentage": round(
                count / max(len(originalLabels), 1) * 100, 2
            )
        })

    # Split distribution
    for splitName in ["train", "val", "test"]:

        splitDf = df[df["split"] == splitName]

        for labelId, labelName in labelNames.items():

            count = int((splitDf["labelId"] == labelId).sum())

            splitRows.append({
                "file": fileName,
                "split": splitName,
                "label": labelName,
                "count": count,
                "percentage": round(
                    count / max(len(splitDf), 1) * 100, 2
                )
            })

    # Sequence lengths
    sequenceLengths = df.groupby("sequenceId").size()

    sequenceRows.append({
        "file": fileName,
        "sequenceCount": len(sequenceLengths),
        "shortestSequence": int(sequenceLengths.min()),
        "medianSequence": float(sequenceLengths.median()),
        "longestSequence": int(sequenceLengths.max()),
        "meanSequence": round(sequenceLengths.mean(), 2)
    })


# %% Create Reports
fileReport = pd.DataFrame(fileRows)
classReport = pd.DataFrame(classRows)
shareReport = pd.DataFrame(shareRows)
splitReport = pd.DataFrame(splitRows)
sequenceReport = pd.DataFrame(sequenceRows)
skippedReport = pd.DataFrame(skippedRows)


# %% Save Reports
fileReport.to_csv(outputPath / "fileOverview.csv", index=False)
classReport.to_csv(outputPath / "classDistribution.csv", index=False)
shareReport.to_csv(outputPath / "labelShareDistribution.csv", index=False)
splitReport.to_csv(outputPath / "splitDistribution.csv", index=False)
sequenceReport.to_csv(outputPath / "sequenceOverview.csv", index=False)
skippedReport.to_csv(outputPath / "skippedFiles.csv", index=False)


# %% Display Results
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n" + "=" * 80)
print("FILE OVERVIEW")
print("=" * 80)
print(fileReport.to_string(index=False))

print("\n" + "=" * 80)
print(f"SKIPPED FILES (fewer than {minRows} rows)")
print("=" * 80)
print(skippedReport.to_string(index=False) if len(skippedReport) else "None")

print("\n" + "=" * 80)
print("CLASS DISTRIBUTION")
print("=" * 80)
print(classReport.to_string(index=False))

print("\n" + "=" * 80)
print("LABEL SHARE DISTRIBUTION")
print("=" * 80)
print(shareReport.to_string(index=False))

print("\n" + "=" * 80)
print("TRAIN / VALIDATION / TEST DISTRIBUTION")
print("=" * 80)
print(splitReport.to_string(index=False))

print("\n" + "=" * 80)
print("SEQUENCE OVERVIEW")
print("=" * 80)
print(sequenceReport.to_string(index=False))

print(f"\nReports saved to: {outputPath.resolve()}")
