# %% Imports
from pathlib import Path

import numpy as np
import pandas as pd


# %% Configuration
processedPath = Path("../ArubaWindowed")
analysisPath = processedPath / "analysis"

analysisPath.mkdir(parents=True, exist_ok=True)

windowSec = 60                  # must match ArubaProcess.py
mixedThreshold = 0.6            # windows whose main class covers less than this are "mixed"
suspiciousHours = 72            # a single uninterrupted class run longer than this gets flagged

classNames = ["Other", "Sleeping", "Working", "Away", "Kitchen", "Relaxing", "Hygiene"]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hasPlots = True
except ImportError:
    hasPlots = False
    print("matplotlib not found: plots will be skipped")


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# %% Load All Windowed Files
files = sorted(processedPath.glob("*_windowed.csv"))
print(f"Found {len(files)} windowed files")

metaFrames = []
fileRows = []

for filePath in files:

    header = pd.read_csv(filePath, nrows=0).columns.tolist()
    sensorCols = [c for c in header if c.endswith("_state") or c.endswith("_count")]
    metaCols = [c for c in header if c not in sensorCols]

    df = pd.read_csv(filePath, parse_dates=["timestamp"])

    stem = filePath.stem.replace("_windowed", "")
    group = "".join(ch for ch in stem if ch.isalpha())

    # Sensor checks: a sensor that never fires or never changes carries no information
    countCols = [c for c in sensorCols if c.endswith("_count")]
    deadSensors = [c[:-6] for c in countCols if df[c].sum() == 0]

    # Basic sanity checks
    duplicateTimestamps = int(df["timestamp"].duplicated().sum())
    isSorted = bool(df["timestamp"].is_monotonic_increasing)
    nanCells = int(df.isna().sum().sum())

    seqHours = df.groupby("sequenceId").size() * windowSec / 3600

    fileRows.append({
        "file": stem,
        "group": group,
        "rows": len(df),
        "hours": round(len(df) * windowSec / 3600, 1),
        "days": round((df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 86400, 1),
        "sensors": len([c for c in sensorCols if c.endswith("_state")]),
        "deadSensors": len(deadSensors),
        "sequences": int(df["sequenceId"].nunique()),
        "longestSequenceHours": round(seqHours.max(), 1),
        "gapFilledPct": round(df["gapFilled"].mean() * 100, 2),
        "classesPresent": int(df["label"].nunique()),
        "duplicateTimestamps": duplicateTimestamps,
        "sorted": isSorted,
        "nanCells": nanCells,
    })

    meta = df[metaCols].copy()
    meta["file"] = stem
    meta["group"] = group
    metaFrames.append(meta)

data = pd.concat(metaFrames, ignore_index=True)
data["hour"] = data["timestamp"].dt.hour

print(f"Total windows: {len(data):,}  ({len(data) * windowSec / 3600:,.0f} hours)")


# %% 1. File Overview
section("1. File overview")

overview = pd.DataFrame(fileRows)
overview.to_csv(analysisPath / "file_overview.csv", index=False)

print(overview.to_string(index=False))

problems = overview[
    (overview["duplicateTimestamps"] > 0) | (~overview["sorted"]) | (overview["nanCells"] > 0)
]

if len(problems):
    print("\nFiles with duplicate timestamps, unsorted rows, or NaN cells:")
    print(problems[["file", "duplicateTimestamps", "sorted", "nanCells"]].to_string(index=False))
else:
    print("\nSanity checks passed: sorted, no duplicate timestamps, no NaN cells.")

fewClasses = overview[overview["classesPresent"] < 4]

if len(fewClasses):
    print("\nFiles with fewer than 4 classes (weak candidates for training):")
    print(fewClasses[["file", "classesPresent", "hours"]].to_string(index=False))


# %% 2. Class Distribution
section("2. Class distribution (% of windows = % of time)")

classCounts = data["label"].value_counts().reindex(classNames, fill_value=0)

distribution = pd.DataFrame({
    "windows": classCounts,
    "hours": (classCounts * windowSec / 3600).round(1),
    "percent": (classCounts / classCounts.sum() * 100).round(2),
})

byGroup = (
    data.groupby(["group", "label"]).size().unstack(fill_value=0)
    .reindex(columns=classNames, fill_value=0)
)

byGroupPct = byGroup.div(byGroup.sum(axis=1), axis=0).mul(100).round(2)
byGroupPct.columns = [f"{c}_pct" for c in byGroupPct.columns]

print(distribution.to_string())
print("\nBy dataset group (% of windows):")
print(byGroupPct.to_string())

distribution.to_csv(analysisPath / "class_distribution.csv")
byGroupPct.to_csv(analysisPath / "class_distribution_by_group.csv")

nonZero = classCounts[classCounts > 0]
print(f"\nImbalance ratio (largest / smallest class): {nonZero.max() / nonZero.min():.1f}")

# Inverse-frequency class weights, ready to pass to the loss function
weights = (classCounts.sum() / (len(nonZero) * classCounts.replace(0, np.nan))).round(3)
weights.name = "classWeight"
weights.to_csv(analysisPath / "class_weights.csv")

print("\nSuggested class weights (inverse frequency):")
print(weights.to_string())


# %% 3. Train / Val / Test Split
section("3. Split distribution (% of windows per class)")

splitCounts = (
    data.groupby(["split", "label"]).size().unstack(fill_value=0)
    .reindex(index=["train", "val", "test"], columns=classNames, fill_value=0)
)

splitPct = splitCounts.div(splitCounts.sum(axis=1), axis=0).mul(100).round(2)

print(splitPct.to_string())
splitPct.to_csv(analysisPath / "split_distribution.csv")

missingInSplit = splitCounts[splitCounts.eq(0).any(axis=1)]

if len(missingInSplit):
    print("\nWARNING: some classes are missing from a split:")
    print(splitCounts.loc[missingInSplit.index].to_string())

# Per file: classes that appear in train but never in test
filesLosingClass = {name: 0 for name in classNames}

for _, fileData in data.groupby("file"):
    trainClasses = set(fileData.loc[fileData["split"] == "train", "label"])
    testClasses = set(fileData.loc[fileData["split"] == "test", "label"])

    for name in trainClasses - testClasses:
        filesLosingClass[name] += 1

print("\nFiles where a class appears in train but never in test:")
print(pd.Series(filesLosingClass).to_string())


# %% 4. Label Purity
section("4. Label purity (how much of the window the label really covers)")

purity = data.groupby("label")["labelShare"].agg(["mean", "median"]).round(3)
purity["mixedPct"] = (
    data.groupby("label")["labelShare"].apply(lambda s: (s < mixedThreshold).mean() * 100).round(2)
)
purity = purity.reindex(classNames)

print(purity.to_string())
print(f"\nOverall mixed windows (main class < {mixedThreshold:.0%} of the window): "
      f"{(data['labelShare'] < mixedThreshold).mean() * 100:.2f}%")

purity.to_csv(analysisPath / "label_purity.csv")


# %% 5. Run Lengths (how long each class lasts)
section("5. Run lengths per class (minutes)")

data = data.sort_values(["file", "timestamp"]).reset_index(drop=True)

newRun = (
    (data["label"] != data["label"].shift())
    | (data["sequenceId"] != data["sequenceId"].shift())
    | (data["file"] != data["file"].shift())
)

data["runId"] = newRun.cumsum()

runs = data.groupby("runId").agg(label=("label", "first"), windows=("label", "size"))
runs["minutes"] = runs["windows"] * windowSec / 60

runStats = runs.groupby("label")["minutes"].agg(
    runs="count",
    median="median",
    mean="mean",
    p90=lambda s: s.quantile(0.9),
    maxHours=lambda s: s.max() / 60,
).round(1)

runStats["singleWindowPct"] = (
    runs.groupby("label")["windows"].apply(lambda s: (s == 1).mean() * 100).round(1)
)
runStats = runStats.reindex(classNames)

print(runStats.to_string())
runStats.to_csv(analysisPath / "run_lengths.csv")

suspicious = runStats[runStats["maxHours"] > suspiciousHours]

if len(suspicious):
    print(f"\nWARNING: uninterrupted runs longer than {suspiciousHours} h "
          "(missing Enter_Home / end markers?):")
    print(suspicious[["maxHours"]].to_string())

    longRuns = runs[runs["minutes"] > suspiciousHours * 60].copy()
    longRuns["file"] = data.groupby("runId")["file"].first()[longRuns.index]
    print(longRuns[["file", "label", "minutes"]].head(15).to_string())


# %% 6. Transitions Between Classes
section("6. Transition matrix (row = from, column = to, % of changes)")

changes = runs.copy()
changes["next"] = changes["label"].shift(-1)

# only count transitions inside the same sequence
runSequence = data.groupby("runId").agg(file=("file", "first"), sequenceId=("sequenceId", "first"))
sameSequence = (
    (runSequence["file"] == runSequence["file"].shift(-1))
    & (runSequence["sequenceId"] == runSequence["sequenceId"].shift(-1))
)

changes = changes[sameSequence]

transitions = (
    pd.crosstab(changes["label"], changes["next"])
    .reindex(index=classNames, columns=classNames, fill_value=0)
)

transitionPct = transitions.div(transitions.sum(axis=1).replace(0, np.nan), axis=0).mul(100).round(1)

print(transitionPct.to_string())
transitionPct.to_csv(analysisPath / "transition_matrix.csv")


# %% 7. Do the Features Separate the Classes?
section("7. Feature behaviour per class")

featureStats = data.groupby("label").agg(
    meanEvents=("totalEvents", "mean"),
    medianMinutesSinceEvent=("minutesSinceLastEvent", "median"),
    p90MinutesSinceEvent=("minutesSinceLastEvent", lambda s: s.quantile(0.9)),
).round(2).reindex(classNames)

print(featureStats.to_string())
featureStats.to_csv(analysisPath / "feature_by_class.csv")

sleepSince = featureStats.loc["Sleeping", "medianMinutesSinceEvent"]
awaySince = featureStats.loc["Away", "medianMinutesSinceEvent"]

print(f"\nSleeping vs Away (both are quiet): median minutes since last event = "
      f"{sleepSince} vs {awaySince}.")
print("If these are close, the model will rely on time of day and door sensors to separate them.")


# %% 8. Class by Hour of Day
section("8. Class share by hour of day (% of windows in that hour)")

hourly = (
    data.groupby(["hour", "label"]).size().unstack(fill_value=0)
    .reindex(columns=classNames, fill_value=0)
)

hourlyPct = hourly.div(hourly.sum(axis=1), axis=0).mul(100).round(1)

print(hourlyPct.to_string())
hourlyPct.to_csv(analysisPath / "class_by_hour.csv")


# %% Plots
if hasPlots:

    # Class distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    distribution["percent"].plot(kind="bar", ax=ax)
    ax.set_ylabel("% of windows")
    ax.set_title("Class distribution")
    plt.tight_layout()
    fig.savefig(analysisPath / "class_distribution.png", dpi=120)
    plt.close(fig)

    # Class by hour of day
    fig, ax = plt.subplots(figsize=(9, 4))
    image = ax.imshow(hourlyPct.T.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels(range(0, 24, 2))
    ax.set_yticks(range(len(classNames)))
    ax.set_yticklabels(classNames)
    ax.set_xlabel("Hour of day")
    ax.set_title("Class share by hour (%)")
    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    fig.savefig(analysisPath / "class_by_hour.png", dpi=120)
    plt.close(fig)

    # Transition matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(transitionPct.fillna(0).to_numpy(), cmap="Blues")
    ax.set_xticks(range(len(classNames)))
    ax.set_xticklabels(classNames, rotation=45, ha="right")
    ax.set_yticks(range(len(classNames)))
    ax.set_yticklabels(classNames)
    ax.set_xlabel("To")
    ax.set_ylabel("From")
    ax.set_title("Transitions between classes (%)")
    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    fig.savefig(analysisPath / "transition_matrix.png", dpi=120)
    plt.close(fig)

    print(f"\nPlots saved in {analysisPath}")

print(f"CSV reports saved in {analysisPath}")
