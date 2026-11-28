# %% Imports
import re
from pathlib import Path

import numpy as np
import pandas as pd


# %% Configuration
dataPath = Path("../Data/Aruba/labeled")
outputPath = Path("../WindowGap")
outputPath.mkdir(parents=True, exist_ok=True)

columns = ["date", "time", "sensor", "value", "rawLabel"]

groups = ["hh", "mn", "rw", "tm"]   # file prefixes to include
maxFiles = None                     # e.g. 5 for a quick test run

# Window sizes to try (seconds)
windowSizes = [10, 30, 60, 120, 300]

# Gap handling modes to try: (mode, maxFillMinutes)
#   other -> every gap becomes "Other"            (what processAruba does now)
#   drop  -> gap windows are removed              (paper's paradigm #1)
#   ffill -> gap takes the previous class, but only for up to maxFillMinutes,
#            anything longer becomes "Other"
fillModes = [
    ("other", None),
    ("drop", None),
    ("ffill", 60),
    ("ffill", 180),
]

labelIds = {
    "Other": 0,
    "Sleeping": 1,
    "Working": 2,
    "Away": 3,
    "Kitchen": 4,
    "Relaxing": 5,
    "Hygiene": 6
}
labelNames = list(labelIds.keys())
otherId = labelIds["Other"]
awayId = labelIds["Away"]
nClasses = len(labelIds)

GAP = -1  # code used for "no label" (annotation gap)


# %% Activity Groups (same mapping as processAruba.py)
activityGroups = {
    "Sleeping": {"Go_To_Sleep", "Sleep", "Sleep_Out_Of_Bed", "Wake_Up", "Wakeup"},
    "Working": {"Work", "Work_At_Desk", "Work_At_Table", "Work_On_Computer"},
    "Away": {"Leave_Home", "Step_Out", "Single_Leave", "Single_Step_Out"},
    "Kitchen": {
        "Cook", "Cook_Breakfast", "Cook_Dinner", "Cook_Lunch", "Drink", "Eat",
        "Eat_Breakfast", "Eat_Dinner", "Eat_Lunch", "Put_Groceries_Away",
        "Wash_Breakfast_Dishes", "Wash_Dinner_Dishes", "Wash_Dishes",
        "Wash_Lunch_Dishes"
    },
    "Relaxing": {
        "Entertain_Guests", "Exercise", "Pet_Activity", "Phone", "Read",
        "Relax", "Sew", "Watch_TV"
    },
    "Hygiene": {
        "Bathe", "Bed_Toilet_Transition", "Dress", "Groom",
        "Personal_Hygiene", "Shower", "Toilet"
    },
    "Other": {
        "Enter_Home", "Evening_Meds", "Housekeeping", "Morning_Meds",
        "Single_Enter", "Staff_Enter", "Staff_Leave", "Take_Medicine"
    }
}

labelMap = {
    activity: label
    for label, activities in activityGroups.items()
    for activity in activities
}

leaveActivities = {"Leave_Home", "Step_Out", "Single_Leave", "Single_Step_Out"}
enterActivities = {"Enter_Home", "Single_Enter"}


# %% Parse Raw Labels
def parseRawLabel(rawLabel):
    """'Bathe="begin"' -> ('Bathe', 'begin'),  'Bathe' -> ('Bathe', None)."""
    if pd.isna(rawLabel):
        return None, None

    match = re.match(
        r'^(?P<activity>[A-Za-z_]+?)(?:="(?P<marker>begin|end)")?$',
        str(rawLabel).strip()
    )

    if not match:
        return None, None

    return match.group("activity"), match.group("marker")


# %% Step 1: Event-Level Labels (with real gaps kept as GAP)
def loadEvents(filePath):
    df = pd.read_csv(filePath, header=None, names=columns)

    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        errors="coerce"
    )
    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def buildEventLabels(df):
    """
    One class code per sensor event.
    Same logic as processAruba.py (Away state + begin/end tracking), except:
      - rows with no active activity get GAP (-1) instead of "Other"
      - a plain label (no begin/end) stays active until the next labeled row,
        instead of staying active forever
    """
    parsed = [parseRawLabel(raw) for raw in df["rawLabel"]]

    activeActivities = []
    plainActivity = None
    isAway = False

    codes = np.empty(len(df), dtype=np.int8)

    for i, (activity, marker) in enumerate(parsed):

        if activity is not None:

            # Away state
            if activity in leaveActivities and marker in (None, "begin"):
                isAway = True
            elif activity in enterActivities and marker in (None, "begin"):
                isAway = False

            # Activity tracking
            if marker is None:
                plainActivity = activity
            else:
                plainActivity = None

                if marker == "begin":
                    if activity not in activeActivities:
                        activeActivities.append(activity)

                elif marker == "end":
                    if activity in activeActivities:
                        activeActivities.remove(activity)

        # Current state
        if isAway:
            codes[i] = awayId
        else:
            current = plainActivity or (activeActivities[-1] if activeActivities else None)

            if current is None:
                codes[i] = GAP
            else:
                codes[i] = labelIds[labelMap.get(current, "Other")]

    eventTimes = df["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
    return eventTimes, codes


# %% Step 2: Segment and Gap Statistics (event level)
def getRuns(eventTimes, codes):
    """Contiguous runs of the same code -> (code, durationSeconds)."""
    change = np.flatnonzero(np.diff(codes) != 0) + 1
    starts = np.r_[0, change]

    runStart = eventTimes[starts]
    runEnd = np.r_[eventTimes[starts[1:]], eventTimes[-1]]

    durations = (runEnd - runStart) / 1e9
    return codes[starts], durations


# %% Step 3: Build Fixed Windows
def buildWindows(eventTimes, codes, windowSec):
    """
    Regular time grid. Each window takes the label of the last event at or
    before the window start (i.e. the state that was active at that moment).
    """
    step = int(windowSec) * 10**9
    start = (eventTimes[0] // step) * step

    grid = np.arange(start, eventTimes[-1] + 1, step, dtype=np.int64)

    idx = np.searchsorted(eventTimes, grid, side="right") - 1
    windowCodes = np.where(idx >= 0, codes[np.clip(idx, 0, None)], GAP)

    return windowCodes.astype(np.int8)


# %% Step 4: Gap Handling
def applyGapMode(windowCodes, windowSec, mode, maxFillMinutes):
    """Returns (finalCodes, remainingGapWindows)."""
    s = pd.Series(windowCodes.astype(float))
    s[s < 0] = np.nan

    if mode == "other":
        return s.fillna(otherId).astype(int).to_numpy(), 0

    if mode == "drop":
        return s.dropna().astype(int).to_numpy(), 0

    if mode == "ffill":
        limit = max(1, int(maxFillMinutes * 60 / windowSec))
        s = s.ffill(limit=limit)
        remaining = int(s.isna().sum())
        return s.fillna(otherId).astype(int).to_numpy(), remaining

    raise ValueError(f"Unknown mode: {mode}")


def modeName(mode, maxFillMinutes):
    return mode if maxFillMinutes is None else f"{mode}_{maxFillMinutes}min"


# %% Collect Files
files = []
for group in groups:
    files += sorted(dataPath.glob(f"{group}*.csv"))

if maxFiles:
    files = files[:maxFiles]

print(f"Files to process: {len(files)}")


# %% Run Experiment
records = []          # one row per file x window x mode
segmentRecords = []   # one row per file x window (short-segment stats)
eventCounts = np.zeros(nClasses, dtype=np.int64)
gapMinutes = []       # every gap length in minutes (across all files)

for filePath in files:

    try:
        df = loadEvents(filePath)

        if len(df) < 2:
            print(f"Skipping {filePath.name}: not enough rows")
            continue

        eventTimes, codes = buildEventLabels(df)

    except Exception as error:
        print(f"Error in {filePath.name}: {error}")
        continue

    # Row-based distribution (the "biased" view, gaps counted as Other)
    eventCounts += np.bincount(
        np.where(codes < 0, otherId, codes), minlength=nClasses
    )

    # Run statistics
    runCodes, runSeconds = getRuns(eventTimes, codes)
    gapMinutes.extend((runSeconds[runCodes == GAP] / 60).tolist())

    labeledRuns = runSeconds[runCodes != GAP]

    for windowSec in windowSizes:

        segmentRecords.append({
            "file": filePath.stem,
            "window": windowSec,
            "segments": len(labeledRuns),
            "shorterThanWindow": int((labeledRuns < windowSec).sum()),
        })

        windowCodes = buildWindows(eventTimes, codes, windowSec)
        gapWindows = int((windowCodes == GAP).sum())

        for mode, cap in fillModes:

            final, remaining = applyGapMode(windowCodes, windowSec, mode, cap)
            counts = np.bincount(final, minlength=nClasses)

            record = {
                "file": filePath.stem,
                "window": windowSec,
                "mode": modeName(mode, cap),
                "windowsBefore": len(windowCodes),
                "gapWindows": gapWindows,
                "unfilledGap": remaining,
                "windowsAfter": int(counts.sum()),
            }
            record.update({name: int(counts[i]) for i, name in enumerate(labelNames)})
            records.append(record)

    print(f"Done: {filePath.name} ({len(df)} events)")

results = pd.DataFrame(records)
segments = pd.DataFrame(segmentRecords)

results.to_csv(outputPath / "window_gap_per_file.csv", index=False)


# %% Summary: Row-Based vs Window-Based Distribution
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

print("\n" + "=" * 70)
print("Row-based distribution (current approach, gaps counted as Other)")
print("=" * 70)
print((pd.Series(eventCounts, index=labelNames) / eventCounts.sum() * 100).round(2).to_string())

summary = results.groupby(["window", "mode"], sort=False).sum(numeric_only=True)

classPct = (summary[labelNames].div(summary["windowsAfter"], axis=0) * 100).round(2)
classPct["hours"] = (summary["windowsAfter"] * classPct.index.get_level_values("window") / 3600).round(1)
classPct["gapPct"] = (summary["gapWindows"] / summary["windowsBefore"] * 100).round(2)
classPct["unfilledPct"] = (summary["unfilledGap"] / summary["windowsBefore"] * 100).round(2)

print("\n" + "=" * 70)
print("Window-based class distribution (% of windows), per window size and gap mode")
print("=" * 70)
print(classPct.to_string())

classPct.to_csv(outputPath / "window_gap_summary.csv")


# %% Summary: Short Segments Lost per Window Size
segmentSummary = segments.groupby("window").sum(numeric_only=True)
segmentSummary["pctShorterThanWindow"] = (
    segmentSummary["shorterThanWindow"] / segmentSummary["segments"] * 100
).round(2)

print("\n" + "=" * 70)
print("Labeled segments shorter than the window (at risk of being swallowed)")
print("=" * 70)
print(segmentSummary[["segments", "pctShorterThanWindow"]].to_string())


# %% Summary: Gap Lengths (helps choose the fill cap)
gapSeries = pd.Series(gapMinutes)

print("\n" + "=" * 70)
print("Gap length in minutes (annotation gaps at event level)")
print("=" * 70)

if len(gapSeries):
    print(f"count: {len(gapSeries)}")
    print(gapSeries.describe(percentiles=[0.5, 0.75, 0.9, 0.95, 0.99]).round(2).to_string())
else:
    print("No gaps found.")

gapSeries.to_csv(outputPath / "gap_lengths_minutes.csv", index=False, header=["minutes"])
