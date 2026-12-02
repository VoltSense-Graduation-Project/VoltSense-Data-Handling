# %% Imports
import re
from pathlib import Path

import numpy as np
import pandas as pd


# %% Configuration
dataPath = Path("../Data/Aruba/labeled")
outputPath = Path("../MergedActivityDurations")
outputPath.mkdir(parents=True, exist_ok=True)

columns = ["date", "time", "sensor", "value", "rawLabel"]
groups = ["hh", "mn", "rw", "tm"]       # file prefixes to include
maxFiles = None                         # e.g. 3 for a quick test run

maxMinutes = 24 * 60                    # begin/end pairs longer than this are ignored (Away is exempt)
mergeGapsMinutes = [0, 5, 15, 30, 60]   # same-class pieces closer than this are merged into one stretch
breakOnOtherClass = False               # True: a different class in between stops the merge
                                        # (Other is ignored, it is only Enter_Home, meds, etc.)

classNames = ["Sleeping", "Working", "Away", "Kitchen", "Relaxing", "Hygiene", "Other"]

activityGroups = {
    "Sleeping": {"Go_To_Sleep", "Sleep", "Sleep_Out_Of_Bed", "Wake_Up", "Wakeup", "Nap"},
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
        "Single_Enter", "Staff_Enter", "Staff_Leave", "Take_Medicine", "Laundry"
    }
}

toClass = {a: c for c, acts in activityGroups.items() for a in acts}

leaveActivities = {"Leave_Home", "Step_Out", "Single_Leave", "Single_Step_Out"}
enterActivities = {"Enter_Home", "Single_Enter", "Single_Enter_Home"}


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


# %% Load Events (handles rows with more than one label)
def loadEvents(filePath):
    rows = []

    with open(filePath, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]

            if len(parts) < 3:
                continue

            rows.append((parts[0], parts[1], [p for p in parts[4:] if p]))

    df = pd.DataFrame(rows, columns=["date", "time", "labels"])
    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        errors="coerce"
    )

    return df.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")


# %% Build Intervals for One File
def getIntervals(filePath):
    """
    Returns a DataFrame (cls, start, end) in seconds.
      - Away: from Leave/Step_Out to the next Enter (state, not the tiny begin/end pair)
      - everything else: begin -> end pairs, capped at maxMinutes
    """
    df = loadEvents(filePath)

    openStarts = {}
    awayStart = None
    rows = []

    for timestamp, labels in zip(df["timestamp"], df["labels"]):
        seconds = timestamp.timestamp()

        for rawLabel in labels:
            activity, marker = parseRawLabel(rawLabel)

            if activity is None:
                continue

            # Away state
            if marker in (None, "begin"):
                if activity in leaveActivities and awayStart is None:
                    awayStart = seconds
                elif activity in enterActivities and awayStart is not None:
                    rows.append(("Away", awayStart, seconds))
                    awayStart = None

            # begin/end pairs for the other classes
            if marker == "begin":
                openStarts[activity] = seconds

            elif marker == "end" and activity in openStarts:
                start = openStarts.pop(activity)
                cls = toClass.get(activity, "Other")

                if cls == "Away":
                    continue

                if (seconds - start) / 60 <= maxMinutes and seconds >= start:
                    rows.append((cls, start, seconds))

    return pd.DataFrame(rows, columns=["cls", "start", "end"])


# %% Merge Same-Class Pieces
def mergeIntervals(intervals, gapSeconds):
    merged = []

    for cls, group in intervals.groupby("cls"):
        group = group.sort_values("start")
        starts = group["start"].to_numpy()
        ends = group["end"].to_numpy()

        blockers = intervals[(intervals["cls"] != cls) & (intervals["cls"] != "Other")]
        blockStarts = blockers["start"].to_numpy()
        blockEnds = blockers["end"].to_numpy()

        curStart, curEnd = starts[0], ends[0]

        for s, e in zip(starts[1:], ends[1:]):
            gap = s - curEnd
            canMerge = gap <= gapSeconds

            if canMerge and breakOnOtherClass and gap > 0:
                # another class started inside the gap -> do not merge
                if np.any((blockStarts < s) & (blockEnds > curEnd)):
                    canMerge = False

            if canMerge:
                curEnd = max(curEnd, e)
            else:
                merged.append((cls, curEnd - curStart))
                curStart, curEnd = s, e

        merged.append((cls, curEnd - curStart))

    return merged


# %% Run on All Files
files = []
for group in groups:
    files += sorted(dataPath.glob(f"{group}*.csv"))

if maxFiles:
    files = files[:maxFiles]

print(f"Files to process: {len(files)}")

fileIntervals = []

for filePath in files:
    try:
        intervals = getIntervals(filePath)
    except Exception as error:
        print(f"Error in {filePath.name}: {error}")
        continue

    if len(intervals):
        fileIntervals.append(intervals)

print(f"Files with usable intervals: {len(fileIntervals)}")


# %% Summary per Merge Gap
rows = []

for gapMin in mergeGapsMinutes:

    durations = []
    for intervals in fileIntervals:
        durations.extend(mergeIntervals(intervals, gapMin * 60))

    frame = pd.DataFrame(durations, columns=["cls", "seconds"])
    frame["minutes"] = frame["seconds"] / 60

    stats = frame.groupby("cls")["minutes"].agg(
        count="count",
        mean="mean",
        median="median",
        p25=lambda s: s.quantile(0.25),
        p75=lambda s: s.quantile(0.75),
        p90=lambda s: s.quantile(0.90),
        max="max",
    ).round(1).reindex(classNames)

    stats.insert(0, "mergeGapMin", gapMin)
    rows.append(stats.reset_index().rename(columns={"cls": "class"}))

summary = pd.concat(rows, ignore_index=True)
summary.to_csv(outputPath / "merged_class_durations.csv", index=False)

pd.set_option("display.width", 200)

print("\n" + "=" * 70)
print("Median stretch length (minutes) per class, by merge gap")
print("=" * 70)
print(summary.pivot(index="class", columns="mergeGapMin", values="median").reindex(classNames).to_string())

print("\n" + "=" * 70)
print("90th percentile stretch length (minutes)")
print("=" * 70)
print(summary.pivot(index="class", columns="mergeGapMin", values="p90").reindex(classNames).to_string())

print("\n" + "=" * 70)
print("Number of stretches (shows how much merging reduces fragmentation)")
print("=" * 70)
print(summary.pivot(index="class", columns="mergeGapMin", values="count").reindex(classNames).to_string())

print(f"\nFull table saved to {outputPath / 'merged_class_durations.csv'}")