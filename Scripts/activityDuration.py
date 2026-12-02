# %% Imports
import re
from pathlib import Path

import pandas as pd


# %% Configuration
dataPath = Path("../Data/Aruba/labeled")
outputPath = Path("../ActivityDurations")
outputPath.mkdir(parents=True, exist_ok=True)

columns = ["date", "time", "sensor", "value", "rawLabel"]
groups = ["hh", "mn", "rw", "tm"]      # file prefixes to include
maxFiles = None                        # e.g. 3 for a quick test run
maxMinutes = 24 * 60                   # pairs longer than this are flagged as suspicious

# Same mapping as ArubaProcess.py (used for the per-class summary)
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

toClass = {a: c for c, acts in activityGroups.items() for a in acts}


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


# %% Load events (handles rows with more than one label)
def loadEvents(filePath):
    """
    Some rows have 6+ fields: date, time, sensor, value, label1, label2...
    pd.read_csv with 5 columns crashes on them, so the file is read line by line.
    """
    rows = []
    multiLabelExample = None

    with open(filePath, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]

            if len(parts) < 3:
                continue

            labels = [p for p in parts[4:] if p]

            if len(labels) > 1 and multiLabelExample is None:
                multiLabelExample = line.strip()

            rows.append((parts[0], parts[1], labels))

    df = pd.DataFrame(rows, columns=["date", "time", "labels"])
    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        errors="coerce"
    )
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable")

    return df, multiLabelExample


# %% Pair begin/end per file
def getDurations(filePath):
    df, multiLabelExample = loadEvents(filePath)

    openStarts = {}     # activity -> begin timestamp
    pairs = []
    stats = {"endWithoutBegin": 0, "beginRepeated": 0, "unclosed": 0,
             "multiLabelRows": int((df["labels"].str.len() > 1).sum())}

    for timestamp, labels in zip(df["timestamp"], df["labels"]):
        for rawLabel in labels:
            activity, marker = parseRawLabel(rawLabel)

            if activity is None or marker is None:
                continue    # plain labels have no begin/end, skipped here

            if marker == "begin":
                if activity in openStarts:
                    stats["beginRepeated"] += 1     # new begin replaces the old one
                openStarts[activity] = timestamp

            else:
                if activity not in openStarts:
                    stats["endWithoutBegin"] += 1
                    continue

                start = openStarts.pop(activity)
                minutes = (timestamp - start).total_seconds() / 60

                pairs.append({
                    "file": filePath.stem,
                    "activity": activity,
                    "start": start,
                    "minutes": minutes,
                })

    stats["unclosed"] = len(openStarts)

    if multiLabelExample:
        print(f"  {filePath.name}: multi-label row example -> {multiLabelExample}")

    return pairs, stats


# %% Run on all files
files = []
for group in groups:
    files += sorted(dataPath.glob(f"{group}*.csv"))

if maxFiles:
    files = files[:maxFiles]

print(f"Files to process: {len(files)}")

allPairs = []
problemRows = []

for filePath in files:
    try:
        pairs, stats = getDurations(filePath)
    except Exception as error:
        print(f"Error in {filePath.name}: {error}")
        continue

    allPairs.extend(pairs)
    problemRows.append({"file": filePath.stem, "pairs": len(pairs), **stats})

pairsDf = pd.DataFrame(allPairs)
pairsDf["class"] = pairsDf["activity"].map(toClass).fillna("Other")
pairsDf.to_csv(outputPath / "all_pairs.csv", index=False)


# %% Summary per activity
pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 200)

clean = pairsDf[pairsDf["minutes"] <= maxMinutes]


def summarize(frame, key):
    return frame.groupby(key)["minutes"].agg(
        count="count",
        mean="mean",
        median="median",
        p25=lambda s: s.quantile(0.25),
        p75=lambda s: s.quantile(0.75),
        p90=lambda s: s.quantile(0.90),
        max="max",
    ).round(1).sort_values("median", ascending=False)


perActivity = summarize(clean, "activity")
perClass = summarize(clean, "class")

print("\n" + "=" * 70)
print(f"Duration per activity in minutes (pairs <= {maxMinutes // 60} h)")
print("=" * 70)
print(perActivity.to_string())

print("\n" + "=" * 70)
print("Duration per class in minutes")
print("=" * 70)
print(perClass.to_string())

perActivity.to_csv(outputPath / "duration_per_activity.csv")
perClass.to_csv(outputPath / "duration_per_class.csv")


# %% Problems worth knowing about
tooLong = pairsDf[pairsDf["minutes"] > maxMinutes]
print(f"\nPairs longer than {maxMinutes // 60} h (excluded above): {len(tooLong)}")
if len(tooLong):
    print(tooLong.groupby("activity").size().to_string())

negative = pairsDf[pairsDf["minutes"] < 0]
print(f"Negative durations: {len(negative)}")

problems = pd.DataFrame(problemRows)
problems.to_csv(outputPath / "pairing_problems.csv", index=False)

print("\nPairing problems (totals across files):")
print(problems[["pairs", "endWithoutBegin", "beginRepeated", "unclosed", "multiLabelRows"]].sum().to_string())

print(f"\nReports saved in {outputPath}")