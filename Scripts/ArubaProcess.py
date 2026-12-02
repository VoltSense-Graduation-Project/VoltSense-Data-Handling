# %% Imports
import re
from pathlib import Path

import numpy as np
import pandas as pd


# %% Configuration
dataPath = Path("../Data/Aruba/labeled")
outputPath = Path("../ArubaWindowed")

outputPath.mkdir(parents=True, exist_ok=True)

groups = ["hh", "mn", "rw", "tm"]      # file prefixes to process
maxFiles = None                        # e.g. 3 for a quick test run

windowSec = 60                         # window length in seconds
minCoverage = 0.5                      # drop edge windows covered less than this by events
maxSinceEventMinutes = 1440            # cap for minutesSinceLastEvent

trainFrac = 0.70                       # chronological split per file
valFrac = 0.15                         # (the rest is test)

labelIds = {
    "Other": 0,
    "Sleeping": 1,
    "Working": 2,
    "Away": 3,
    "Kitchen": 4,
    "Relaxing": 5,
    "Hygiene": 6
}

# Gap fill caps (minutes). An unlabeled gap takes the class that came right before it,
# but only for this long. After that the gap windows are dropped.
# Away itself has NO length limit: it is a state that lasts from Leave_Home until Enter_Home,
# however many days that is. This cap only applies to unlabeled time right AFTER an Away
# window, which is the person already being back home, so it must stay small.
gapCapMinutes = {
    "Away": 5,
    "Sleeping": 90,
    "Kitchen": 30,
    "Working": 50,
    "Relaxing": 70,
    "Hygiene": 20,
    "Other": 5,
}

idToLabel = {i: name for name, i in labelIds.items()}
nClasses = len(labelIds)
awayId = labelIds["Away"]

# Cap per class id, in windows (None = unlimited)
capWindows = {
    labelIds[name]: (None if minutes is None else max(1, int(minutes * 60 / windowSec)))
    for name, minutes in gapCapMinutes.items()
}

GAP = -1                               # code for "no label" at event level

# Sensor values that are binary (everything else numeric is treated as a continuous sensor)
binaryMap = {
    "ON": 1, "OPEN": 1, "PRESENT": 1,
    "OFF": 0, "CLOSE": 0, "CLOSED": 0, "ABSENT": 0
}


# %% Activity Groups
activityGroups = {

    "Sleeping": {
        "Go_To_Sleep", "Sleep", "Sleep_Out_Of_Bed", "Wake_Up", "Wakeup"
    },

    "Working": {
        "Work", "Work_At_Desk", "Work_At_Table", "Work_On_Computer"
    },

    "Away": {
        "Leave_Home", "Step_Out", "Single_Leave", "Single_Step_Out"
    },

    "Kitchen": {
        "Cook", "Cook_Breakfast", "Cook_Dinner", "Cook_Lunch",
        "Drink", "Eat", "Eat_Breakfast", "Eat_Dinner", "Eat_Lunch",
        "Put_Groceries_Away",
        "Wash_Breakfast_Dishes", "Wash_Dinner_Dishes",
        "Wash_Dishes", "Wash_Lunch_Dishes"
    },

    "Relaxing": {
        "Entertain_Guests", "Exercise", "Pet_Activity", "Phone",
        "Read", "Relax", "Sew", "Watch_TV"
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

unknownActivities = set()   # raw activities missing from the mapping (reported at the end)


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


# %% Step 1: Load Events (handles rows with more than one label)
def loadEvents(filePath):
    """
    A row is: date, time, sensor, value, label1, label2, ...
    Some rows carry two labels (e.g. one activity ends while another begins),
    which breaks pd.read_csv with 5 columns, so the file is read line by line.
    """

    rows = []

    with open(filePath, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]

            if len(parts) < 3:
                continue

            value = parts[3] if len(parts) > 3 else None
            labels = [p for p in parts[4:] if p]

            rows.append((parts[0], parts[1], parts[2], value, labels))

    df = pd.DataFrame(rows, columns=["date", "time", "sensor", "value", "labels"])

    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        errors="coerce"
    )

    df = df.dropna(subset=["timestamp"])
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)

    return df


# %% Step 2: Event-Level Labels (gaps stay as GAP)
def buildEventLabels(df):
    """
    One class code per sensor event.
    Priority: Away state -> active activity -> GAP.
    A plain label (no begin/end) stays active until the next labeled row.
    A row can hold several labels; all of them are applied in order.
    """

    activeActivities = []
    plainActivity = None
    isAway = False

    codes = np.empty(len(df), dtype=np.int8)

    for i, labels in enumerate(df["labels"]):

        for rawLabel in labels:

            activity, marker = parseRawLabel(rawLabel)

            if activity is None:
                continue

            # Away state
            if activity in leaveActivities and marker in (None, "begin"):
                isAway = True

            elif activity in enterActivities and marker in (None, "begin"):
                isAway = False

            # Active activities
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

            if activity not in labelMap:
                unknownActivities.add(activity)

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


# %% Step 3: Time Spent per Class in Each Window
def getWindowDurations(relSec, codes, nWindows):
    """
    Returns an (nWindows, nClasses + 1) array: seconds each class (last column = gap)
    was active inside each window. Every event keeps its label until the next event.
    """

    classIdx = np.where(codes < 0, nClasses, codes).astype(int)

    durations = np.diff(relSec, append=relSec[-1])          # last event lasts 0 s
    edges = np.arange(nWindows + 1) * float(windowSec)

    perClass = np.zeros((nWindows, nClasses + 1))

    for k in range(nClasses + 1):

        # cumulative time spent in class k up to each event
        cumulative = np.r_[0.0, np.cumsum(durations * (classIdx == k))[:-1]]

        # exact value at window edges (the function is piecewise linear)
        perClass[:, k] = np.diff(np.interp(edges, relSec, cumulative))

    return perClass


# %% Step 4: Gap Filling with Per-Class Caps
def fillGaps(labelValues, edgeWindow):
    """
    labelValues: float array, NaN where a window has no label.
    A gap window takes the class of the last labeled window, as long as the gap
    so far is within that class's cap. Edge windows are never filled.
    Returns the filled array (NaN = still unlabeled -> dropped).
    """

    final = np.full(len(labelValues), np.nan)

    lastClass = None
    sinceLast = 0

    for i, value in enumerate(labelValues):

        if not np.isnan(value):
            final[i] = value
            lastClass = int(value)
            sinceLast = 0
            continue

        sinceLast += 1

        if edgeWindow[i] or lastClass is None:
            continue

        limit = capWindows[lastClass]

        if limit is None or sinceLast <= limit:
            final[i] = lastClass

    return final


# %% Step 5: Window Features
def buildFeatures(df, start, nWindows):
    """
    Per sensor:   <sensor>_state  last known value at the end of the window
                  <sensor>_count  number of events inside the window (binary sensors only)
    Global:       totalEvents, minutesSinceLastEvent
    """

    ev = df[["timestamp", "sensor", "value"]].dropna(subset=["sensor"]).copy()
    ev["sensor"] = ev["sensor"].astype(str).str.strip()

    mapped = ev["value"].astype(str).str.strip().str.upper().map(binaryMap)
    numeric = pd.to_numeric(ev["value"], errors="coerce")

    ev["val"] = mapped.fillna(numeric)
    ev["isBinaryValue"] = mapped.notna()

    ev = ev.dropna(subset=["val"])

    # A sensor is binary if most of its values are ON/OFF-style
    binaryShare = ev.groupby("sensor")["isBinaryValue"].mean()
    binarySensors = set(binaryShare[binaryShare > 0.5].index)

    ev["rel"] = (
        ev["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64") - start
    ) / 1e9

    ev["w"] = np.clip((ev["rel"] // windowSec).astype(int), 0, nWindows - 1)

    windowIndex = range(nWindows)

    # Event counts per window and sensor
    counts = ev.groupby(["w", "sensor"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=windowIndex, fill_value=0)

    # Last value per window and sensor, carried forward through silent windows
    states = ev.groupby(["w", "sensor"])["val"].last().unstack()
    states = states.reindex(index=windowIndex).ffill()

    numericCols = [c for c in states.columns if c not in binarySensors]
    binaryCols = sorted(c for c in states.columns if c in binarySensors)

    if numericCols:
        states[numericCols] = states[numericCols].bfill()

    states = states.fillna(0)

    # Time since the last binary-sensor event (window end - last event)
    binaryEvents = ev[ev["sensor"].isin(binarySensors)]

    lastEvent = binaryEvents.groupby("w")["rel"].max()
    lastEvent = lastEvent.reindex(windowIndex).ffill()

    windowEnd = (np.arange(nWindows) + 1) * float(windowSec)
    minutesSince = ((windowEnd - lastEvent.to_numpy()) / 60).clip(0, maxSinceEventMinutes)

    parts = [
        states[sorted(states.columns)].add_suffix("_state"),
        counts[binaryCols].add_suffix("_count").astype("int16")
    ]

    features = pd.concat(parts, axis=1)

    stateCols = [f"{c}_state" for c in binaryCols]
    features[stateCols] = features[stateCols].astype("int8")

    features.insert(0, "minutesSinceLastEvent", np.nan_to_num(minutesSince, nan=maxSinceEventMinutes))
    features.insert(0, "totalEvents", counts[binaryCols].sum(axis=1).astype("int16").to_numpy())

    return features


# %% Step 6: Process One File
def processFile(filePath):

    df = loadEvents(filePath)

    if len(df) < 2:
        return None, {"file": filePath.stem, "note": "not enough rows"}

    eventTimes, codes = buildEventLabels(df)

    if (codes >= 0).sum() == 0:
        return None, {"file": filePath.stem, "events": len(df), "note": "no labels in file"}

    # Window grid
    step = windowSec * 10**9
    start = (eventTimes[0] // step) * step

    relSec = (eventTimes - start) / 1e9
    nWindows = int(relSec[-1] // windowSec) + 1

    # Label = class that covers most of the window
    perClass = getWindowDurations(relSec, codes, nWindows)

    covered = perClass.sum(axis=1)
    majority = perClass.argmax(axis=1)
    labelShare = perClass.max(axis=1) / np.where(covered > 0, covered, 1)

    edgeWindow = covered < minCoverage * windowSec     # partial first/last windows

    labelValues = np.where(majority == nClasses, np.nan, majority).astype(float)
    labelValues[edgeWindow] = np.nan

    # Gap handling: per-class caps, longer gaps are dropped
    wasGap = np.isnan(labelValues) & ~edgeWindow

    final = fillGaps(labelValues, edgeWindow)

    gapFilled = wasGap & ~np.isnan(final)
    gapDropped = wasGap & np.isnan(final)
    keep = ~np.isnan(final)

    # Features
    features = buildFeatures(df, start, nWindows)

    startTimes = pd.to_datetime(start, unit="ns") + pd.to_timedelta(
        np.arange(nWindows) * windowSec, unit="s"
    )

    hour = startTimes.hour + startTimes.minute / 60
    dayOfWeek = startTimes.dayofweek

    out = pd.DataFrame({
        "timestamp": startTimes,
        "labelId": final,
        "labelShare": labelShare.round(3),
        "gapFilled": gapFilled.astype(int),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dayOfWeek / 7),
        "dow_cos": np.cos(2 * np.pi * dayOfWeek / 7),
    })

    out = pd.concat([out, features], axis=1)
    out = out[keep].reset_index(drop=True)

    out["labelId"] = out["labelId"].astype(int)
    out.insert(1, "label", out["labelId"].map(idToLabel))

    # Sequence id: increases every time dropped windows leave a hole in the timeline
    keptIndex = np.flatnonzero(keep)
    out.insert(5, "sequenceId", np.r_[0, np.cumsum(np.diff(keptIndex) > 1)].astype(int))

    # Chronological split inside the file
    n = len(out)
    nTrain = int(n * trainFrac)
    nVal = int(n * valFrac)

    position = np.arange(n)
    out.insert(6, "split", np.where(
        position < nTrain, "train",
        np.where(position < nTrain + nVal, "val", "test")
    ))

    info = {
        "file": filePath.stem,
        "events": len(df),
        "multiLabelRows": int((df["labels"].str.len() > 1).sum()),
        "sensors": int(sum(c.endswith("_state") for c in out.columns)),
        "windowsTotal": nWindows,
        "edgeDropped": int(edgeWindow.sum()),
        "gapWindows": int(wasGap.sum()),
        "gapFilled": int(gapFilled.sum()),
        "gapDropped": int(gapDropped.sum()),
        "windowsKept": n,
        "sequences": int(out["sequenceId"].nunique()),
        "hoursKept": round(n * windowSec / 3600, 1),
        "note": ""
    }

    return out, info


# %% Process All Files
files = []

for group in groups:
    files += sorted(dataPath.glob(f"{group}*.csv"))

if maxFiles:
    files = files[:maxFiles]

print(f"Files to process: {len(files)}")
print(f"Window: {windowSec}s | gap fill caps (min): {gapCapMinutes}\n")

summary = []

for filePath in files:

    try:
        out, info = processFile(filePath)

    except Exception as error:
        print(f"Error in {filePath.name}: {error}")
        summary.append({"file": filePath.stem, "note": f"error: {error}"})
        continue

    summary.append(info)

    if out is None:
        print(f"Skipped {filePath.name}: {info['note']}")
        continue

    savePath = outputPath / f"{filePath.stem}_windowed.csv"
    out.to_csv(savePath, index=False, float_format="%.5g")

    print(
        f"Saved {savePath.name}: {info['windowsKept']} windows, "
        f"{info['sensors']} sensors, {info['sequences']} sequences, "
        f"filled {info['gapFilled']}, dropped {info['gapDropped']}"
    )


# %% Processing Summary
summaryDf = pd.DataFrame(summary)
summaryDf.to_csv(outputPath / "processing_summary.csv", index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

print("\n" + "=" * 70)
print("Processing summary")
print("=" * 70)
print(summaryDf.to_string(index=False))

failed = summaryDf[summaryDf["note"].astype(str).str.startswith("error")]
print(f"\nFiles that failed: {len(failed)}")

if unknownActivities:
    print(f"\nActivities not in the mapping (treated as Other): {sorted(unknownActivities)}")
else:
    print("\nAll raw activities were found in the mapping.")