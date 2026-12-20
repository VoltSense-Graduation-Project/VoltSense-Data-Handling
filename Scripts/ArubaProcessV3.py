# %% Imports
import re
from pathlib import Path

import numpy as np
import pandas as pd


# %% Configuration
dataPath = Path("../Data/Aruba/labeled")
outputPath = Path("../ArubaWindowed")

outputPath.mkdir(parents=True, exist_ok=True)

columns = ["date", "time", "sensor", "value", "rawLabel"]

groups = ["hh", "mn", "rw", "tm"]      # file prefixes to process
maxFiles = None                        # e.g. 3 for a quick test run

windowSec = 60                         # window length in seconds
minCoverage = 0.5                      # drop edge windows covered less than this by events
maxSinceEventMinutes = 1440            # cap for minutesSinceLastEvent

# Gap filling: an unlabeled gap takes the class that came before it, but only for
# this many minutes. Whatever is left of the gap after the cap is dropped.
#   None = no cap (fill the whole gap)      0 = never fill
fillCapMinutes = {
    "Away": None,
    "Sleeping": 90,
    "Working": 50,
    "Relaxing": 70,
    "Kitchen": 30,
    "Hygiene": 20,
    "Other": 0,                        # undecided: 0 = never fill
}

# Split: whole days go to train / val / test, chosen so every class gets a similar
# share of its episodes in each split.
trainFrac = 0.70
valFrac = 0.15                         # the rest is test
dayStartHour = 12                      # a "day" runs 12:00 -> 12:00 so a night's sleep stays whole
purgeMinutes = 10                      # windows dropped on both sides of a train/val/test boundary
minDaysForSplit = 3                    # files with fewer days go entirely to train
splitSeed = 42

# Quality filters
maxAwayShare = 0.90                    # skip houses that are almost always Away (empty home / missing Enter_Home)
minClassWindows = 300                  # a class with fewer windows than this in a house is dropped from that house

labelIds = {
    "Other": 0,
    "Sleeping": 1,
    "Working": 2,
    "Away": 3,
    "Kitchen": 4,
    "Relaxing": 5,
    "Hygiene": 6
}

classNames = list(labelIds.keys())
idToLabel = {i: name for name, i in labelIds.items()}
nClasses = len(labelIds)
awayId = labelIds["Away"]

GAP = -1                               # code for "no label" at event level

# Fill cap per class, in windows (indexed by class id)
capWindows = np.zeros(nClasses, dtype=np.int64)

for name, minutes in fillCapMinutes.items():
    capWindows[labelIds[name]] = 10**9 if minutes is None else int(minutes * 60 / windowSec)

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


# %% Step 1: Load Events
def loadEvents(filePath):

    df = pd.read_csv(filePath, header=None, names=columns)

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
def fillWithCaps(label, edgeWindow):
    """
    Each unlabeled window takes the last known class, as long as the gap has not
    lasted longer than that class's cap. Windows past the cap stay NaN (dropped).
    """

    values = label.to_numpy(dtype=float)
    filled = values.copy()

    last = np.nan
    run = 0                                 # windows into the current gap

    for i, value in enumerate(values):

        if not np.isnan(value):
            last = value
            run = 0
            continue

        run += 1

        if (
            not np.isnan(last)
            and not edgeWindow[i]
            and run <= capWindows[int(last)]
        ):
            filled[i] = last

    return pd.Series(filled)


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


# %% Step 6: Day-Level Split
def assignDaySplits(dayTable, fracs, seed):
    """
    dayTable: one row per day, columns = episodes per class + total windows.
    Gives every day to exactly one split (0 = train, 1 = val, 2 = test).

    Greedy: days that hold the most of the rare classes are placed first, and each
    day goes to the split where it brings the per-class totals closest to their
    targets (class totals measured relative to each class's overall size, so a
    rare class counts as much as a common one).
    """

    matrix = dayTable.to_numpy(dtype=float)
    total = matrix.sum(axis=0)

    active = total > 0
    matrix = matrix[:, active]
    total = total[active]

    targets = np.array([f * total for f in fracs])          # (3, nColumns)
    current = np.zeros_like(targets)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(matrix))

    weight = (matrix / total).sum(axis=1)
    order = order[np.argsort(-weight[order], kind="stable")]

    assigned = np.zeros(len(matrix), dtype=int)

    for i in order:

        deltas = []

        for k in range(3):
            before = np.abs(current[k] - targets[k]) / total
            after = np.abs(current[k] + matrix[i] - targets[k]) / total
            deltas.append((after - before).sum())

        best = int(np.argmin(deltas))

        assigned[i] = best
        current[best] += matrix[i]

    return pd.Series(assigned, index=dayTable.index)


def countEpisodes(labelId, keptIndex):
    """True at the first window of every run of one class (a new episode)."""

    return np.r_[
        True,
        (np.diff(labelId) != 0) | (np.diff(keptIndex) > 1)
    ]


# %% Step 7: Process One File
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

    label = pd.Series(
        np.where(majority == nClasses, np.nan, majority).astype(float)
    )
    label[edgeWindow] = np.nan

    # Gap handling: fill up to the class cap, drop the rest
    wasGap = label.isna() & ~edgeWindow

    final = fillWithCaps(label, edgeWindow)
    final[edgeWindow] = np.nan

    gapFilled = wasGap & final.notna()
    gapDropped = wasGap & final.isna()

    # Classes too rare in this house to learn from or evaluate are dropped
    classCounts = final.value_counts()
    rareIds = [c for c, n in classCounts.items() if n < minClassWindows]
    rareDropped = int(final.isin(rareIds).sum())
    final[final.isin(rareIds)] = np.nan

    keep = final.notna().to_numpy()

    # Houses that are almost always Away teach the model nothing
    awayShare = float((final == awayId).sum()) / max(1, int(keep.sum()))

    if awayShare > maxAwayShare:
        return None, {
            "file": filePath.stem,
            "events": len(df),
            "note": f"skipped: {awayShare:.0%} of windows are Away"
        }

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
        "gapFilled": gapFilled.astype(int).to_numpy(),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * dayOfWeek / 7),
        "dow_cos": np.cos(2 * np.pi * dayOfWeek / 7),
    })

    out = pd.concat([out, features], axis=1)
    out = out[keep].reset_index(drop=True)

    if len(out) == 0:
        return None, {"file": filePath.stem, "events": len(df), "note": "no windows left after gap handling"}

    keptIndex = np.flatnonzero(keep)

    out["labelId"] = out["labelId"].astype(int)
    out.insert(1, "label", out["labelId"].map(idToLabel))

    # --- Day-level split ---------------------------------------------------
    dayKey = (out["timestamp"] - pd.Timedelta(hours=dayStartHour)).dt.floor("D")
    days = pd.Index(dayKey.unique())

    episodeStart = countEpisodes(out["labelId"].to_numpy(), keptIndex)

    episodeTable = (
        pd.crosstab(dayKey[episodeStart], out["label"][episodeStart])
        .reindex(index=days, columns=classNames, fill_value=0)
    )

    # Windows per class too, so long classes (Away, Sleeping) are balanced by time, not just by count
    windowTable = (
        pd.crosstab(dayKey, out["label"])
        .reindex(index=days, columns=classNames, fill_value=0)
        .add_prefix("win_")
    )

    dayTable = pd.concat([episodeTable, windowTable], axis=1)

    note = ""

    if len(days) < minDaysForSplit:
        daySplit = pd.Series(0, index=days)
        note = f"only {len(days)} day(s): all train"

    else:
        daySplit = assignDaySplits(
            dayTable, (trainFrac, valFrac, 1 - trainFrac - valFrac), splitSeed
        )

    splitNames = np.array(["train", "val", "test"])
    out.insert(1, "split", splitNames[dayKey.map(daySplit).to_numpy()])
    out["dayId"] = dayKey.map({d: i for i, d in enumerate(days)}).to_numpy()

    # Purge windows on both sides of every split boundary
    split = out["split"].to_numpy()
    boundaries = np.flatnonzero(split[1:] != split[:-1]) + 1
    purgeWindows = max(1, int(purgeMinutes * 60 / windowSec))

    purge = np.zeros(len(out), dtype=bool)

    for b in boundaries:
        purge[max(0, b - purgeWindows): b + purgeWindows] = True

    out = out[~purge].reset_index(drop=True)
    keptIndex = keptIndex[~purge]

    # Sequence id: new sequence after any hole in the timeline or any split change
    split = out["split"].to_numpy()
    breaks = (np.diff(keptIndex) > 1) | (split[1:] != split[:-1])

    out.insert(5, "sequenceId", np.r_[0, np.cumsum(breaks)].astype(int))

    # Column order: metadata first, then time features, then sensors
    front = ["timestamp", "label", "labelId", "labelShare", "gapFilled",
             "sequenceId", "split", "dayId"]
    out = out[front + [c for c in out.columns if c not in front]]

    # Classes that exist in the file but are missing from val or test
    present = set(out["label"])
    missing = [
        f"{name}:{part}"
        for part in ("val", "test")
        for name in classNames
        if name in present and name not in set(out.loc[out["split"] == part, "label"])
    ]

    info = {
        "file": filePath.stem,
        "events": len(df),
        "sensors": int(sum(c.endswith("_state") for c in out.columns)),
        "windowsTotal": nWindows,
        "edgeDropped": int(edgeWindow.sum()),
        "gapWindows": int(wasGap.sum()),
        "gapFilled": int(gapFilled.sum()),
        "gapDropped": int(gapDropped.sum()),
        "rareDropped": rareDropped,
        "purged": int(purge.sum()),
        "windowsKept": len(out),
        "days": len(days),
        "sequences": int(out["sequenceId"].nunique()),
        "hoursKept": round(len(out) * windowSec / 3600, 1),
        "missingInSplit": ", ".join(missing),
        "note": note
    }

    return out, info


# %% Process All Files
files = []

for group in groups:
    files += sorted(dataPath.glob(f"{group}*.csv"))

if maxFiles:
    files = files[:maxFiles]

print(f"Files to process: {len(files)}")
print(f"Window: {windowSec}s | gap caps (min): {fillCapMinutes}")
print(f"Split by day ({dayStartHour}:00 to {dayStartHour}:00), "
      f"{trainFrac:.0%}/{valFrac:.0%}/{1 - trainFrac - valFrac:.0%}, purge {purgeMinutes} min\n")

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
        f"Saved {savePath.name}: {info['windowsKept']} windows, {info['days']} days, "
        f"{info['sensors']} sensors, {info['sequences']} sequences, "
        f"filled {info['gapFilled']}, dropped {info['gapDropped']}, purged {info['purged']}"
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

if "missingInSplit" in summaryDf.columns:
    problems = summaryDf[summaryDf["missingInSplit"].fillna("") != ""]

    if len(problems):
        print("\nFiles where a class is missing from val or test (usually a rare class with 1-2 episodes):")
        print(problems[["file", "missingInSplit"]].to_string(index=False))

if unknownActivities:
    print(f"\nActivities not in the mapping (treated as Other): {sorted(unknownActivities)}")
else:
    print("\nAll raw activities were found in the mapping.")