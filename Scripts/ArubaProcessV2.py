# %% Imports
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd


# %% Configuration
dataPath = Path("../Data/Aruba/labeled")
outputPath = Path("../ArubaWindowed")

groups = ["hh", "mn", "rw", "tm"]

windowSec = 60
minCoverage = 0.50
maxSinceEventMinutes = 1440

trainFrac = 0.70
valFrac = 0.15

sensorNames = [
    "Bathroom",
    "Bedroom",
    "DiningRoom",
    "Kitchen",
    "LivingRoom",
    "OutsideDoor",
]

classNames = [
    "Other",
    "Sleeping",
    "Working",
    "Away",
    "Kitchen",
    "Relaxing",
    "Hygiene",
]

classToId = {name: index for index, name in enumerate(classNames)}

# Maximum duration for filling short unlabeled gaps, in minutes.
gapCaps = {
    "Other": 5,
    "Sleeping": 90,
    "Working": 50,
    "Away": 0,       # Away is handled as an explicit state, not gap-filled.
    "Kitchen": 30,
    "Relaxing": 70,
    "Hygiene": 20,
}

activityMap = {
    "Sleeping": {
        "Go_To_Sleep", "Sleep", "Sleep_Out_Of_Bed", "Wake_Up", "Wakeup",
    },
    "Working": {
        "Work", "Work_At_Desk", "Work_At_Table", "Work_On_Computer",
    },
    "Away": {
        "Leave_Home", "Step_Out", "Single_Leave", "Single_Step_Out",
    },
    "Kitchen": {
        "Cook", "Cook_Breakfast", "Cook_Dinner", "Cook_Lunch", "Drink",
        "Eat", "Eat_Breakfast", "Eat_Dinner", "Eat_Lunch",
        "Put_Groceries_Away", "Wash_Breakfast_Dishes",
        "Wash_Dinner_Dishes", "Wash_Dishes", "Wash_Lunch_Dishes",
    },
    "Relaxing": {
        "Entertain_Guests", "Exercise", "Pet_Activity", "Phone",
        "Read", "Relax", "Sew", "Watch_TV",
    },
    "Hygiene": {
        "Bathe", "Bed_Toilet_Transition", "Dress", "Groom",
        "Personal_Hygiene", "Shower", "Toilet",
    },
    "Other": {
        "Enter_Home", "Evening_Meds", "Housekeeping", "Morning_Meds",
        "Single_Enter", "Staff_Enter", "Staff_Leave", "Take_Medicine",
    },
}

activityToClass = {
    activity: className
    for className, activities in activityMap.items()
    for activity in activities
}

def toRoom(rawName):
    """'BathroomBArea' -> 'Bathroom', 'KitchenStove' -> 'Kitchen'."""
    name = str(rawName).strip()
    lowered = name.lower()

    for room in sensorNames:
        if lowered.startswith(room.lower()):
            return room

    return name


labelPattern = re.compile(
    r'^\s*([A-Za-z0-9_]+)(?:\s*=\s*["\']?(begin|end)["\']?)?\s*$',
    flags=re.IGNORECASE,
)


# %% Raw CSV loading
def loadEvents(filePath):
    """
    Aruba rows have no header:
    Date, Time, Sensor, Value [, ActivityLabel]

    Rows with four or five fields are valid. csv.reader is used instead
    of pandas' default parser because the file has variable row widths.
    """
    rows = []

    with filePath.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)

        for rowNumber, row in enumerate(reader, start=1):
            if not row or all(not value.strip() for value in row):
                continue

            # 3 fields: value missing. 6 fields: extra trailing field
            # (empty, or a repeat of the label).
            if len(row) < 3 or len(row) > 6:
                raise ValueError(
                    f"{filePath.name}: row {rowNumber} has {len(row)} "
                    f"columns; expected 3 to 6. Row: {row}"
                )

            row = [item.strip() for item in row] + [""] * (6 - len(row))
            dateText, timeText, sensor, value, label1, label2 = row[:6]
            activityLabel = label1 or label2

            rows.append(
                {
                    "date": dateText,
                    "time": timeText,
                    "sensor": sensor,
                    "value": value.upper(),
                    "activityLabel": activityLabel,
                    "rowNumber": rowNumber,
                }
            )

    if not rows:
        raise ValueError(f"{filePath.name} contains no data.")

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(
        df["date"] + " " + df["time"],
        format="ISO8601",
        errors="coerce",
    )

    invalidDates = df["timestamp"].isna()
    if invalidDates.any():
        examples = df.loc[invalidDates, ["rowNumber", "date", "time"]].head()
        raise ValueError(
            f"{filePath.name} contains invalid timestamps:\n{examples}"
        )

    # FIX: force nanosecond resolution. Newer pandas can return
    # datetime64[us], which breaks every astype("int64") / 1e9 below.
    df["timestamp"] = df["timestamp"].astype("datetime64[ns]")

    # Map sensor names onto the six rooms and report anything unmapped.
    df["rawSensor"] = df["sensor"]
    df["sensor"] = df["rawSensor"].map(toRoom)
    isMapped = df["sensor"].isin(sensorNames)
    print(f"  sensor events mapped to rooms: {isMapped.mean() * 100:.1f}%")

    if (~isMapped).any():
        unmapped = df.loc[~isMapped, "rawSensor"].value_counts().head(10)
        print(f"  UNMAPPED sensors: {unmapped.to_dict()}")

    # Stable sorting preserves the original row order when timestamps match.
    df = df.sort_values(
        ["timestamp", "rowNumber"],
        kind="stable",
    ).reset_index(drop=True)

    return df


# %% Activity label parsing
def parseRawLabel(rawLabel):
    if not rawLabel:
        return None

    match = labelPattern.match(rawLabel)
    if not match:
        return None

    activity = match.group(1)
    action = match.group(2)

    if action:
        action = action.lower()

    return activity, action


def getActivityClass(activity):
    return activityToClass.get(activity, "Other")


def buildEventLabels(df):
    """
    Build the activity state at every event timestamp.

    - begin/end annotations maintain an active-activity stack.
    - Plain labels update the fallback activity.
    - Leave_Home activates Away.
    - Enter_Home ends Away.
    - When multiple annotated activities overlap, the most recently
      started active activity takes precedence.
    """
    activeActivities = []
    plainActivity = None
    isAway = False

    labels = []
    unknownActivities = set()

    for rawLabel in df["activityLabel"]:
        parsed = parseRawLabel(rawLabel)

        if parsed is not None:
            activity, action = parsed

            if activity not in activityToClass:
                unknownActivities.add(activity)

            if activity == "Leave_Home" and action in (None, "begin"):
                isAway = True
            elif activity == "Enter_Home" and action in (None, "begin"):
                isAway = False

            if action in {"begin", "end"}:
                plainActivity = None

            if action == "begin":
                activeActivities = [
                    item for item in activeActivities if item != activity
                ]
                activeActivities.append(activity)

            elif action == "end":
                activeActivities = [
                    item for item in activeActivities if item != activity
                ]

            elif action is None:
                plainActivity = activity

        if isAway:
            currentClass = "Away"
        elif activeActivities:
            currentClass = getActivityClass(activeActivities[-1])
        elif plainActivity is not None:
            currentClass = getActivityClass(plainActivity)
        else:
            currentClass = "Other"

        labels.append(classToId[currentClass])

    if unknownActivities:
        print(
            "Unknown activity names mapped to Other:",
            ", ".join(sorted(unknownActivities)),
        )

    return np.asarray(labels, dtype=np.int8)


# %% Window label durations
def getWindowDurations(df, eventLabels, windowStarts):
    """
    Accumulate exact event-interval overlap with each fixed-length window.

    An event's label applies from its timestamp until the next event.
    The final event has no assumed duration beyond the final timestamp.
    Duplicate timestamps are safe because events were stable-sorted.
    """
    timestamps = df["timestamp"].astype("int64").to_numpy() / 1e9
    windowStartsSec = windowStarts.astype("int64").to_numpy() / 1e9

    windowCount = len(windowStarts)
    classDurations = np.zeros(
        (windowCount, len(classNames)),
        dtype=np.float32,
    )

    windowEndsSec = windowStartsSec + windowSec

    for index in range(len(timestamps) - 1):
        intervalStart = timestamps[index]
        intervalEnd = timestamps[index + 1]

        if intervalEnd <= intervalStart:
            continue

        labelId = int(eventLabels[index])

        firstWindow = max(
            0,
            int(np.floor((intervalStart - windowStartsSec[0]) / windowSec)),
        )
        lastWindow = min(
            windowCount - 1,
            int(np.floor((intervalEnd - windowStartsSec[0]) / windowSec)),
        )

        for windowIndex in range(firstWindow, lastWindow + 1):
            overlap = max(
                0.0,
                min(intervalEnd, windowEndsSec[windowIndex])
                - max(intervalStart, windowStartsSec[windowIndex]),
            )
            if overlap:
                classDurations[windowIndex, labelId] += overlap

    return classDurations


# %% Gap filling
def fillGaps(labelIds, labelShares):
    filled = labelIds.copy()
    gapFilled = np.zeros(len(filled), dtype=bool)

    index = 0

    while index < len(filled):
        if filled[index] != classToId["Other"]:
            index += 1
            continue

        gapStart = index

        while index < len(filled) and filled[index] == classToId["Other"]:
            index += 1

        gapEnd = index
        gapLength = gapEnd - gapStart

        if gapStart == 0 or gapEnd >= len(filled):
            continue

        previousLabel = int(filled[gapStart - 1])
        nextLabel = int(filled[gapEnd])

        if previousLabel != nextLabel:
            continue

        className = classNames[previousLabel]
        capMinutes = gapCaps.get(className, 0)
        capWindows = int((capMinutes * 60) // windowSec)

        if capWindows > 0 and gapLength <= capWindows:
            filled[gapStart:gapEnd] = previousLabel
            labelShares[gapStart:gapEnd] = 1.0
            gapFilled[gapStart:gapEnd] = True

    return filled, labelShares, gapFilled


# %% Sensor feature engineering
def normalizeSensorValue(value):
    value = str(value).strip().upper()

    if value in {"ON", "OPEN", "1", "TRUE"}:
        return 1

    if value in {"OFF", "CLOSE", "0", "FALSE"}:
        return 0

    return np.nan


def buildFeatures(df, windowStarts):
    """
    Build sensor state and event-count features for each window.

    Sensor state is the last observed value at or before the window end.
    Only forward propagation is used; there is no backward fill.
    Event counts include every sensor event, not only binary transitions.
    """
    features = pd.DataFrame({"timestamp": windowStarts})

    eventTimes = df["timestamp"].astype("int64").to_numpy()
    windowStartNs = windowStarts.astype("int64").to_numpy()
    windowEndNs = windowStartNs + windowSec * 1_000_000_000

    eventWindowIds = np.floor_divide(
        eventTimes - windowStartNs[0],
        windowSec * 1_000_000_000,
    ).astype(int)

    validEventWindows = (
        (eventWindowIds >= 0) & (eventWindowIds < len(windowStarts))
    )

    totalEventCounts = np.bincount(
        eventWindowIds[validEventWindows],
        minlength=len(windowStarts),
    )
    features["totalEvents"] = totalEventCounts.astype(np.int16)

    lastBinaryEventNs = None

    for sensorName in sensorNames:
        sensorDf = df.loc[df["sensor"] == sensorName].copy()

        sensorDf["numericValue"] = sensorDf["value"].map(
            normalizeSensorValue
        )

        sensorTimes = sensorDf["timestamp"].astype("int64").to_numpy()
        sensorValues = sensorDf["numericValue"].to_numpy(dtype=float)

        sensorEventWindows = np.floor_divide(
            sensorTimes - windowStartNs[0],
            windowSec * 1_000_000_000,
        ).astype(int)

        validSensorWindows = (
            (sensorEventWindows >= 0)
            & (sensorEventWindows < len(windowStarts))
        )

        features[f"{sensorName}_count"] = np.bincount(
            sensorEventWindows[validSensorWindows],
            minlength=len(windowStarts),
        ).astype(np.int16)

        validBinary = ~np.isnan(sensorValues)
        binaryTimes = sensorTimes[validBinary]
        binaryValues = sensorValues[validBinary].astype(np.int8)

        if len(binaryTimes):
            statePositions = np.searchsorted(
                binaryTimes,
                windowEndNs - 1,
                side="right",
            ) - 1

            states = np.zeros(len(windowStarts), dtype=np.int8)
            hasPreviousState = statePositions >= 0
            states[hasPreviousState] = binaryValues[
                statePositions[hasPreviousState]
            ]

            features[f"{sensorName}_state"] = states

            binaryEventWindows = np.floor_divide(
                binaryTimes - windowStartNs[0],
                windowSec * 1_000_000_000,
            ).astype(int)

            validBinaryWindows = (
                (binaryEventWindows >= 0)
                & (binaryEventWindows < len(windowStarts))
            )

            features[f"{sensorName}_binaryCount"] = np.bincount(
                binaryEventWindows[validBinaryWindows],
                minlength=len(windowStarts),
            ).astype(np.int16)

            if lastBinaryEventNs is None:
                lastBinaryEventNs = binaryTimes
            else:
                lastBinaryEventNs = np.sort(
                    np.concatenate([lastBinaryEventNs, binaryTimes])
                )
        else:
            features[f"{sensorName}_state"] = np.zeros(
                len(windowStarts),
                dtype=np.int8,
            )
            features[f"{sensorName}_binaryCount"] = np.zeros(
                len(windowStarts),
                dtype=np.int16,
            )

    if lastBinaryEventNs is not None and len(lastBinaryEventNs):
        lastPositions = np.searchsorted(
            lastBinaryEventNs,
            windowStartNs,
            side="right",
        ) - 1

        minutesSince = np.full(
            len(windowStarts),
            maxSinceEventMinutes,
            dtype=np.float32,
        )

        hasEvent = lastPositions >= 0
        minutesSince[hasEvent] = (
            ((windowEndNs[hasEvent] - 1) - lastBinaryEventNs[lastPositions[hasEvent]])
            / 60_000_000_000
        )

        features["minutesSinceLastEvent"] = np.clip(
            minutesSince,
            0,
            maxSinceEventMinutes,
        )
    else:
        features["minutesSinceLastEvent"] = maxSinceEventMinutes

    return features


# %% File processing
def processFile(filePath):
    print(f"\nProcessing {filePath.name}...")

    df = loadEvents(filePath)
    print(f"  timestamp dtype: {df['timestamp'].dtype} | events: {len(df):,}")

    eventLabels = buildEventLabels(df)

    firstTimestamp = df["timestamp"].iloc[0].floor(f"{windowSec}s")
    lastTimestamp = df["timestamp"].iloc[-1].floor(f"{windowSec}s")

    windowStarts = pd.date_range(
        start=firstTimestamp,
        end=lastTimestamp,
        freq=f"{windowSec}s",
    )

    # FIX: date_range can also come back with a non-ns unit.
    windowStarts = windowStarts.astype("datetime64[ns]")

    classDurations = getWindowDurations(
        df,
        eventLabels,
        windowStarts,
    )

    coveredSeconds = classDurations.sum(axis=1)
    bestLabels = classDurations.argmax(axis=1).astype(np.int8)

    bestDurations = classDurations.max(axis=1)
    labelShares = np.divide(
        bestDurations,
        coveredSeconds,
        out=np.zeros_like(bestDurations),
        where=coveredSeconds > 0,
    )

    validWindows = coveredSeconds >= (windowSec * minCoverage)

    windowStarts = windowStarts[validWindows]
    classDurations = classDurations[validWindows]
    coveredSeconds = coveredSeconds[validWindows]
    bestLabels = bestLabels[validWindows]
    labelShares = labelShares[validWindows]

    if len(windowStarts) == 0:
        raise ValueError(
            f"{filePath.name}: no windows passed minCoverage={minCoverage}."
        )

    bestLabels, labelShares, gapFilled = fillGaps(
        bestLabels,
        labelShares,
    )

    features = buildFeatures(df, windowStarts)

    result = features.copy()
    result["labelId"] = bestLabels
    result["label"] = [classNames[label] for label in bestLabels]
    result["labelShare"] = np.round(labelShares, 4)
    result["gapFilled"] = gapFilled
    result["coveredSeconds"] = np.round(coveredSeconds, 2)

    secondsOfDay = (
        result["timestamp"].dt.hour * 3600
        + result["timestamp"].dt.minute * 60
        + result["timestamp"].dt.second
    )

    result["hourSin"] = np.sin(2 * np.pi * secondsOfDay / 86400)
    result["hourCos"] = np.cos(2 * np.pi * secondsOfDay / 86400)

    dayOfWeek = result["timestamp"].dt.day_of_week
    result["daySin"] = np.sin(2 * np.pi * dayOfWeek / 7)
    result["dayCos"] = np.cos(2 * np.pi * dayOfWeek / 7)

    # Sequence IDs split whenever retained windows are not consecutive.
    # (computed from the datetime column before it is turned into text)
    timeDiff = result["timestamp"].diff().dt.total_seconds()
    result["sequenceId"] = (timeDiff.ne(windowSec) & timeDiff.notna()).cumsum()

    result["timestamp"] = result["timestamp"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    rowCount = len(result)
    trainEnd = int(rowCount * trainFrac)
    valEnd = int(rowCount * (trainFrac + valFrac))

    result["split"] = "test"
    result.loc[:trainEnd - 1, "split"] = "train"
    result.loc[trainEnd:valEnd - 1, "split"] = "val"

    result["sourceFile"] = filePath.name

    return result


# %% Main
def main():
    outputPath.mkdir(parents=True, exist_ok=True)

    # FIX: remove stale outputs so old-schema files can't mix with new ones.
    for oldFile in outputPath.glob("*_windowed.csv"):
        oldFile.unlink()

    inputFiles = sorted(
        path
        for path in dataPath.glob("*.csv")
        if path.is_file()
    )

    if not inputFiles:
        raise FileNotFoundError(
            f"No CSV files found in: {dataPath.resolve()}"
        )

    summaries = []

    for filePath in inputFiles:
        if not any(filePath.stem.lower().startswith(group) for group in groups):
            continue

        try:
            result = processFile(filePath)

            outputFile = outputPath / f"{filePath.stem}_windowed.csv"
            result.to_csv(outputFile, index=False)

            splitCounts = result["split"].value_counts().to_dict()
            labelCounts = result["label"].value_counts().to_dict()

            summaries.append(
                {
                    "file": filePath.name,
                    "rows": len(result),
                    "train": splitCounts.get("train", 0),
                    "val": splitCounts.get("val", 0),
                    "test": splitCounts.get("test", 0),
                    "labels": labelCounts,
                    "output": str(outputFile),
                }
            )

            print(f"Saved: {outputFile}")
            print(f"Windows: {len(result):,}")
            print("Labels:")
            print(result["label"].value_counts().to_string())
            print("Splits:")
            print(result["split"].value_counts().to_string())

        except Exception as error:
            print(f"FAILED {filePath.name}: {error}")
            summaries.append(
                {
                    "file": filePath.name,
                    "error": str(error),
                }
            )

    summaryDf = pd.DataFrame(summaries)
    summaryDf.to_json(
        outputPath / "processingSummary.json",
        orient="records",
        indent=4,
    )

    failed = [s for s in summaries if "error" in s]
    print("\nProcessing complete.")
    print(f"Succeeded: {len(summaries) - len(failed)} | Failed: {len(failed)}")
    print(f"Output directory: {outputPath.resolve()}")


if __name__ == "__main__":
    main()
