# %% Imports
import re
import pandas as pd

from pathlib import Path


# %% Configuration
dataPath = Path("../Data/Aruba/labeled")
outputPath = Path("../ArubaProcessed")

outputPath.mkdir(parents=True, exist_ok=True)

columns = [
    "date",
    "time",
    "sensor",
    "value",
    "rawLabel"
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


# %% Activity Groups
activityGroups = {

    "Sleeping": {
        "Go_To_Sleep",
        "Sleep",
        "Sleep_Out_Of_Bed",
        "Wake_Up",
        "Wakeup"
    },

    "Working": {
        "Work",
        "Work_At_Desk",
        "Work_At_Table",
        "Work_On_Computer"
    },

    "Away": {
        "Leave_Home",
        "Step_Out",
        "Single_Leave",
        "Single_Step_Out"
    },

    "Kitchen": {
        "Cook",
        "Cook_Breakfast",
        "Cook_Dinner",
        "Cook_Lunch",
        "Drink",
        "Eat",
        "Eat_Breakfast",
        "Eat_Dinner",
        "Eat_Lunch",
        "Put_Groceries_Away",
        "Wash_Breakfast_Dishes",
        "Wash_Dinner_Dishes",
        "Wash_Dishes",
        "Wash_Lunch_Dishes"
    },

    "Relaxing": {
        "Entertain_Guests",
        "Exercise",
        "Pet_Activity",
        "Phone",
        "Read",
        "Relax",
        "Sew",
        "Watch_TV"
    },

    "Hygiene": {
        "Bathe",
        "Bed_Toilet_Transition",
        "Dress",
        "Groom",
        "Personal_Hygiene",
        "Shower",
        "Toilet"
    },

    "Other": {
        "Enter_Home",
        "Evening_Meds",
        "Housekeeping",
        "Morning_Meds",
        "Single_Enter",
        "Staff_Enter",
        "Staff_Leave",
        "Take_Medicine"
    }
}


# %% Validate Activity Mapping
mappedActivities = [
    activity
    for activities in activityGroups.values()
    for activity in activities
]

# Check duplicates
duplicateActivities = {
    activity
    for activity in mappedActivities
    if mappedActivities.count(activity) > 1
}

# All raw activities extracted from Raw-labels.txt
rawActivities = {
    "Bathe", "Bed_Toilet_Transition",
    "Cook", "Cook_Breakfast", "Cook_Dinner", "Cook_Lunch",
    "Dress", "Drink",
    "Eat", "Eat_Breakfast", "Eat_Dinner", "Eat_Lunch",
    "Enter_Home", "Entertain_Guests",
    "Evening_Meds", "Exercise",
    "Go_To_Sleep", "Groom", "Housekeeping",
    "Leave_Home", "Morning_Meds",
    "Personal_Hygiene", "Pet_Activity", "Phone",
    "Put_Groceries_Away", "Read", "Relax", "Sew",
    "Shower", "Single_Enter", "Single_Leave",
    "Single_Step_Out", "Sleep", "Sleep_Out_Of_Bed",
    "Staff_Enter", "Staff_Leave", "Step_Out",
    "Take_Medicine", "Toilet", "Wake_Up", "Wakeup",
    "Wash_Breakfast_Dishes", "Wash_Dinner_Dishes",
    "Wash_Dishes", "Wash_Lunch_Dishes",
    "Watch_TV", "Work", "Work_At_Desk",
    "Work_At_Table", "Work_On_Computer"
}

unmappedActivities = rawActivities - set(mappedActivities)
unknownActivities = set(mappedActivities) - rawActivities

print("Total raw activities:", len(rawActivities))
print("Total mapped activities:", len(set(mappedActivities)))

print("\nDuplicates:", duplicateActivities)
print("Unmapped:", unmappedActivities)
print("Unknown:", unknownActivities)

assert not duplicateActivities, "Some activities belong to multiple classes!"
assert not unmappedActivities, "Some raw activities are missing!"
assert not unknownActivities, "Mapping contains activities absent from the reference!"

print("\nMapping validation passed!")


# %% Build Label Map

labelMap = {
    activity: label
    for label, activities in activityGroups.items()
    for activity in activities
}

print("Total mapped activities:", len(labelMap))
print(labelMap)


# %% Parse Raw Labels
def parseRawLabel(rawLabel):

    if pd.isna(rawLabel):
        return None, None

    rawLabel = str(rawLabel).strip()

    match = re.match(
        r'^(?P<activity>[A-Za-z_]+?)(?:="(?P<marker>begin|end)")?$',
        rawLabel
    )

    if not match:
        return None, None

    activity = match.group("activity")
    marker = match.group("marker")

    return activity, marker


# %% Process One File
def processFile(filePath):

    # Read CSV
    df = pd.read_csv(
        filePath,
        header=None,
        names=columns
    )

    # Create timestamp
    df["timestamp"] = pd.to_datetime(
        df["date"].astype(str) + " " + df["time"].astype(str),
        errors="coerce"
    )

    # Remove invalid timestamps
    df = df.dropna(subset=["timestamp"])

    # Sort chronologically
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Parse raw labels
    parsedLabels = df["rawLabel"].apply(parseRawLabel)

    df["activity"] = parsedLabels.apply(lambda x: x[0])
    df["marker"] = parsedLabels.apply(lambda x: x[1])

    # Track active activities
    activeActivities = []

    # Track Away state
    isAway = False

    activities = []

    leaveActivities = {
        "Leave_Home",
        "Step_Out",
        "Single_Leave",
        "Single_Step_Out"
    }

    enterActivities = {
        "Enter_Home",
        "Single_Enter"
    }

    # Process rows
    for _, row in df.iterrows():

        activity = row["activity"]
        marker = row["marker"]

        # Handle Away state
        if activity in leaveActivities and marker in (None, "begin"):

            isAway = True

        elif activity in enterActivities and marker in (None, "begin"):

            isAway = False

        # Handle activity markers
        if activity is not None:

            if marker == "begin":

                if activity not in activeActivities:
                    activeActivities.append(activity)

            elif marker == "end":

                if activity in activeActivities:
                    activeActivities.remove(activity)

            elif marker is None:

                if activity not in activeActivities:
                    activeActivities.append(activity)

        # Determine current activity
        if isAway:

            currentActivity = "Away"

        elif activeActivities:

            currentActivity = activeActivities[-1]

        else:

            currentActivity = "Other"

        activities.append(currentActivity)

    # Store activities
    df["activity"] = activities

    # Map activities into common labels
    df["label"] = df["activity"].map(
        lambda activity: (
            "Away" if activity == "Away"
            else labelMap.get(activity, "Other")
        )
    )

    # Convert labels into IDs
    df["labelId"] = df["label"].map(labelIds)

    # Keep required columns
    df = df[
        [
            "timestamp",
            "sensor",
            "value",
            "label",
            "labelId"
        ]
    ]

    return df


# %% Process All Groups
groups = ["hh", "mn", "rw", "tm"]

processedFiles = []

for group in groups:

    files = sorted(dataPath.glob(f"{group}*.csv"))

    print(f"\n{'=' * 40}")
    print(f"Processing {group.upper()} files")
    print(f"Found {len(files)} files")
    print(f"{'=' * 40}")

    for filePath in files:

        print(f"Processing {filePath.name}...")

        try:

            df = processFile(filePath)

            savePath = outputPath / f"{filePath.stem}_processed.csv"

            df.to_csv(savePath, index=False)

            processedFiles.append(savePath)

            print(f"Saved: {savePath.name}")

        except Exception as error:

            print(f"Error processing {filePath.name}: {error}")


# %% Processing Summary
print("\nProcessing completed.")

print(f"Total processed files: {len(processedFiles)}")

for filePath in processedFiles:
    print(filePath.name)


# %% Inspect One Processed File
df = pd.read_csv(outputPath / "hh101_processed.csv")

print(df.head())
print(df.tail())


# %% Label Distribution
print(df["label"].value_counts())

print("\nPercentage distribution:")
print(df["label"].value_counts(normalize=True) * 100)


# %% Check All Processed Files
for filePath in processedFiles:

    df = pd.read_csv(filePath)

    print(f"\n{filePath.name}")
    print(df["label"].value_counts())