# %% Imports
import re
import pandas as pd
from pathlib import Path


# %% Configuration
filePath = Path("../Data/Aruba/labeled/hh101.csv")
outputPath = Path("../Aruba-Processed")
outputPath.mkdir(parents=True, exist_ok=True)


# %% Label -> class mapping (raw activity name -> clean class)
labelMap = {
    # Sleeping
    "Sleep": "Sleeping",
    "Go_To_Sleep": "Sleeping",
    "Sleep_Out_Of_Bed": "Sleeping",
    "Bed_Toilet_Transition": "Sleeping",
    "Wake_Up": "Sleeping",

    # Working
    "Work_At_Table": "Working",

    # Away (Leave_Home starts it, Enter_Home ends it, see deriveAway below)
    "Leave_Home": "Away",
    "Step_Out": "Away",

    # Meals / kitchen (all meal-specific variants collapsed)
    "Cook": "Kitchen", "Cook_Breakfast": "Kitchen", "Cook_Lunch": "Kitchen", "Cook_Dinner": "Kitchen",
    "Eat": "Kitchen", "Eat_Breakfast": "Kitchen", "Eat_Lunch": "Kitchen", "Eat_Dinner": "Kitchen",
    "Drink": "Kitchen",
    "Wash_Dishes": "Kitchen", "Wash_Breakfast_Dishes": "Kitchen",
    "Wash_Lunch_Dishes": "Kitchen", "Wash_Dinner_Dishes": "Kitchen",

    # Relaxing
    "Relax": "Relaxing", "Watch_TV": "Relaxing", "Read": "Relaxing",
    "Phone": "Relaxing", "Entertain_Guests": "Relaxing",

    # Hygiene
    "Bathe": "Hygiene", "Toilet": "Hygiene", "Groom": "Hygiene",
    "Personal_Hygiene": "Hygiene", "Dress": "Hygiene",

    # Everything else
    "Enter_Home": "Other",
    "Morning_Meds": "Other",
    "Evening_Meds": "Other",
}

classNames = ["Other", "Sleeping", "Working", "Away", "Kitchen", "Relaxing", "Hygiene"]
classToId = {name: i for i, name in enumerate(classNames)}


# %% Load
df = pd.read_csv(filePath, header=None)
df.columns = ["date", "time", "sensor", "value", "rawLabel"]

df["timestamp"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), format="mixed")
df = df.sort_values("timestamp").reset_index(drop=True)

print(df.head(10))
print(df["rawLabel"].dropna().unique()[:10])


# %% Parse raw label into (activity, marker)
labelPattern = re.compile(r'^(?P<activity>[A-Za-z_]+?)(?:="(?P<marker>begin|end)")?$')

def parseLabel(raw):
    if pd.isna(raw):
        return None, None
    match = labelPattern.match(str(raw).strip())
    if not match:
        return None, None
    return match.group("activity"), match.group("marker")


# %% Rebuild a label for EVERY sensor row
# Rows between a begin and its end carry no label, so we track the active activities.
stack = []        # currently running activities (supports overlaps)
isAway = False
activities = []

for raw in df["rawLabel"]:
    activity, marker = parseLabel(raw)

    if activity == "Leave_Home":
        isAway = True
    elif activity == "Enter_Home":
        isAway = False

    if marker == "begin":
        if activity in stack:
            stack.remove(activity)
        stack.append(activity)

    # Pick the activity for this row
    if isAway:
        current = "Away"
    elif activity and marker is None:
        current = activity          # plain label row
    elif stack:
        current = stack[-1]         # most recently started activity
    else:
        current = None

    activities.append(current)

    if marker == "end" and activity in stack:
        stack.remove(activity)

df["activity"] = activities
df["label"] = df["activity"].map(lambda a: "Away" if a == "Away" else labelMap.get(a, "Other")).fillna("Other")
df["labelId"] = df["label"].map(classToId)


# %% Sanity checks
print(df["label"].value_counts())
print("\nUnmapped raw activities:",
      sorted(set(a for a in df["activity"].dropna().unique() if a not in labelMap and a != "Away")))
print(df[["timestamp", "sensor", "value", "rawLabel", "activity", "label", "labelId"]].head(20))


# %% Save
cleanDf = df[["timestamp", "sensor", "value", "label", "labelId"]]
cleanDf.to_csv(outputPath / "hh101_clean.csv", index=False)