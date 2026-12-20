# %% Imports
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score





# %% Load
df = pd.read_csv("../ArubaWindowed/hh101_windowed.csv", parse_dates=["timestamp"])

classNames = ["Other", "Sleeping", "Working", "Away", "Kitchen", "Relaxing", "Hygiene"]
meta = ["timestamp", "label", "labelId", "labelShare", "gapFilled", "sequenceId", "split"]

cnt  = [c for c in df.columns if c.endswith("_count")]

door = ["OutsideDoor_count"]
mot  = [c for c in cnt if c not in door]

print("Door:", door)
print("Motion:", mot)
assert all(c in df.columns for c in door + mot)

# %%
print([c for c in df.columns if c.endswith("_count")])


# %%
raw = pd.read_csv("../Data/Aruba/labeled/hh101.csv", header=None,
                  names=["date", "time", "sensor", "value", "rawLabel"])
print(raw.groupby("sensor")["value"].agg(lambda s: s.astype(str).unique()[:3]).head(40))

# %% Context features (backward-looking only, computed per sequence)
def addContextFeatures(df, windowMin=1):
    parts = []

    for _, g in df.groupby("sequenceId", sort=False):
        g = g.copy()
        t = np.arange(len(g))

        m = g[mot].to_numpy()
        motionPerWindow = m.sum(1)
        anyM = motionPerWindow > 0
        anyD = g[door].to_numpy().sum(1) > 0

        # location memory: last motion sensor that fired
        lastIdx = pd.Series(np.where(anyM, m.argmax(1), np.nan)).ffill().to_numpy()
        g["lastMotion"] = [mot[int(i)][:-6] if not np.isnan(i) else "none" for i in lastIdx]

        # door memory
        lastDoor = pd.Series(np.where(anyD, t, np.nan)).ffill().to_numpy()
        g["min_since_door"] = np.where(np.isnan(lastDoor), 1440, (t - lastDoor) * windowMin).clip(max=1440)

        cm = np.cumsum(motionPerWindow)
        atDoor = pd.Series(np.where(anyD, cm, np.nan)).ffill().fillna(0).to_numpy()
        g["motion_since_door"] = cm - atDoor

        # rolling activity
        for w in (5, 15, 60, 240):
            g[f"ev_{w}m"] = g["totalEvents"].rolling(w, min_periods=1).sum()

        parts.append(g)

    out = pd.concat(parts).sort_index()
    return pd.get_dummies(out, columns=["lastMotion"], prefix="lastM", dtype=int)

df = addContextFeatures(df)

# %% Optional 3-class target matching what the system acts on
# Sleeping=1 -> 0, Away=3 -> 1, everything else -> 2 (HomeActive)
df["label3"] = df["labelId"].map(lambda i: 0 if i == 1 else 1 if i == 3 else 2)
names3 = ["Sleeping", "Away", "HomeActive"]

# %% Train / evaluate
def run(df, target, names, useContext=True):
    base = [c for c in df.columns if c not in meta + ["label3"]]
    contextCols = [c for c in base if c.startswith(("lastM_", "ev_", "min_since_door", "motion_since_door"))]
    X_cols = base if useContext else [c for c in base if c not in contextCols]

    tr, te = df[df.split == "train"], df[df.split == "test"]

    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                 n_jobs=-1, random_state=0)
    clf.fit(tr[X_cols], tr[target])
    pred = clf.predict(te[X_cols])

    present = sorted(te[target].unique())
    print(classification_report(te[target], pred, labels=list(range(len(names))),
                                target_names=names, zero_division=0))
    print("macro-F1 (all classes):", round(f1_score(te[target], pred, average="macro", zero_division=0), 3))
    print("macro-F1 (classes with >= 100 test windows):",
          round(f1_score(te[target], pred, average="macro", zero_division=0,
                         labels=[i for i in present if (te[target] == i).sum() >= 100]), 3))
    print("Confusion matrix (rows = true):")
    print(pd.DataFrame(confusion_matrix(te[target], pred, labels=list(range(len(names)))),
                       index=names, columns=names))

    # does the error concentrate in gap-filled windows?
    te = te.assign(correct=(pred == te[target].to_numpy()))
    print("\nAccuracy on real labels vs gap-filled:")
    print(te.groupby("gapFilled")["correct"].agg(["mean", "size"]).round(3))
    return clf, X_cols

# %% 7-class: before vs after
print("=== 7-class, no context ===");  run(df, "labelId", classNames, useContext=False)
print("\n=== 7-class, with context ==="); clf7, cols7 = run(df, "labelId", classNames)

# %% 3-class
print("\n=== 3-class, with context ==="); clf3, cols3 = run(df, "label3", names3)

# %% Feature importance
imp = pd.Series(clf7.feature_importances_, index=cols7).sort_values(ascending=False)
print(imp.head(15).round(3))

# %%