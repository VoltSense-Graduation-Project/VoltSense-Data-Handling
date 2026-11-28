# VoltSense: Data Handling

**Exploration, quality assessment, preprocessing, and windowing of smart-home sensor data for activity recognition.**

This repository is the data-preparation stage of **VoltSense**, a graduation project on understanding household activities from sensor data to enable intelligent home automation. It turns raw, event-based smart-home logs into clean, labeled, fixed-window datasets that are ready for machine learning, and documents the decisions and trade-offs made along the way.

---

## Table of Contents

- [What's in this repo](#whats-in-this-repo)
- [Repository structure](#repository-structure)
- [Datasets](#datasets)
- [The main pipeline: Aruba windowing](#the-main-pipeline-aruba-windowing)
- [Output format](#output-format)
- [Analysis of the processed data](#analysis-of-the-processed-data)
- [Window size and gap-handling experiment](#window-size-and-gap-handling-experiment)
- [Other scripts](#other-scripts)
- [Getting started](#getting-started)
- [Things to keep in mind](#things-to-keep-in-mind)
- [Documentation](#documentation)

---

## What's in this repo

| Stage | What it does | Where |
| --- | --- | --- |
| **Explore and assess** | Documents the available datasets and checks missing values, duplicates, outliers, and categorical consistency | `Datasets_Report.pdf`, `Scripts/classes/DataAnalyzer.py` |
| **Label consolidation** | Collapses 50 raw activity names (with `begin`/`end` markers) into 7 general classes | `Scripts/ArubaProcess.py`, `Aruba_Dataset__...Preprocessing.pdf` |
| **Windowing and features** | Converts irregular sensor events into 60-second windows with labels, per-sensor state/count features, and time features | `Scripts/ArubaProcess.py` |
| **Dataset analysis** | Class balance, label purity, run lengths, transitions, hourly patterns, split sanity checks | `Scripts/analyzeArubaProcessed.py`, `ArubaWindowed/analysis/` |
| **Design experiment** | Compares window sizes and strategies for handling unlabeled gaps | `Scripts/windowGapExperiment.py`, `WindowGap/` |
| **ADL task datasets** | Merges per-participant files into one CSV per task and fixes file encodings | `Scripts/adl_noerror_processing.py`, `Scripts/adl_interweave_processing.py` |

---

## Repository structure

```
VoltSense-Data-Handling/
├── Scripts/
│   ├── ArubaProcess.py              # Main pipeline: labels -> windows -> features -> split
│   ├── analyzeArubaProcessed.py     # Quality and distribution analysis of the windowed data
│   ├── windowGapExperiment.py       # Window size x gap-handling comparison
│   ├── adl_noerror_processing.py    # Merge ADL (no errors) files per task + quality report
│   ├── adl_interweave_processing.py # Fix UTF-16 encodings, merge interweaved ADL files per task
│   └── classes/
│       └── DataAnalyzer.py          # DataQualityAnalyzer class
│
├── ArubaWindowed/
│   └── analysis/                    # Generated reports (CSV) and plots (PNG)
│
├── WindowGap/                       # Results of the window/gap experiment (CSV)
│   ├── window_gap_summary.csv
│   ├── window_gap_per_file.csv
│   └── gap_lengths_minutes.csv
│
├── Datasets_Report.pdf                                          # Overview of all datasets
├── Aruba_Dataset__Raw_Activity_Labels_Classification__Preprocessing.pdf  # Label grouping rationale
├── raw lables.txt                                               # Raw activity labels found per household
└── .gitignore
```

> **Note:** The raw data (`Data/`) and most generated output (`ArubaWindowed/*.csv`, `Adl-NoError-Processed/`, `Adl-Interweave-Processed/`, ...) are git-ignored. You need to supply the raw datasets yourself; see [Getting started](#getting-started).

---

## Datasets

`Datasets_Report.pdf` describes the five smart-home datasets considered for the project:

| # | Dataset | Summary |
| --- | --- | --- |
| 1 | **ADL Activities, No Errors** | 20 participants performing 5 activities of daily living (phone call, wash hands, cook, eat, clean). Files are named `participant.task.csv`. |
| 2 | **ADL Activities, With Errors** | Same structure and tasks as above, but participants make specific mistakes (wrong number dialed, water or burner left on, medicine container forgotten, dishes cleaned without water). |
| 3 | **Interweaved ADL Activities** | Same general structure, with 8 additional tasks interwoven with the primary ones (fill medication dispenser, watch DVD, water plants, answer the phone, prepare birthday card, prepare soup, clean, choose outfit). |
| 4 | **Multi-Resident ADL Activities** | 26 pairs of participants performing 15 tasks. Each record includes sensor, state, resident ID, and activity ID; the last two columns repeat when both residents act at once. |
| 5 | **Main Daily Life Activities** | Sensor data from 189 homes over 2007 to 2024, with labeled activity data for 82 homes and 34 distinct labeled activities. |

**Sensors** (common across the datasets): PIR motion detectors (`M01`-`M51`), item-use sensors (`I01`-`I08`), door sensors (`D01`-`D12`), water sensors (`AD1-A`/`AD1-B`), a burner sensor (`AD1-C`), a phone-use sensor (`P01`), and temperature sensors (`T01`-`T03`).

The **windowing pipeline** in this repo currently targets the labeled long-term daily-life data (the scripts refer to it as `Aruba`): **65 files** across four file-prefix groups (`hh`: 25, `tm`: 25, `mn`: 8, `rw`: 7), totalling roughly **4.9 million one-minute windows (about 82,000 hours)** after processing.

---

## The main pipeline: Aruba windowing

`Scripts/ArubaProcess.py` is the core of the repo. For every labeled event file it:

1. **Loads and sorts events** (`date`, `time`, `sensor`, `value`, `rawLabel`) into a single timestamp, dropping rows with unparseable times.
2. **Parses raw labels** such as `Bathe="begin"` into an activity name and a begin/end marker.
3. **Builds event-level class codes.** It tracks which activities are currently active, with an **Away** state that overrides everything between a leave event and an enter event. Plain labels (no begin/end) stay active until the next labeled row. Events with no active activity are marked as a gap.
4. **Maps 50 raw activities to 7 classes:**

   | ID | Class | Examples of raw activities |
   | --- | --- | --- |
   | 0 | Other | `Enter_Home`, `Morning_Meds`, `Evening_Meds`, `Housekeeping`, `Staff_Enter` |
   | 1 | Sleeping | `Go_To_Sleep`, `Sleep`, `Sleep_Out_Of_Bed`, `Wake_Up` |
   | 2 | Working | `Work`, `Work_At_Desk`, `Work_At_Table`, `Work_On_Computer` |
   | 3 | Away | `Leave_Home`, `Step_Out`, `Single_Leave`, `Single_Step_Out` |
   | 4 | Kitchen | `Cook*`, `Eat*`, `Drink`, `Wash_*_Dishes`, `Put_Groceries_Away` |
   | 5 | Relaxing | `Watch_TV`, `Read`, `Relax`, `Exercise`, `Phone`, `Pet_Activity`, `Sew` |
   | 6 | Hygiene | `Bathe`, `Shower`, `Toilet`, `Dress`, `Groom`, `Personal_Hygiene` |

   Activities missing from the mapping are treated as `Other` and reported at the end of the run. The full rationale is in the label-classification PDF.
5. **Builds fixed 60-second windows.** Each window's label is the class that covered the most time within it (`labelShare` records how dominant it was).
6. **Handles gaps.** Partial first/last windows (covered less than 50%) are dropped. Unlabeled windows take the previous class for **up to 60 minutes**; longer gaps are dropped, and a new `sequenceId` starts after each hole so downstream models never treat separated stretches as continuous.
7. **Extracts features** per window (see below).
8. **Splits chronologically within each file:** 70% train, 15% validation, 15% test.
9. Writes `<file>_windowed.csv` plus a `processing_summary.csv` with per-file statistics.

### Configuration

All parameters sit at the top of the script:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `windowSec` | `60` | Window length in seconds |
| `maxFillMinutes` | `60` | Longest unlabeled gap that inherits the previous class |
| `minCoverage` | `0.5` | Minimum event coverage for edge windows to be kept |
| `maxSinceEventMinutes` | `1440` | Cap for `minutesSinceLastEvent` |
| `trainFrac` / `valFrac` | `0.70` / `0.15` | Chronological split fractions (rest is test) |
| `groups` | `hh, mn, rw, tm` | File prefixes to process |
| `maxFiles` | `None` | Set to a small number for a quick test run |

---

## Output format

Each `*_windowed.csv` contains one row per kept window:

| Column(s) | Description |
| --- | --- |
| `timestamp` | Window start time |
| `label`, `labelId` | Class name and numeric ID (0-6) |
| `labelShare` | Fraction of the window covered by the chosen class (1.0 = fully pure) |
| `gapFilled` | `1` if the label was forward-filled across an unlabeled gap |
| `sequenceId` | Increments whenever dropped windows break the timeline |
| `split` | `train`, `val`, or `test` |
| `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` | Cyclical time-of-day and day-of-week encodings |
| `totalEvents` | Binary-sensor events inside the window |
| `minutesSinceLastEvent` | Minutes since the last binary-sensor event (capped at 1440) |
| `<sensor>_state` | Last known value of each sensor at the end of the window, carried forward through quiet windows |
| `<sensor>_count` | Number of events from each binary sensor inside the window |

Binary values (`ON`/`OFF`, `OPEN`/`CLOSE`, `PRESENT`/`ABSENT`) are mapped to 1/0. A sensor counts as binary if most of its values are binary; other numeric sensors (for example temperature) keep their raw value.

---

## Analysis of the processed data

`Scripts/analyzeArubaProcessed.py` reads all windowed files and writes reports to `ArubaWindowed/analysis/`:

| Report | File |
| --- | --- |
| Per-file sanity checks (sorting, duplicate timestamps, NaNs, dead sensors, sequences) | `file_overview.csv` |
| Class distribution (overall and by file group) and inverse-frequency class weights | `class_distribution.csv`, `class_distribution_by_group.csv`, `class_weights.csv` |
| Class balance across train/val/test | `split_distribution.csv` |
| How much of each window the label really covers | `label_purity.csv` |
| How long each class lasts, with flags for suspiciously long runs (> 72 h) | `run_lengths.csv` |
| Class-to-class transitions | `transition_matrix.csv` / `.png` |
| Feature behavior per class | `feature_by_class.csv` |
| Class share by hour of day | `class_by_hour.csv` / `.png` |

### Class distribution (all files, 60 s windows)

| Class | Windows | Hours | Share |
| --- | ---: | ---: | ---: |
| Away | 1,894,777 | 31,580 | 38.48% |
| Sleeping | 1,448,893 | 24,148 | 29.42% |
| Relaxing | 666,896 | 11,115 | 13.54% |
| Hygiene | 368,672 | 6,145 | 7.49% |
| Kitchen | 294,456 | 4,908 | 5.98% |
| Working | 207,726 | 3,462 | 4.22% |
| Other | 42,648 | 711 | 0.87% |

The data is strongly imbalanced (largest to smallest class is roughly 44:1). Inverse-frequency class weights, ready for a loss function, are in `class_weights.csv` (for example `Other` 16.49, `Working` 3.39, `Kitchen` 2.39, `Away` 0.37).

<p align="center">
  <img src="ArubaWindowed/analysis/class_distribution.png" width="48%" alt="Class distribution">
  <img src="ArubaWindowed/analysis/class_by_hour.png" width="48%" alt="Class share by hour of day">
</p>
<p align="center">
  <img src="ArubaWindowed/analysis/transition_matrix.png" width="48%" alt="Transition matrix between classes">
</p>

Other observations from the generated reports:

- **Label purity is high.** Median `labelShare` is 1.0 for every class; `Other` (7.1%) and `Hygiene` (4.1%) have the most mixed windows.
- **Activities differ a lot in duration.** Median run lengths: Sleeping about 98 min, Away about 81 min, Relaxing 21 min, Working 14 min, Kitchen 9 min, Hygiene 7 min, Other 3 min.
- **Sleeping vs. Away are both "quiet"** (median minutes since last event: about 27 vs. about 34), so models will likely lean on time of day and door sensors to tell them apart.
- **Chronological splits drift.** Because each file is split by time, class shares shift between splits (for example Away is about 36% in train vs. about 46% in test; Sleeping about 31% vs. about 25%).

---

## Window size and gap-handling experiment

Before settling on 60-second windows and a 60-minute fill cap, `Scripts/windowGapExperiment.py` compared:

- **Window sizes:** 10, 30, 60, 120, 300 seconds
- **Gap strategies:** `other` (every gap becomes `Other`), `drop` (remove gap windows), `ffill_60min`, `ffill_180min` (carry the previous class forward up to the cap; anything longer becomes `Other`)

Results are in `WindowGap/`:

- `window_gap_summary.csv`: class distribution per window size and strategy
- `window_gap_per_file.csv`: the same, per file
- `gap_lengths_minutes.csv`: length of every annotation gap (about 160,000 gaps), useful for choosing the fill cap

Key takeaways from the summary:

- About **9.5%** of the timeline has no annotation, regardless of window size.
- Window size barely changes the overall class mix; **gap handling changes it a lot.** Treating every gap as `Other` inflates that class to about 10.1%, versus about 0.7% when gaps are dropped, about 3.4% with a 60-minute fill, and about 2.1% with a 180-minute fill.

---

## Other scripts

### `adl_noerror_processing.py`
Reads the ADL (no errors) files, concatenates all participants for each task into one DataFrame, adds a `Task` column, prints a data-quality report, and saves one CSV per task to `Adl-NoError-Processed/`.

### `adl_interweave_processing.py`
Converts interweaved ADL files from UTF-16 to UTF-8 where needed, then merges them per task (columns: `date`, `time`, `sensor`, `message`), prints a quality report, and saves to `Adl-Interweave-Processed/`. The final cell (handling the `interwoven files` subfolder) only sets up paths and is not finished yet.

### `classes/DataAnalyzer.py`
`DataQualityAnalyzer` provides reusable quality checks:

- `assess_completeness()`: missing values and completeness rate, per column
- `assess_dataTypes()`: column data types
- `assess_duplicates()`: duplicate row count and percentage
- `detect_outliers()`: IQR-based outliers (falls back to mean ± 3σ when IQR is zero)
- `assess_categorical_consistency()`: unique values and top-10 value counts
- `generate_quality_report()`: all of the above in one dictionary

---

## Getting started

### 1. Clone

```bash
git clone https://github.com/VoltSense-Graduation-Project/VoltSense-Data-Handling.git
cd VoltSense-Data-Handling
```

### 2. Create an environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install pandas numpy matplotlib jupyter
```

`matplotlib` is optional; without it the analysis script skips the PNG plots.

### 3. Add the raw data

The `Data/` folder is not tracked. Place the datasets at the paths the scripts expect (relative to the repo root):

```
Data/
├── Aruba/labeled/                       # *.csv files starting with hh, mn, rw, tm
├── adl_noerror/adl_noerror/             # participant.task.csv files
└── adl_interweave/adl_interweave/       # participant.task.csv files
```

Labeled Aruba files are headerless CSVs with the columns `date, time, sensor, value, rawLabel`.

### 4. Run the scripts

Run scripts **from inside the `Scripts/` folder**, since paths (`../Data`, `../ArubaWindowed`) and the `classes` import are relative to it. The files use `# %%` cell markers, so they also work as notebooks in VS Code or Jupyter.

```bash
cd Scripts
python ArubaProcess.py            # windowing + features + split -> ../ArubaWindowed/*.csv
python analyzeArubaProcessed.py   # reports and plots            -> ../ArubaWindowed/analysis/
python windowGapExperiment.py     # window/gap comparison        -> ../WindowGap/
python adl_noerror_processing.py
python adl_interweave_processing.py
```

For a quick test of the main pipeline, set `maxFiles = 3` in `ArubaProcess.py`.

---

## Things to keep in mind

- **Sensor columns differ between files.** Files contain anywhere from 5 to 35 sensors, so `*_state` / `*_count` columns are not identical across files. Align columns (for example fill missing sensors with 0) before pooling files for training.
- **Very long single-class runs** (for example Sleeping up to about 1,090 h and Away up to about 413 h in a single run) probably come from missing `end` / `Enter_Home` markers in the raw annotations. The analysis script flags runs longer than 72 hours so they can be reviewed.
- **Splits are per-file and chronological**, which avoids leakage between train and test within a household but means class proportions differ by split. Check `split_distribution.csv` before training.
- **`windowGapExperiment.py` describes its `other` mode as the earlier approach.** The current pipeline (`ArubaProcess.py`) uses a 60-minute forward fill and drops longer gaps.

---

## Documentation

- [`Datasets_Report.pdf`](Datasets_Report.pdf): overview of the five datasets, tasks, file structures, and sensor types.
- [`Aruba_Dataset__Raw_Activity_Labels_Classification__Preprocessing.pdf`](Aruba_Dataset__Raw_Activity_Labels_Classification__Preprocessing.pdf): how the raw activity labels are grouped into the seven target classes and why.
- [`raw lables.txt`](raw%20lables.txt): the raw activity labels observed per household.

---

## Project status

Development in progress as part of the **VoltSense Graduation Project**. Exploration, quality assessment, and preprocessing are being refined iteratively.
