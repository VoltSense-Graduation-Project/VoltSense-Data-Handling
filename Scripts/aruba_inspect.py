# %% Imports
from classes.DataAnalyzer import DataQualityAnalyzer
import pandas as pd
from pprint import pprint
from pathlib import Path


# %% Configuration
dataPath = Path("../Data/Aruba/labeled")
outputPath = Path("../Aruba-Processed")

outputPath.mkdir(parents=True, exist_ok=True)


# %% Load and Inspect CSV Files
dataFrames = {}

for filePath in sorted(dataPath.glob("*.csv")):
    fileName = filePath.stem

    try:
        df = pd.read_csv(filePath, header=None)
        dataFrames[fileName] = df

        print(f"\n{'=' * 50}")
        print(f"Dataset: {fileName}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"{'=' * 50}")


    except pd.errors.ParserError as error:
        print(f"\nParser Error in: {fileName}")
        print(error)


# %% Inspect Unique Activity Labels
for fileName, df in dataFrames.items():
    print(f"\nActivity Labels - {fileName}:")

    if 4 in df.columns:
        pprint(sorted(df[4].dropna().unique()))
    else:
        print(f"Column 4 does not exist. Available columns: {df.columns.tolist()}")


# %% Inspect Problematic CSV Files
for filePath in sorted(dataPath.glob("*.csv")):
    try:
        pd.read_csv(filePath, header=None)

    except pd.errors.ParserError:
        print(f"\nProblematic File: {filePath.name}")

        with open(filePath, "r", encoding="utf-8") as file:
            for lineNumber, line in enumerate(file, start=1):
                if 28 <= lineNumber <= 35:
                    print(f"{lineNumber}: {line.rstrip()}")