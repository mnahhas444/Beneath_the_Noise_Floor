# ==============================================================================
# build_beissinger_events.py
# Event-level Beissinger files for the republic-level (Stage 2) analysis.
#
# Michael Nahhas, 2026-10-10
#
# Input:  Data/Data_Sources/disagg.sovieteventdata.zip (Beissinger, PROTEST.xls and RIOTS.xls)
# Output (in ./output):
#   beissinger_protest_events.csv  - demonstrations, 1 Jan 1987 - 31 Dec 1991, one row per event
#   beissinger_violent_events.csv  - mass violent events, same window
#
# Republic labels keep Beissinger's spelling (RSFSR, Azerbaidzhan, Moldavia, ...). Three label typos are fixed,
# exactly as in build_ussr_daily.py: Moscow -> RSFSR, Moldova -> Moldavia, Georgians -> Georgia.
# How to run: python build_beissinger_events.py [RAW_DIR]
# ==============================================================================

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else next(p / "Data" / "Data_Sources" for p in HERE.parents if (p / "Data" / "Data_Sources").exists())
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(exist_ok=True)

ZIP, SHA = "disagg.sovieteventdata.zip", "d14bf412ab5b2e96d484e98f52d51619b455bec99255277f47cc556c616b4998"
path = RAW_DIR / ZIP
got = hashlib.sha256(path.read_bytes()).hexdigest()
print(f"[0] {ZIP}: checksum {'OK' if got == SHA else 'MISMATCH ' + got}")

LABEL_FIXES = {"Moscow": "RSFSR", "Moldova": "Moldavia", "Georgians": "Georgia"}
KEEP = {
    "PROTEST.XLS": ["STARTDATE", "DURATION", "PLACENAME", "PROVINCE", "PROVNUMBER", "REPUBLIC", "PARTIC", "SECFLAG",
                    "DEMAND1", "DEMAND2", "DEMAND3", "DEMAND4", "DEMAND5", "NATTARGET", "LOC1TARGET",
                    "SOURCE1", "SOURCE2", "SOURCE3"],
    "RIOTS.XLS": ["STARTDATE", "DURATION", "PLACENAME", "PROVINCE", "PROVNUMBER", "REPUBLIC", "EVENTTYPE", "TOTALPART",
                  "CAUSE1", "CAUSE2", "CAUSE3", "NATTARGET", "LOC1TARGET", "DEATHSNUM", "SOURCE1", "SOURCE2", "SOURCE3"],
}
OUTNAME = {"PROTEST.XLS": "beissinger_protest_events.csv", "RIOTS.XLS": "beissinger_violent_events.csv"}

with zipfile.ZipFile(path) as z:
    for key, cols in KEEP.items():
        name = [n for n in z.namelist() if n.upper().endswith(key)][0]
        df = pd.read_excel(io.BytesIO(z.read(name)))
        df = df[(df["STARTDATE"] >= "1987-01-01") & (df["STARTDATE"] <= "1991-12-31")][cols].copy()
        df["REPUBLIC"] = df["REPUBLIC"].replace(LABEL_FIXES)
        df = df.sort_values("STARTDATE", kind="stable")
        df.to_csv(OUT_DIR / OUTNAME[key], index=False, lineterminator="\n")
        print(f"[1] {OUTNAME[key]}: {len(df)} events; republics: {df['REPUBLIC'].nunique()}")
print("Done.")
