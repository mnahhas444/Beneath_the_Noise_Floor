# ==============================================================================
# build_francisco.py
# Event-level file from Francisco's European Protest and Coercion Data, for the bloc-state and Western-control
# series used in the appendix (event-data cautions) and the bloc-to-republic check.
#
# Michael Nahhas, 2026-10-10; action classes revised 2026-10-12
#
# Input:  Data/Data_Sources/Francisco/*.txt (raw files, unmodified; checksums in SHA256SUMS.txt)
# Output: output/francisco_events.csv, one row per coded event (days with "no event" dropped)
#
# Fields kept: country, file, date, action, protester, target, agent, location, linked_date, n_protesters,
# arrests, injuries, killed, n_state. Added:
#   act    action with Francisco's begin/end/death suffixes removed (-b, -e, -nd, -wd; also written _b, _e) and
#          spelling variants merged (see SPELLING)
#   kind   protest / violence / exit / coercion / concession / regime / other, from the codebook's definitions
#          (see the sets below). "violence" is armed or terror action (bombs, arson, shootings, assassinations,
#          hostage-taking); it is kept apart from protest so the Western controls' terrorism does not count as
#          protest. Acts not listed are "other".
#   episode_start  1 for the first day of an episode. Francisco codes ongoing events (strikes, occupations,
#          hunger strikes, vigils) once per day; rows with the same country, act, protester and location on
#          dates <= 2 days apart form one episode. Analyses that count episodes use episode_start == 1.
# How to run: python build_francisco.py [RAW_DIR]
# ==============================================================================

import csv
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW_DIR = (Path(sys.argv[1]) if len(sys.argv) > 1 else next(p / "Data" / "Data_Sources" for p in HERE.parents if (p / "Data" / "Data_Sources").exists())) / "Francisco"
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(exist_ok=True)

FILES = ["GDR80-90", "Poland84-85", "Poland86-87", "Poland88-89", "Hungary80-95", "Czechoslovakia80-89",
         "Bulgaria80-89", "Romania80-95", "Austria80-95", "Netherlands80-95", "FRG84-86", "FRG87-89"]
COUNTRY = {"GDR": "GDR", "Poland": "Poland", "Hungary": "Hungary", "Czechoslovakia": "Czechoslovakia",
           "Bulgaria": "Bulgaria", "Romania": "Romania", "Austria": "Austria", "Netherlands": "Netherlands", "FRG": "FRG"}

# Kinds, following the codebook definitions of each action
PROTEST = {"demonstration", "occupation", "strike", "hunger strike", "rally", "obstruction", "petition", "symbolic",
           "march", "mobilization", "boycott", "general strike", "slowdown", "vigil", "riot", "vandalism",
           "confrontation", "ultimatum", "commemoration", "civil disobedience", "motorcade", "fight", "suicide",
           "threat", "disrupt", "declare", "break in", "trespass", "refusal", "protest", "appeal", "adaptation"}
VIOLENCE = {"bomb", "arson", "attack", "sabotage", "assassination", "assault", "hostage", "shooting", "murder",
            "hijack", "terror", "kneecapping", "gunfight", "robbery"}
EXIT = {"exit", "defection"}
COERCION = {"arrest", "trial", "convict", "preclude", "preempt", "harass", "deployment", "repression", "raid",
            "expulsion", "deport", "extradite", "ouster", "blockade", "lockout", "dismiss", "censor", "commitment",
            "fine", "proscribe", "torture", "confiscate", "search", "seizure", "intervention", "beating", "force",
            "force-fed", "curfew", "execution", "exclusion", "transfer", "denial", "martial law", "suspend"}
CONCESSION = {"accede", "negotiation", "offer", "release", "agreement", "impeachment", "withdrawal"}
REGIME = {"resign", "regime transition", "unraveling", "dissolution", "election", "free elections", "coup"}
# Spelling and form variants in the raw files -> codebook term
SPELLING = {"harassment": "harass", "preemption": "preempt", "preclusion": "preclude", "dismissed": "dismiss",
            "dismissal": "dismiss", "censorship": "censor", "search/seizure": "seizure", "oust": "ouster",
            "deploy": "deployment", "extradition": "extradite", "resignation": "resign", "mobilize": "mobilization",
            "fighting": "fight", "battle": "fight", "v vigil": "vigil", "threat/warning": "threat", "warning": "threat",
            "declaration": "declare", "demostration": "demonstration", "peitition": "petition",
            "delay appeal": "appeal"}

sums = dict(line.split()[::-1] for line in (RAW_DIR / "SHA256SUMS.txt").read_text().splitlines())


def parse_date(s):
    s = s.strip()
    if not s:
        return pd.NaT
    if re.fullmatch(r"\d{5}(\.0)?", s):                       # Excel serial date (Romania file)
        return pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(float(s)))
    if "/" in s:
        return pd.to_datetime(s, format="%m/%d/%Y")
    return pd.to_datetime(s, format="%d-%b-%y")


rows = []
for f in FILES:
    raw = (RAW_DIR / f"{f}.txt").read_bytes()
    ok = hashlib.sha256(raw).hexdigest() == sums[f"{f}.txt"]
    text = raw.decode("latin-1")
    lines = text.splitlines()
    delim = "\t" if "\t" in lines[0] else ","
    n = 0
    for p in csv.reader(lines[1:], delimiter=delim, quotechar='"'):
        p = [x.strip().strip('"') for x in p] + [""] * 20
        if not p[2]:                                           # "no event" day
            continue
        rows.append(dict(country=COUNTRY[re.match(r"[A-Za-z]+", f).group()], file=f, date=parse_date(p[0]),
                         action=p[2], protester=p[3], target=p[4], agent=p[5], location=p[8],
                         linked_date=p[10], n_protesters=p[12], arrests=p[13], injuries=p[14], killed=p[15],
                         n_state=p[17]))
        n += 1
    print(f"[1] {f}: checksum {'OK' if ok else 'MISMATCH'}, {n} events")

ev = pd.DataFrame(rows)
assert ev["date"].notna().all(), "unparsed date"
ev["act"] = ev["action"].str.lower().str.strip().str.replace(r"[-_](b|e|nd|wd)$", "", regex=True).str.strip()
ev["act"] = ev["act"].replace(SPELLING)
ev["kind"] = np.select([ev.act.isin(PROTEST), ev.act.isin(VIOLENCE), ev.act.isin(EXIT), ev.act.isin(COERCION),
                        ev.act.isin(CONCESSION), ev.act.isin(REGIME)],
                       ["protest", "violence", "exit", "coercion", "concession", "regime"], "other")

# Episode starts
ev = ev.sort_values(["date"], kind="stable").reset_index(drop=True)
key = ev.country + "|" + ev.act + "|" + ev.protester.str.lower() + "|" + ev.location.str.lower()
last, start = {}, []
for k, t in zip(key, ev.date):
    prev = last.get(k)
    start.append(int(prev is None or (t - prev).days > 2))
    last[k] = t
ev["episode_start"] = start

ev.to_csv(OUT_DIR / "francisco_events.csv", index=False, lineterminator="\n", date_format="%Y-%m-%d")
print(f"[2] francisco_events.csv: {len(ev)} events, {ev.episode_start.sum()} episode starts")
print(ev.groupby("country").size().to_dict())
print("by kind:", ev.kind.value_counts().to_dict())
print("acts classed as other:", ev[ev.kind == "other"].act.value_counts().to_dict())
