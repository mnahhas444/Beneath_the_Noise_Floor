# ==============================================================================
# build_ussr_daily.py
# Builds the USSR daily panel (1 Jan 1979 - 31 Dec 1991) used in the aggregate (Stage 1) analysis.

# Michael Nahhas, 2026-10-05; updated 2026-10-10 and 2026-10-12

# Outputs (in ./output):
#   USSR_daily_1979_1991.csv  - one row per calendar day
#   CODEBOOK.csv              - every column with a short description
#   PROVENANCE_sha256.csv     - checksum of each raw file used


# How to run:
#   conda env create -f ../environment.yml   (exact versions)
#   or: pip install pandas numpy xlrd openpyxl
#   python build_ussr_daily.py [RAW_DIR]

# RAW_DIR (default: the nearest Data/Data_Sources folder above this one, i.e. Writing_Sample/Data/Data_Sources) needs the five raw files listed in RAW_FILES below. I don't redistribute them. Download them from the original sources:
#   Beissinger, Soviet demonstrations and mass violent events, 1987-1992
#     https://mbeissinger.scholar.princeton.edu/demonstrations-and-mass-violent-events-ussr-1987-1992

#   Phoenix event data v1.3.0 (Cline Center, Illinois Data Bank IDB-2796521)

#     BBC Summary of World Broadcasts, New York Times, and Wall Street Journal files

#   Mass Mobilization v16 (Clark & Regan, Harvard Dataverse, doi:10.7910/DVN/HTTWYL)


# The script checks each file against its SHA-256 checksum before using it, so you'll know right away if you have a different version than I used.

# Which columns correspond to which channel:
#   Domestic mobilization (exit from within)  beis_domestic_n
#   Centre-republic legal                     swb_legal_all_n
#   Bloc relations (exit from below)          swb_bloc_all_n
#   SWB daily output (exposure)               swb_volume
#   Second observer (NYT + WSJ)               nytwsj_*, nytwsj_volume
#   Restricted Phoenix domestic series        swb_domestic_restricted_n
#   Mobilization self-excitation (Hawkes)     beis_demos_n
#   Large demonstrations only (robustness)    beis_demos_large_n
#   All-country SWB hard events (hard-share)  swb_world_hard_n

# Column names follow source_channel_measure_unit:
#   source   swb, nytwsj (Phoenix); beis (Beissinger); mm (Mass Mobilization)
#   measure  all, coop (cooperation), verbal (verbal conflict), material (material conflict), hard
#   unit     _n = daily count, _rate = per 1,000 events from that source that day


# Raw files are never changed, nothing is interpolated, and days with no source output are not coded as zeroes, but as missing.
# ==============================================================================

import hashlib
import io
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)


## 0. Setup and raw file checks ##

HERE = Path(__file__).resolve().parent
RAW_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else next(p / "Data" / "Data_Sources" for p in HERE.parents if (p / "Data" / "Data_Sources").exists())
HAND_DIR = HERE / "hand_coded"
OUT_DIR = HERE / "output"

for folder in (RAW_DIR, HAND_DIR):
    if not folder.exists():
        sys.exit(f"Missing folder: {folder}")
OUT_DIR.mkdir(exist_ok=True)

START, END = "1979-01-01", "1991-12-31"
DAYS = pd.date_range(START, END, freq="D")

# file name, SHA-256 of the version I used
RAW_FILES = {
    "beissinger": ("disagg.sovieteventdata.zip",
                   "d14bf412ab5b2e96d484e98f52d51619b455bec99255277f47cc556c616b4998"),
    "swb":        ("PhoenixBLN-SWB_1979-2019.csv",
                   "2fe423eeecd3233d24fe444073d0cc68c0495ba49af95999239f46e2bae06714"),
    "nyt":        ("PhoenixNYT_1945-2005.csv",
                   "36f8abf471de066fc905f7ae6f940f59bea0e1c48a8860b172d10d02c4c842f4"),
    "wsj":        ("PhoenixWSJ_1945-2006.csv",
                   "ddff0b1411f86c2745a299177401751fe468b0d03aa47909c4f994efbc136afe"),
    "mass_mob":   ("mmALL_073120_csv.csv",
                   "5906226e24c9892482b0b9133b0b36519e5f7b833b036c7c2fab8bba6e431a9d"),
}

provenance = []


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def raw_file(key):
    """Find a raw file and check it against the expected checksum."""
    name, expected = RAW_FILES[key]
    path = RAW_DIR / name
    if not path.exists():
        sys.exit(f"Missing raw file: {path}")
    got = sha256(path)
    provenance.append({"key": key, "file": name, "sha256": got,
                       "expected": expected, "match": got == expected})
    status = "OK" if got == expected else f"MISMATCH ({got})"
    print(f"[0] {name}: checksum {status}")
    return path


## 1. Phoenix channels ##

# Each event gets a channel based on (a) what role each side's country plays and (b) what type of actor each side is.

#   domestic_core     movement actors inside the USSR
#   domestic_periph   movement actors in a union republic or bloc state
#   legal             Soviet central state <-> union-republic state  (centre-republic legal)
#   bloc              Soviet central state <-> bloc state            (bloc relations)
#   bloc_rival        bloc state <-> rival (USA, China)
#   rival             Soviet central state <-> rival; descriptive only, not an early-warning channel

# Country roles come from hand_coded/actor_roles.csv. The bloc is the Warsaw Pact states plus Mongolia.

# Actor types:
#   state     = GOV, MIL, JUD, COP, SPY, LEG (legislature), ELI (political elites), UAF (unidentified armed forces), or blank (country-level actor)
#   movement  = REB, OPP, CVL, EDU, LAB (labor)

#   everything else (general public, religious, ethnic, media, business, etc.) is excluded.

roles = pd.read_csv(HAND_DIR / "actor_roles.csv", dtype=str)
ROLE = dict(zip(roles["code"], roles["role"]))

STATE = {"GOV", "MIL", "JUD", "COP", "SPY", "LEG", "ELI", "UAF", ""}
MOVEMENT = {"REB", "OPP", "CVL", "EDU", "LAB"}
PERIPHERY = {"republic", "bloc"}

CHANNELS = ["domestic_core", "domestic_periph", "legal",
            "bloc", "bloc_rival", "rival"]
EW_CHANNELS = CHANNELS[:5]              # the early-warning channels (no "rival")
RIVALS = {"usa": {"USA"}, "chn": {"CHN"}}

# Event types (Phoenix quad classes): 1-2 cooperation, 3 verbal conflict, 4 material conflict. "hard" events are ones a news source reports whether or
# not it wants to: material conflict except protest (CAMEO 14), plus formal state acts (054 diplomatic recognition, 057 formal agreement, 161 cut
# diplomatic ties, 163 sanctions/embargo, 166 expel or withdraw). Hard events are only used for the hard-event share check.

MEASURES = {"all": None, "coop": ["1", "2"], "verbal": ["3"], "material": ["4"]}
HARD_CODES = ["054", "057", "161", "163", "166"]

PHOENIX_COLS = ["story_date", "source_root", "target_root", "source_agent",
                "target_agent", "countryname", "quad_class", "source", "target",
                "code", "root_code", "source_others", "target_others"]


def actor_type(agent):
    if agent in STATE:
        return "state"
    if agent in MOVEMENT:
        return "movement"
    return "other"


def country_role(code, location):
    # If Phoenix didn't parse a country for the actor, fall back on where the event happened.
    if isinstance(code, str) and code:
        key = code
    elif isinstance(location, str):
        key = location
    else:
        key = ""
    return ROLE.get(key, "other")


def assign_channel(role_s, type_s, role_t, type_t):
    # Movement events first: a movement actor in the USSR, a republic, or the bloc
    movement_roles = set()
    if type_s == "movement" and role_s in {"core"} | PERIPHERY:
        movement_roles.add(role_s)
    if type_t == "movement" and role_t in {"core"} | PERIPHERY:
        movement_roles.add(role_t)
    if movement_roles:
        return "domestic_core" if "core" in movement_roles else "domestic_periph"

    # Otherwise both sides have to be state actors
    if type_s != "state" or type_t != "state":
        return None
    pair = {role_s, role_t}
    if pair == {"core", "republic"}:
        return "legal"
    if pair == {"core", "bloc"}:
        return "bloc"
    if pair == {"bloc", "rival"}:
        return "bloc_rival"
    if pair == {"core", "rival"}:
        return "rival"
    return None


def label_channels(ev):
    labels = []
    for row in ev[["source_root", "target_root", "source_agent",
                   "target_agent", "countryname"]].itertuples(index=False):
        role_s = country_role(row.source_root, row.countryname)
        role_t = country_role(row.target_root, row.countryname)
        labels.append(assign_channel(role_s, actor_type(row.source_agent),
                                     role_t, actor_type(row.target_agent)))
    return pd.Series(labels, index=ev.index)


def load_phoenix(key):
    ev = pd.read_csv(raw_file(key), dtype=str, usecols=PHOENIX_COLS)
    ev["date"] = pd.to_datetime(ev["story_date"], format="%m/%d/%Y", errors="coerce")
    ev = ev[(ev["date"] >= START) & (ev["date"] <= END)].copy()

    # "GEO" located in the USA is the state of Georgia, not the Georgian SSR
    for side in ("source_root", "target_root"):
        us_georgia = (ev[side] == "GEO") & (ev["countryname"] == "USA")
        ev.loc[us_georgia, side] = "GEO_US"
    ev = ev.fillna({"source_agent": "", "target_agent": ""})

    # Daily output of this source across ALL countries, counted before dropping duplicates. Used as the exposure / rate denominator.
    volume = ev.groupby("date").size().reindex(DAYS, fill_value=0)
    # All-country hard events that day (same definition as measure_mask below), for the hard-event share check
    hard_all = (ev["quad_class"].eq("4") & ev["root_code"].ne("14")) | ev["code"].str[:3].isin(HARD_CODES)
    world_hard = ev[hard_all].groupby("date").size().reindex(DAYS, fill_value=0)

    # Fix 1: Phoenix writes Soviet-republic actors as "USR" + republic code (+ actor type), e.g. USRUKR or USRGEOGOV, and leaves the country and type
    # fields blank. I set the country to the republic and the type to the trailing code. (Checked against the Phoenix/PETRARCH2 actor dictionary.)
    for side in ("source", "target"):
        root, agent = f"{side}_root", f"{side}_agent"
        is_usr = (ev[side].str.match(r"^USR[A-Z]{3}", na=False)
                  & (ev[root].isna() | ev[root].eq("")))
        ev.loc[is_usr, root] = ev.loc[is_usr, side].str[3:6]

        trailing = ev[side].str[6:9].fillna("")
        # Phoenix treats LEG and PPL here as country-level, so leave the type blank
        trailing = trailing.where(~trailing.isin(["LEG", "PPL"]), "")
        fill = is_usr & ev[agent].eq("")
        ev.loc[fill, agent] = trailing[fill]

    n_usr = (ev["source"].str.match("^USR", na=False).sum()
             + ev["target"].str.match("^USR", na=False).sum())

    # Fix 2: when an actor string has more than one code (e.g. ARMUNRCVL), Phoenix leaves the type blank and lists the codes in *_others. A blank
    # type would otherwise count as the state itself. I take the first code that isn't a status marker (UNR = unrecognized state, OCC = occupied,
    # used for the Baltics) or a country code.
    skip = {"UNR", "OCC"} | set(ev["source_root"].dropna()) | set(ev["target_root"].dropna())

    def first_type(codes):
        for c in codes:
            if c and c not in skip:
                return c
        return ""

    n_filled = 0
    for side in ("source", "target"):
        agent = f"{side}_agent"
        other = ev[f"{side}_others"].fillna("").str.split(";").apply(first_type)
        fill = ev[agent].eq("") & other.ne("")
        ev.loc[fill, agent] = other[fill]
        n_filled += int(fill.sum())

    # Drop exact duplicates within the source
    n_before = len(ev)
    ev = ev.drop_duplicates(["date", "source", "target", "code"])
    ev["channel"] = label_channels(ev)

    print(f"[1] {key}: {n_usr} USR republic actors recoded, "
          f"{n_filled} blank actor types filled from *_others")
    print(f"[1] {key}: {n_before} events, {n_before - len(ev)} duplicates dropped")
    print(f"[1] {key}: by channel: {ev['channel'].value_counts().to_dict()}")
    return ev, volume, world_hard


def measure_mask(ev, measure):
    if measure == "hard":
        material_not_protest = ev["quad_class"].eq("4") & ev["root_code"].ne("14")
        state_act = ev["code"].str[:3].isin(HARD_CODES)
        return material_not_protest | state_act
    if MEASURES[measure] is None:
        return pd.Series(True, index=ev.index)
    return ev["quad_class"].isin(MEASURES[measure])


def daily_count(ev, mask, no_output):
    n = ev[mask].groupby("date").size().reindex(DAYS, fill_value=0).astype(float)
    n[no_output] = np.nan        # no source output that day
    return n


def build_series(ev, volume, tag):
    """Daily counts (_n) and rates per 1,000 source events (_rate) by channel."""
    no_output = (volume == 0).values
    denom = volume.replace(0, np.nan).astype(float)
    cols = {}

    masks = {ch: ev["channel"] == ch for ch in CHANNELS}
    for name, codes in RIVALS.items():
        masks[f"rival_{name}"] = ((ev["channel"] == "rival")
                                  & (ev["source_root"].isin(codes) | ev["target_root"].isin(codes)))

    for ch, mask in masks.items():
        for measure in ["all", "coop", "verbal", "material", "hard"]:
            if measure == "hard" and ch.startswith("rival"):
                continue
            n = daily_count(ev, mask & measure_mask(ev, measure), no_output)
            cols[f"{tag}_{ch}_{measure}_n"] = n
            cols[f"{tag}_{ch}_{measure}_rate"] = 1000 * n / denom

    # Restricted domestic series (robustness check for the synchrony test):
    # movement events, conflict only (quads 3-4), located in the USSR or a union republic. (Until 12 Oct 2026 this
    # also admitted events located in bloc states, which mixed bloc-state protest into a Soviet domestic series.)
    inside = ev["countryname"].isin({c for c, r in ROLE.items() if r in ("core", "republic")})
    restricted = (ev["channel"].isin(["domestic_core", "domestic_periph"])
                  & ev["quad_class"].isin(["3", "4"]) & inside)
    n = daily_count(ev, restricted, no_output)
    cols[f"{tag}_domestic_restricted_n"] = n
    cols[f"{tag}_domestic_restricted_rate"] = 1000 * n / denom

    # Pooled counts over the early-warning channels, for the hard-event share check
    pooled = ev["channel"].isin(EW_CHANNELS)
    for measure in ["all", "hard"]:
        cols[f"{tag}_pooled_{measure}_n"] = daily_count(ev, pooled & measure_mask(ev, measure), no_output)

    cols[f"{tag}_volume"] = volume.astype(int)
    return cols


# Primary observer: SWB alone
swb, swb_volume, swb_world_hard = load_phoenix("swb")

# Second observer: NYT + WSJ. A WSJ channel event is dropped if NYT has an event with the same source and target countries and the same root code
# within 2 days either way (the NYT event is kept).

nyt, nyt_volume, _ = load_phoenix("nyt")
wsj, wsj_volume, _ = load_phoenix("wsj")

for ev in (nyt, wsj):
    ev["src_key"] = ev["source_root"].replace("", np.nan).fillna(ev["source"])
    ev["tgt_key"] = ev["target_root"].replace("", np.nan).fillna(ev["target"])

wsj_channel = wsj[wsj["channel"].notna()].reset_index()
nyt_keys = nyt[["date", "src_key", "tgt_key", "root_code"]].drop_duplicates()
matches = wsj_channel.merge(nyt_keys, on=["src_key", "tgt_key", "root_code"], suffixes=("", "_nyt"))
close = (matches["date"] - matches["date_nyt"]).abs() <= pd.Timedelta(days=2)
wsj_dupes = matches.loc[close, "index"].unique()
print(f"[1] WSJ events duplicating an NYT event (within 2 days): "
      f"{len(wsj_dupes)} of {len(wsj_channel)} dropped")

nytwsj = pd.concat([nyt, wsj.drop(index=wsj_dupes)], ignore_index=True)

phoenix = pd.DataFrame({**build_series(swb, swb_volume, "swb"),
                        **build_series(nytwsj, nyt_volume + wsj_volume, "nytwsj")}, index=DAYS)
phoenix["swb_world_hard_n"] = swb_world_hard.astype(float).where(swb_volume > 0)   # missing on no-output days
del swb, nyt, wsj, nytwsj, wsj_channel, matches


## 2. Beissinger ##

# Daily demonstrations and mass violent events by start date, 1987-1991.

with zipfile.ZipFile(raw_file("beissinger")) as z:
    names = z.namelist()
    protest_file = [n for n in names if n.upper().endswith("PROTEST.XLS")][0]
    riot_file = [n for n in names if n.upper().endswith("RIOTS.XLS")][0]
    demos = pd.read_excel(io.BytesIO(z.read(protest_file)))
    violent = pd.read_excel(io.BytesIO(z.read(riot_file)))

# A few republic labels in the source are typos
LABEL_FIXES = {"Moscow": "RSFSR", "Moldova": "Moldavia", "Georgians": "Georgia"}
REPUBLIC_CODES = {
    "RSFSR": "RUS", "Ukraine": "UKR", "Belorussia": "BLR", "Uzbekistan": "UZB",
    "Kazakhstan": "KAZ", "Georgia": "GEO", "Azerbaidzhan": "AZE", "Lithuania": "LTU",
    "Moldavia": "MDA", "Latvia": "LVA", "Kirgizia": "KGZ", "Tadzhikistan": "TJK",
    "Armenia": "ARM", "Turkmenia": "TKM", "Estonia": "EST",
}

for df in (demos, violent):
    df["republic"] = df["REPUBLIC"].replace(LABEL_FIXES).map(REPUBLIC_CODES)
    df["date"] = pd.to_datetime(df["STARTDATE"])
    assert df["republic"].notna().all(), "unmapped republic label"

demos["PARTIC"] = pd.to_numeric(demos["PARTIC"], errors="coerce")
large_cut = demos["PARTIC"].quantile(2 / 3)    # top third by participation (4,000)

beis_days = pd.date_range("1987-01-01", "1991-12-31", freq="D")


def per_day(df):
    return df.groupby("date").size().reindex(beis_days, fill_value=0).astype(int)


# Violence aimed at the state (central Soviet institutions, or the participants' own republic or local institutions) counts as exit from within. Ethnic,
# inter-republic, and property violence are all excluded.
state_targeted = (violent["NATTARGET"] == "Y") | violent["LOC1TARGET"].isin(["R", "L", "Y"])

beis = {
    "beis_demos_n": per_day(demos),
    "beis_demos_large_n": per_day(demos[demos["PARTIC"] >= large_cut]),
    "beis_violent_n": per_day(violent),
    "beis_violent_state_n": per_day(violent[state_targeted]),
}
# Domestic mobilization channel for the synchrony test. The Hawkes test uses beis_demos_n.
beis["beis_domestic_n"] = beis["beis_demos_n"] + beis["beis_violent_state_n"]

# Demonstrations by republic (exploratory)
for code in REPUBLIC_CODES.values():
    beis[f"beis_demos_{code.lower()}_n"] = per_day(demos[demos["republic"] == code])

beis = pd.DataFrame(beis, index=beis_days)
print(f"[2] Beissinger: {len(demos)} demonstrations, {len(violent)} violent events; "
      f"large = {large_cut:.0f}+ participants")


## 3. Mass Mobilization (cross-check only) ##

# Anti-government protests of 50+ people, 1990-2020. Only a handful are coded to the USSR or a union republic in 1990-91, and some are misattributed (e.g.
# Sofia and Warsaw coded as USSR), so this is a cross-check. Left unfiltered; missing before 1990.

mm = pd.read_csv(raw_file("mass_mob"), low_memory=False)
SOVIET_UNITS = ["USSR", "Ukraine", "Belarus", "Uzbekistan", "Kazakhstan", "Georgia",
                "Azerbaijan", "Lithuania", "Moldova", "Latvia", "Kyrgyzstan",
                "Tajikistan", "Armenia", "Turkmenistan", "Estonia"]
mm = mm[mm["year"].isin([1990, 1991]) & mm["country"].isin(SOVIET_UNITS)
        & (mm["protest"] == 1)].copy()
mm["date"] = pd.to_datetime(dict(year=mm["startyear"], month=mm["startmonth"],
                                 day=mm["startday"]), errors="coerce")

mm_daily = mm.groupby("date").size().reindex(DAYS, fill_value=0).astype(float)
mm_daily[DAYS < "1990-01-01"] = np.nan
xchk = pd.DataFrame({"mm_protests_n": mm_daily}, index=DAYS)
print(f"[3] Mass Mobilization: {len(mm)} USSR/republic protests, 1990-91")


## 4. Hand-coded markers ##

# Sovereignty declarations, centre signals (including the repression episodes), and republic election / seating dates. These are compiled from secondary
# sources; each file lists its source per row.

def date_markers(df, col):
    counts = pd.to_datetime(df[col]).value_counts()
    return counts.reindex(DAYS, fill_value=0).astype(int)


sovereignty = pd.read_csv(HAND_DIR / "sovereignty_declarations.csv")
signals = pd.read_csv(HAND_DIR / "centre_signals.csv")
elections = pd.read_csv(HAND_DIR / "republic_elections_1990.csv")

markers = {
    "marker_sovereignty_any": date_markers(sovereignty, "date"),
    "marker_sovereignty_ssr": date_markers(sovereignty[sovereignty["level"] == "SSR"], "date"),
}
for sig_type in sorted(signals["type"].unique()):
    markers[f"marker_signal_{sig_type}"] = date_markers(signals[signals["type"] == sig_type], "date")
markers["marker_republic_election"] = date_markers(elections, "anchor_election")
markers["marker_republic_seating"] = date_markers(elections, "anchor_seating")
markers = pd.DataFrame(markers, index=DAYS)


## 5. Merge and flags ##

su = pd.DataFrame(index=DAYS).join(phoenix).join(beis).join(xchk).join(markers)
su.index.name = "date"

no_swb = su["swb_volume"].eq(0)
not_sunday = su.index.dayofweek != 6
christmas = (((su.index.month == 12) & (su.index.day >= 24))
             | ((su.index.month == 1) & (su.index.day <= 2)))

flags = pd.DataFrame({
    "flag_sunday": (su.index.dayofweek == 6).astype(int),          # SWB doesn't publish on Sundays
    "flag_swb_no_output": no_swb.astype(int),                      # any day with no SWB output
    "flag_swb_christmas_week": (no_swb & christmas & not_sunday).astype(int),
    "flag_swb_other_no_output": (no_swb & ~christmas & not_sunday).astype(int),  # UK bank holidays primarily
    "flag_nytwsj_no_output": su["nytwsj_volume"].eq(0).astype(int),
    "flag_nyt_post1991_pipeline": (su.index >= "1991-01-01").astype(int),  # NYT coding changes 1 Jan 1991
    "flag_beis_coverage": ((su.index >= "1987-01-01") & (su.index <= "1991-12-31")).astype(int),
}, index=su.index)
su = pd.concat([su, flags], axis=1)

# Sanity checks
swb_cols = [c for c in su.columns if c.startswith("swb_") and c != "swb_volume"]
assert su.loc[no_swb, swb_cols].isna().all().all(), "SWB no-output days should be missing"
assert su.index.is_unique and su.index.is_monotonic_increasing, "date index broken by merge"

# "\n" line endings so the file is byte-identical on Windows, Mac, and Linux
su.to_csv(OUT_DIR / "USSR_daily_1979_1991.csv", lineterminator="\n")
print(f"[5] USSR daily panel: {su.shape[0]} days x {su.shape[1]} columns")


## 6. Codebook and provenance ##

SOURCE_NAMES = {
    "swb": "Phoenix SWB (primary observer)",
    "nytwsj": "Phoenix NYT + WSJ (second observer; WSJ events duplicating an NYT event within 2 days dropped)",
}
CHANNEL_NAMES = {
    "domestic_core": "domestic, core: movement actors inside the USSR",
    "domestic_periph": "domestic, periphery: movement actors in a union republic or bloc state",
    "legal": "centre-republic legal: Soviet central state <-> union-republic state",
    "bloc": "bloc relations: Soviet central state <-> bloc state",
    "bloc_rival": "bloc-rival: bloc state <-> USA or China",
    "rival": "rival: Soviet central state <-> USA or China (descriptive only)",
    "rival_usa": "rival, USA only (descriptive only)",
    "rival_chn": "rival, China only (descriptive only)",
}
MEASURE_NAMES = {
    "all": "all events",
    "coop": "cooperation (quads 1-2)",
    "verbal": "verbal conflict (quad 3)",
    "material": "material conflict (quad 4)",
    "hard": "hard events (quad 4 minus protest, plus codes 054/057/161/163/166)",
}
OTHER_NOTES = {
    "beis_demos_n": "Beissinger demonstrations by start date, 1987-1991. Used for the Hawkes self-excitation test.",
    "beis_demos_large_n": "Beissinger demonstrations with 4,000+ participants (top third), 1987-1991. Robustness for the Hawkes test.",
    "swb_world_hard_n": "All-country SWB hard events that day (quad 4 minus protest, plus codes 054/057/161/163/166), before duplicate removal. Input to the hard-event share check.",
    "beis_violent_n": "All Beissinger mass violent events by start date, 1987-1991.",
    "beis_violent_state_n": "Beissinger violent events aimed at central Soviet or own-republic/local "
                            "institutions (NATTARGET = Y or LOC1TARGET = R, L, Y), 1987-1991.",
    "beis_domestic_n": "Demonstrations + state-targeted violent events, 1987-1991. "
                       "Domestic mobilization channel for the synchrony test.",
    "mm_protests_n": "Cross-check only: Mass Mobilization v16 protests coded to the USSR or a union republic, "
                     "by start date, 1990-91 (missing before 1990). Unfiltered; some rows misattributed.",
    "marker_sovereignty_any": "Hand-coded: sovereignty declarations that day (any level).",
    "marker_sovereignty_ssr": "Hand-coded: union-republic (SSR) sovereignty declarations that day.",
    "marker_republic_election": "Hand-coded: republic election anchor dates (decisive round), 1990.",
    "marker_republic_seating": "Hand-coded: republic legislature first-session (seating) dates, 1990.",
    "flag_sunday": "1 = Sunday (SWB does not publish).",
    "flag_swb_no_output": "1 = no SWB output that day; all swb_ columns except swb_volume are missing.",
    "flag_swb_christmas_week": "1 = no SWB output, 24 Dec - 2 Jan, not a Sunday.",
    "flag_swb_other_no_output": "1 = no SWB output on another weekday (mostly UK bank holidays).",
    "flag_nytwsj_no_output": "1 = no NYT or WSJ output that day; nytwsj_ columns except nytwsj_volume are missing.",
    "flag_nyt_post1991_pipeline": "1 = on or after 1 Jan 1991, when the NYT coding pipeline changes.",
    "flag_beis_coverage": "1 = inside Beissinger coverage (1987-1991).",
}


def describe(col):
    if col in OTHER_NOTES:
        return OTHER_NOTES[col]
    if col.startswith("beis_demos_"):
        return f"Beissinger demonstrations in {col.split('_')[2].upper()} by start date, 1987-1991 (exploratory)."
    if col.startswith("marker_signal_"):
        return f"Hand-coded centre signal that day: {col[len('marker_signal_'):].replace('_', ' ')}."

    src, rest = col.split("_", 1)                 # Phoenix columns: source_channel_measure_unit
    source = SOURCE_NAMES[src]
    missing = f"Missing on days with no output (flag_{src}_no_output)."
    if rest == "volume":
        name = "SWB" if src == "swb" else "NYT + WSJ"
        return f"All Phoenix events coded from {name} that day, all countries (exposure / rate denominator)."
    body, unit = rest.rsplit("_", 1)
    kind = "Daily count" if unit == "n" else f"Daily rate per 1,000 source events (denominator {src}_volume)"
    if body == "domestic_restricted":
        return (f"{kind}, {source}. Restricted domestic series (robustness): movement events, "
                f"conflict only (quads 3-4), located in the USSR or a union republic. {missing}")
    if body.startswith("pooled_"):
        measure = body.split("_")[1]
        return (f"{kind} of {MEASURE_NAMES[measure]}, {source}, pooled over the five early-warning channels. "
                f"Input to the hard-event share check (pooled_hard / pooled_all). {missing}")
    channel, measure = body.rsplit("_", 1)
    return f"{kind}, {source}. Channel: {CHANNEL_NAMES[channel]}. Measure: {MEASURE_NAMES[measure]}. {missing}"


codebook = pd.DataFrame([{"variable": c, "nonmissing": int(su[c].notna().sum()),
                          "description": describe(c)} for c in su.columns])
codebook.to_csv(OUT_DIR / "CODEBOOK.csv", index=False, lineterminator="\n")
pd.DataFrame(provenance).drop_duplicates("key").to_csv(OUT_DIR / "PROVENANCE_sha256.csv", index=False, lineterminator="\n")

# Quick look at the raw rows around Vilnius, January 1991
pd.set_option("display.width", 220)
check_cols = ["beis_demos_n", "beis_demos_ltu_n", "swb_volume", "swb_legal_all_n",
              "swb_legal_all_rate", "swb_domestic_periph_all_n",
              "nytwsj_domestic_periph_all_n", "flag_swb_no_output", "marker_signal_repression"]
print("\n[6] Vilnius, Jan 1991:")
print(su.loc["1991-01-10":"1991-01-18", check_cols].to_string())
print(f"\nDone. Files written to {OUT_DIR}")
