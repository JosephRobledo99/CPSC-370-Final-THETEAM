"""Build data/history.json from registrar CSV exports (e.g. Fall2026.csv, Spring2026.csv).

Usage:  python tools/build_history.py Spring2026.csv Fall2026.csv [--backtest]

Privacy: instructor names / IDs are NEVER written. Output holds only course-level and unit-level
aggregates (time-block frequencies, building affinity, day/time-of-day shares).
Only Active, in-person ('P'), timed meeting rows are used.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data" / "history.json"
DAYCOLS = [("M", "M"), ("T", "T"), ("W", "W"), ("R", "Th"), ("F", "Fri"), ("S", "S"), ("U", "Su")]
UNITS = {"SBE", "CES", "COPA", "CHBS", "CFMA", "CHSS", "COS", "SOC", "SOP", "SENG", "SOL"}


def course_key(subject, catalog):
    return re.sub(r"[^A-Z0-9]", "", f"{subject}{catalog}".upper())


def load(path):
    try:
        d = pd.read_csv(path)
    except UnicodeDecodeError:
        d = pd.read_csv(path, encoding="latin-1")
    d = d[(d["Class Stat"] == "Active") & (d["Mode"] == "P") & d["Start Time"].notna() & d["End Time"].notna()].copy()
    mins = lambda s: (lambda t: t.dt.hour * 60 + t.dt.minute)(pd.to_datetime(s, format="%I:%M%p"))
    d["st"], d["en"] = mins(d["Start Time"]), mins(d["End Time"])
    d = d[(d.st > 0) & (d.en > d.st)].copy()  # drop 00:00 placeholders / bad rows
    d["days"] = d.apply(lambda r: "".join(k for k, c in DAYCOLS if pd.notna(r[c])), axis=1)
    d = d[d["days"] != ""].copy()
    hm = lambda m: f"{m // 60:02d}:{m % 60:02d}"
    d["sig"] = d["days"] + "|" + d["st"].map(hm) + "-" + d["en"].map(hm)
    d["key"] = [course_key(s, c) for s, c in zip(d["Subject"], d["Catalog"])]
    d["bldg"] = d["Bldng/Room"].fillna("").astype(str).str.split().str[0].fillna("")
    d.loc[d["bldg"].isin(["NaN", "TBA", "ONLINE", "OFF"]), "bldg"] = ""
    d["unit"] = d["Acad Group"]
    return d


def norm(counter, top=None):
    """Counter -> {item: freq/max_freq} (mode = 1.0)."""
    if not counter:
        return {}
    items = counter.most_common(top)
    mx = items[0][1]
    return {k: round(v / mx, 3) for k, v in items}


def build(frames):
    d = pd.concat(frames, ignore_index=True)
    by_course = defaultdict(Counter)
    for k, s in zip(d["key"], d["sig"]):
        by_course[k][s] += 1
    course_bldg = defaultdict(Counter)
    for k, b in zip(d["key"], d["bldg"]):
        if b:
            course_bldg[k][b] += 1
    units = {}
    for u, g in d.groupby("unit"):
        if u not in UNITS:
            continue
        bl = g[g["bldg"] != ""]["bldg"]
        units[u] = {
            "n_meetings": int(len(g)),
            "block_freq": norm(Counter(g["sig"]), 60),
            "building_freq": norm(Counter(bl), 12),
            "friday_share": round(float(g["days"].str.contains("F").mean()), 3),
            "early_share": round(float((g.st < 540).mean()), 3),
            "late_share": round(float((g.en > 1080).mean()), 3),
        }
    return {
        "_comment": "Aggregates from registrar exports. No instructor names/IDs. Advisory only.",
        "terms": len(frames),
        "course_patterns": {k: norm(c, 6) for k, c in by_course.items()},
        "course_buildings": {k: norm(c, 3) for k, c in course_bldg.items()},
        "global_block_freq": norm(Counter(d["sig"]), 80),
        "units": units,
    }


def backtest(hist_df, target_df, label):
    """How often does history (built from hist_df only) contain the block a course actually used in target_df?"""
    h = build([hist_df])
    gb = list(h["global_block_freq"])
    tgt = target_df[target_df["unit"].isin(UNITS)]
    seen = tgt[tgt["key"].isin(h["course_patterns"])]
    r = {"label": label, "target_meetings": len(tgt), "with_course_history": f"{len(seen) / len(tgt):.0%}"}
    for k in (1, 3):
        hit = sum(s in list(h["course_patterns"][key])[:k] for key, s in zip(seen["key"], seen["sig"]))
        r[f"course_top{k}_hit"] = f"{hit / max(1, len(seen)):.0%}"
    for k in (5, 15):  # unit-level prior (what every course falls back to)
        hit = sum(s in list(h["units"][u]["block_freq"])[:k] for u, s in zip(tgt["unit"], tgt["sig"]) if u in h["units"])
        r[f"unit_top{k}_blocks_hit"] = f"{hit / len(tgt):.0%}"
    r["global_top15_hit"] = f"{sum(s in gb[:15] for s in tgt['sig']) / len(tgt):.0%}"
    return r


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    frames = [load(a) for a in args]
    if "--backtest" in sys.argv and len(frames) == 2:
        for r in (backtest(frames[0], frames[1], f"{args[0]} -> {args[1]}"), backtest(frames[1], frames[0], f"{args[1]} -> {args[0]}")):
            print(json.dumps(r, indent=1))
    else:
        h = build(frames)
        OUT.write_text(json.dumps(h, separators=(",", ":")))
        print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB): {len(h['course_patterns'])} courses, units={sorted(h['units'])}")
