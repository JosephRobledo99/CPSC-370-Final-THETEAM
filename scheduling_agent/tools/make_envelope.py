"""Build a realistic coordinator envelope from a registrar CSV for one unit (for benchmarks/tests).
Instructor IDs are hashed to FAC-xxxxxx; names are dropped. The real historical placement is returned
too, so a benchmark can measure agreement with it."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_history import load  # noqa: E402

hm = lambda m: f"{m // 60:02d}{m % 60:02d}"  # noqa: E731


def make(csv, unit, grid_min_count=3):
    d = load(csv)
    d["room"] = d["Bldng/Room"].fillna("").astype(str).str.strip()
    allg = d.groupby("sig").size()
    u = d[(d["unit"] == unit) & (d["room"] != "") & ~d["room"].str.startswith(("OFF", "NaN", "TBA"))]
    u = u.drop_duplicates("Class Nbr")  # one meeting per section
    sigs = sorted(set(allg[allg >= grid_min_count].index) | set(u["sig"]))
    slots = {}
    for s in sigs:
        days, rng = s.split("|")
        a, b = rng.split("-")
        ids = f"{days}-{a.replace(':', '')}-{b.replace(':', '')}"
        slots[s] = {"timeslot_id": ids, "days": list(days), "start": a, "end": b}
    rooms, courses, actual = {}, [], {}
    for _, r in u.iterrows():
        cap = int(r["Room Cap"]) if r["Room Cap"] > 0 else max(int(r["Enrl Tot"]), 1)
        rooms[r["room"]] = {"room_id": r["room"], "capacity": cap, "features": []}
    for _, r in u.iterrows():
        cid = f"{r['Subject']}-{r['Catalog']}-{int(r['Class Nbr'])}"
        inst = None if r["Instr ID"] != r["Instr ID"] else "FAC-" + hashlib.sha1(str(int(r["Instr ID"])).encode()).hexdigest()[:6]
        enr = min(int(r["Enrl Tot"]), rooms[r["room"]]["capacity"])
        courses.append({"course_id": cid, "title": str(r["Descr"]), "instructor_id": inst, "expected_enrollment": enr,
                        "required_features": [], "preferred_times": [], "avoid_times": [], "conflicts_with": []})
        actual[cid] = (slots[r["sig"]]["timeslot_id"], r["room"], r["sig"])
    env = {"courses": courses, "timeslots": list(slots.values()), "rooms": list(rooms.values()),
           "faculty_constraints": [], "global_constraints": [], "context": {}}
    return env, actual
