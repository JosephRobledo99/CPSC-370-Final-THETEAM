"""Benchmark an agent directory on a realistic envelope.
python tools/bench.py --dir <agent dir> --csv Fall2026.csv --unit COPA [--history path]"""
import argparse, json, os, sys, time
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=str(here.parent)); ap.add_argument("--csv", required=True)
ap.add_argument("--unit", required=True); ap.add_argument("--history", default="")
a = ap.parse_args()
os.environ["LLM_DISABLED"] = "1"
if a.history: os.environ["CPSC370_HISTORY"] = a.history
from make_envelope import make
env, actual = make(a.csv, a.unit)
sys.path.insert(0, a.dir)
import agent
NAMES = {"SBE": "Argyros College of Business and Economics", "SENG": "Fowler School of Engineering", "COPA": "College of Performing Arts",
         "CHBS": "Crean College of Health and Behavioral Sciences", "CHSS": "Wilkinson College of Arts, Humanities, and Social Sciences",
         "COS": "Schmid College of Science and Technology", "CFMA": "Dodge College of Film and Media Arts"}
req = {"protocol_version": "1.0", "request_id": "b", "operation": "generate_schedule", "unit": NAMES.get(a.unit, a.unit), "payload": env}
t = time.time(); r = agent.run_agent(req); dt = time.time() - t
res = r["result"]
slot = {s["timeslot_id"]: s for s in env["timeslots"]}
mins = lambda x: int(x[:2]) * 60 + int(x[3:])
def clash(x, y):
    A, B = slot[x], slot[y]
    return set(A["days"]) & set(B["days"]) and mins(A["start"]) < mins(B["end"]) and mins(B["start"]) < mins(A["end"])
cs = {c["course_id"]: c for c in env["courses"]}; rm = {x["room_id"]: x for x in env["rooms"]}
S = res.get("schedule", []); viol = 0
for e in S:
    if cs[e["course_id"]]["expected_enrollment"] > rm[e["room_id"]]["capacity"]: viol += 1
by = {}
for e in S: by.setdefault(e["room_id"], []).append(e)
for es in by.values():
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            viol += bool(clash(es[i]["timeslot_id"], es[j]["timeslot_id"]))
byi = {}
for e in S:
    i = cs[e["course_id"]]["instructor_id"]
    if i: byi.setdefault(i, []).append(e)
for es in byi.values():
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            viol += bool(clash(es[i]["timeslot_id"], es[j]["timeslot_id"]))
n = len(S)
agree = sum(slot[e["timeslot_id"]] and (e["timeslot_id"] == actual[e["course_id"]][0]) for e in S)
print(json.dumps({"unit": a.unit, "sections": len(env["courses"]), "slots": len(env["timeslots"]), "rooms": len(env["rooms"]),
    "status": r["status"], "seconds": round(dt, 2), "scheduled": n, "unresolved": len(res.get("unresolved", [])), "hard_violations": viol,
    "avg_pref_score": round(sum(e["preference_score"] for e in S) / max(1, n), 3),
    "same_block_as_real": f"{agree / max(1, n):.1%}"}))
