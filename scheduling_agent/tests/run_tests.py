"""Offline test-suite: >=12 cases (4 generate, 4 evaluate, 4 repair) + required categories.

Run:  python tests/run_tests.py        (LLM is disabled; tests are deterministic)
Writes evaluation.csv next to agent.py. Uses its OWN independent hard-constraint checker
(minute-level interval maths) so the tests don't just trust core.py.
"""
import csv
import os
import sys
from pathlib import Path

os.environ["LLM_DISABLED"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import agent  # noqa: E402

SLOTS = [
    ("MW-0800", "MW", "08:00", "09:15"), ("MW-1030", "MW", "10:30", "11:45"),
    ("MW-1300", "MW", "13:00", "14:15"), ("TR-1000", "TR", "10:00", "11:15"),
    ("TR-1300", "TR", "13:00", "14:15"), ("F-0900", "F", "09:00", "11:45"),
    ("MW-1000", "MW", "10:00", "11:15"),  # overlaps MW-1030 with a different id
]


def slots():
    return [{"timeslot_id": i, "days": list(d), "start": s, "end": e} for i, d, s, e in SLOTS]


def rooms():
    return [{"room_id": "SWE-150", "capacity": 40, "features": ["computer"]},
            {"room_id": "SWE-201", "capacity": 30, "features": []},
            {"room_id": "SWE-300", "capacity": 100, "features": []}]


def course(cid, inst, enr, feats=(), pref=(), avoid=(), conf=()):
    return {"course_id": cid, "title": cid, "instructor_id": inst, "expected_enrollment": enr,
            "required_features": list(feats), "preferred_times": list(pref),
            "avoid_times": list(avoid), "conflicts_with": list(conf)}


def envelope(courses, fac=None, glob=None, rms=None, sl=None):
    return {"courses": courses, "timeslots": sl or slots(), "rooms": rms or rooms(),
            "faculty_constraints": fac or [], "global_constraints": glob or [], "context": {}}


def req(op, payload, unit="Fowler School of Engineering"):
    return {"protocol_version": "1.0", "request_id": f"t-{op}", "operation": op, "unit": unit,
            "semester": "Fall 2027", "payload": payload}


# ------------------------------------------------------------ independent checker
def _m(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def indep_violations(env, sched):
    sl = {s["timeslot_id"]: s for s in env["timeslots"]}
    rm = {r["room_id"]: r for r in env["rooms"]}
    cs = {c["course_id"]: c for c in env["courses"]}
    fac = {f["instructor_id"]: f for f in env.get("faculty_constraints", [])}

    def clash(a, b):
        A, B = sl[a], sl[b]
        return set(A["days"]) & set(B["days"]) and _m(A["start"]) < _m(B["end"]) and _m(B["start"]) < _m(A["end"])

    v = []
    for e in sched:
        c, r = cs[e["course_id"]], rm.get(e["room_id"])
        if e["timeslot_id"] not in sl or r is None:
            v.append("bad id")
            continue
        if c["expected_enrollment"] > r["capacity"]:
            v.append("cap")
        if not set(c["required_features"]) <= set(r["features"]):
            v.append("feat")
        for u in fac.get(c["instructor_id"], {}).get("unavailable_times", []):
            if u in sl and clash(u, e["timeslot_id"]):
                v.append("fac")
    for i, a in enumerate(sched):
        for b in sched[i + 1:]:
            if clash(a["timeslot_id"], b["timeslot_id"]):
                if a["room_id"] == b["room_id"]:
                    v.append("room")
                ia = cs[a["course_id"]]["instructor_id"]
                if ia is not None and ia == cs[b["course_id"]]["instructor_id"]:  # TBA (None) is not one instructor
                    v.append("inst")
                if b["course_id"] in cs[a["course_id"]]["conflicts_with"] or a["course_id"] in cs[b["course_id"]]["conflicts_with"]:
                    v.append("pair")
    return v


def schema_ok(resp, op):
    if resp.get("status") != "completed" or resp.get("request_id") is None:
        return False
    r = resp["result"]
    need = {"generate_schedule": ("schedule", "unresolved", "summary"),
            "evaluate_change": ("decision", "reason", "impact_score", "alternatives"),
            "repair_schedule": ("schedule", "changes", "change_count", "unresolved", "summary")}[op]
    if not all(k in r for k in need):
        return False
    for e in r.get("schedule", []):
        if not all(k in e for k in ("course_id", "timeslot_id", "room_id", "rationale", "preference_score")):
            return False
    return True


# ------------------------------------------------------------ cases
CASES = []


def case(name, op, tags=()):
    def deco(fn):
        CASES.append((name, op, set(tags), fn))
        return fn
    return deco


def _sched(*rows):
    return [{"course_id": c, "timeslot_id": t, "room_id": r} for c, t, r in rows]


@case("G1 basic feasible", "generate_schedule")
def g1():
    env = envelope([course("C1", "F1", 34, ["computer"], ["MW-1030"]), course("C2", "F2", 25), course("C3", "F1", 20)])
    return env, req("generate_schedule", env), lambda r: len(r["result"]["schedule"]) == 3 and not r["result"]["unresolved"]


@case("G2 capacity + feature", "generate_schedule", ["capfeat"])
def g2():
    env = envelope([course("BIG", "F1", 90), course("CMP", "F2", 38, ["computer"]), course("SM", "F3", 28)])
    def ok(r):
        d = {e["course_id"]: e["room_id"] for e in r["result"]["schedule"]}
        return d.get("BIG") == "SWE-300" and d.get("CMP") == "SWE-150"
    return env, req("generate_schedule", env), ok


@case("G3 instructor + pair conflicts", "generate_schedule", ["conflict"])
def g3():
    env = envelope([course("A", "F1", 20, pref=["MW-1030"], conf=["B"]), course("B", "F2", 20, pref=["MW-1030"]),
                    course("C", "F1", 20, pref=["MW-1000"])])
    return env, req("generate_schedule", env), lambda r: len(r["result"]["schedule"]) == 3


@case("G4 impossible: nothing fits", "generate_schedule", ["impossible", "capfeat"])
def g4():
    env = envelope([course("HUGE", "F1", 500), course("LAB", "F2", 20, ["wet-lab"]), course("OK", "F3", 20)])
    def ok(r):
        u = {x["course_id"] for x in r["result"]["unresolved"]}
        return u == {"HUGE", "LAB"} and len(r["result"]["schedule"]) == 1 and all(x["reason"] for x in r["result"]["unresolved"])
    return env, req("generate_schedule", env), ok


@case("G5 overlapping slot ids (different id, same time)", "generate_schedule", ["conflict", "impossible"])
def g5():
    sl = [{"timeslot_id": "MW-1030", "days": ["M", "W"], "start": "10:30", "end": "11:45"},
          {"timeslot_id": "MW-1000", "days": ["M", "W"], "start": "10:00", "end": "11:15"}]
    env = envelope([course("A", "F1", 20), course("B", "F1", 20)], sl=sl)  # same instructor, only overlapping slots
    return env, req("generate_schedule", env), lambda r: len(r["result"]["schedule"]) == 1 and len(r["result"]["unresolved"]) == 1


def _base_env():
    return envelope([course("C1", "F1", 34, ["computer"], ["MW-1030"], ["MW-0800"]), course("C2", "F2", 25, pref=["TR-1000"]),
                     course("C3", "F3", 20)], fac=[{"instructor_id": "F1", "unavailable_times": ["TR-1300"]}])


_BASE_SCHED = _sched(("C1", "MW-1030", "SWE-150"), ("C2", "TR-1000", "SWE-201"), ("C3", "MW-1300", "SWE-300"))


def _eval(change, env=None):
    env = env or _base_env()
    return env, req("evaluate_change", {**env, "current_schedule": _BASE_SCHED, "proposed_change": change, "reason": "test"})


@case("E1 accept harmless move", "evaluate_change")
def e1():
    env, r = _eval({"course_id": "C3", "new_timeslot_id": "TR-1300", "new_room_id": "SWE-300"})
    return env, r, lambda x: x["result"]["decision"] == "accept"


@case("E2 reject room double-booking + alternatives", "evaluate_change", ["conflict", "alts"])
def e2():
    env, r = _eval({"course_id": "C3", "new_timeslot_id": "TR-1000", "new_room_id": "SWE-201"})
    def ok(x):
        d = x["result"]
        return d["decision"] == "reject" and d["impact_score"] >= 0.8 and len(d["alternatives"]) >= 1
    return env, r, ok


@case("E3 reject too-small room (capacity) + alternatives valid", "evaluate_change", ["capfeat", "alts"])
def e3():
    env, r = _eval({"course_id": "C1", "new_timeslot_id": "MW-1030", "new_room_id": "SWE-201"})
    def ok(x):
        d = x["result"]
        if d["decision"] != "reject":
            return False
        for a in d["alternatives"]:
            sched = [e for e in _BASE_SCHED if e["course_id"] != "C1"] + [{"course_id": "C1", "timeslot_id": a["timeslot_id"], "room_id": a["room_id"]}]
            if indep_violations(env, sched):
                return False
        return len(d["alternatives"]) >= 1
    return env, r, ok


@case("E4 reject instructor unavailable", "evaluate_change", ["conflict"])
def e4():
    env, r = _eval({"course_id": "C1", "new_timeslot_id": "TR-1300", "new_room_id": "SWE-150"})
    return env, r, lambda x: x["result"]["decision"] == "reject"


@case("E5 reject: only a timeslot overlap via different id", "evaluate_change", ["conflict"])
def e5():
    env, r = _eval({"course_id": "C3", "new_timeslot_id": "MW-1000", "new_room_id": "SWE-150"})  # overlaps C1 MW-1030 in SWE-150
    return env, r, lambda x: x["result"]["decision"] == "reject"


@case("R1 room unavailable: one move", "repair_schedule", ["minimal"])
def r1():
    env = _base_env()
    d = {"type": "room_unavailable", "room_id": "SWE-300"}
    def ok(x):
        r = x["result"]
        return r["change_count"] == 1 and r["changes"][0]["course_id"] == "C3"
    return env, req("repair_schedule", {**env, "current_schedule": _BASE_SCHED, "disruptions": [d]}), ok


@case("R2 faculty unavailable: only that course moves", "repair_schedule", ["minimal", "conflict"])
def r2():
    env = _base_env()
    d = {"type": "faculty_unavailable", "instructor_id": "F2", "timeslot_ids": ["TR-1000"]}
    return env, req("repair_schedule", {**env, "current_schedule": _BASE_SCHED, "disruptions": [d]}), \
        lambda x: x["result"]["change_count"] == 1 and x["result"]["changes"][0]["course_id"] == "C2"


@case("R3 capacity drop forces a move to a room that still fits", "repair_schedule", ["capfeat"])
def r3():
    env = _base_env()
    d = {"type": "room_capacity_change", "room_id": "SWE-300", "new_capacity": 10}
    def ok(x):
        r = x["result"]
        return [c["course_id"] for c in r["changes"]] == ["C3"] and not r["unresolved"]
    return env, req("repair_schedule", {**env, "current_schedule": _BASE_SCHED, "disruptions": [d]}), ok


@case("R4 impossible: only computer room lost", "repair_schedule", ["impossible", "capfeat"])
def r4():
    env = _base_env()
    d = {"type": "room_unavailable", "room_id": "SWE-150"}
    def ok(x):
        return [u["course_id"] for u in x["result"]["unresolved"]] == ["C1"]
    return env, req("repair_schedule", {**env, "current_schedule": _BASE_SCHED, "disruptions": [d]}), ok


@case("R5 no-op disruption changes nothing", "repair_schedule", ["minimal"])
def r5():
    env = _base_env()
    d = {"type": "room_unavailable", "room_id": "NOT-USED"}
    return env, req("repair_schedule", {**env, "current_schedule": _BASE_SCHED, "disruptions": [d]}), \
        lambda x: x["result"]["change_count"] == 0


# ------------------------------------------------------------ runner
def helper_checks():
    import core
    assert core.unit_code("Fowler School of Engineering") == "SENG" and core.unit_code("Fowler School of Law") == "SOL"
    assert core.unit_code("Wilkinson College of Arts, Humanities, and Social Sciences") == "CHSS" and core.unit_code("sbe") == "SBE"
    assert core.unit_code("Unknown Unit") is None
    assert core.course_key("CPSC-350-01") == core.course_key("CPSC 350") == "CPSC350"
    h = core.history()  # built from registrar CSVs; must hold aggregates only, never instructor identity
    assert "units" in h and not any("name" in str(k).lower() or "instr" in str(k).lower() for k in h)
    print("PASS helper checks (unit mapping, course key, history schema)")


def main():
    helper_checks()
    rows, passed, completed, schema, hard_total, hard_ok = [], 0, 0, 0, 0, 0
    alt_total = alt_valid = 0
    changes = []
    for name, op, tags, fn in CASES:
        env, request, check = fn()
        resp = agent.run_agent(request)
        done = resp["status"] == "completed"
        completed += done
        sok = schema_ok(resp, op)
        schema += sok
        ok = bool(done and sok and check(resp))
        viol = None
        if done and "schedule" in resp["result"]:
            renv = {**env}
            if op == "repair_schedule":
                import core
                renv = core.apply_disruptions(env, request["payload"]["disruptions"], [])
            viol = indep_violations(renv, resp["result"]["schedule"])
            hard_total += 1
            hard_ok += not viol
            ok = ok and not viol
        if done and op == "evaluate_change":
            for a in resp["result"]["alternatives"]:
                alt_total += 1
                sched = [e for e in _BASE_SCHED if e["course_id"] != request["payload"]["proposed_change"]["course_id"]]
                sched.append({"course_id": request["payload"]["proposed_change"]["course_id"], "timeslot_id": a["timeslot_id"], "room_id": a["room_id"]})
                alt_valid += not indep_violations(env, sched)
        if done and op == "repair_schedule":
            changes.append(resp["result"]["change_count"])
        passed += ok
        rows.append({"case": name, "operation": op, "tags": "|".join(sorted(tags)), "passed": ok,
                     "hard_violations": "" if viol is None else len(viol)})
        print(("PASS " if ok else "FAIL ") + name, "" if ok else resp["result"] if not viol else viol)
    n = len(CASES)
    summary = {"hard_constraint_compliance": f"{100 * hard_ok / max(1, hard_total):.0f}%",
               "task_completion": f"{100 * completed / n:.0f}%", "interface_compliance": f"{100 * schema / n:.0f}%",
               "alternative_validity": f"{100 * alt_valid / max(1, alt_total):.0f}%" if alt_total else "n/a",
               "repair_stability_avg_changes": f"{sum(changes) / max(1, len(changes)):.2f}"}
    print("\n", summary, f"\n {passed}/{n} cases passed")
    with open(ROOT / "evaluation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        f.write("\n")
        for k, v in summary.items():
            f.write(f"# {k},{v}\n")
    return 0 if passed == n else 1


if __name__ == "__main__":
    sys.exit(main())
