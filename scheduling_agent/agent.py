"""Chapman Agentic Scheduling Challenge - academic-unit agent.

Entry point:  run_agent(request: dict) -> dict

Architecture (see agent_design.md):
  parse envelope -> deterministic solver / checker (core.py) -> LLM judgment (llm.py, optional,
  chooses only among pre-validated options) -> final hard-constraint validation -> structured response.
"""
from __future__ import annotations

import copy
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import core  # noqa: E402
import llm  # noqa: E402

PROTOCOL_VERSION = "1.0"
RES_KEYS = ("courses", "timeslots", "rooms", "faculty_constraints", "global_constraints", "context")
BUDGET = {"generate_schedule": 150, "evaluate_change": 45, "repair_schedule": 150}  # < provost timeouts
ACCEPT_THRESHOLD = 0.35  # max impact_score at which a hard-valid change is still accepted
CACHE_DIR = HERE / ".cache"
_RAW: dict = {}


# ----------------------------------------------------------------------------- state / cache
def _cache_path(unit):
    return CACHE_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "_", str(unit)) + ".json")


def _load_raw(unit) -> dict:
    if unit in _RAW:
        return _RAW[unit]
    try:
        _RAW[unit] = json.loads(_cache_path(unit).read_text())
    except Exception:
        _RAW[unit] = {}
    return _RAW[unit]


def _save_raw(unit, raw):
    _RAW[unit] = raw
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        _cache_path(unit).write_text(json.dumps(raw))
    except Exception:
        pass  # cache is a convenience (survives reconnects); never fatal


def _merge(unit, payload) -> dict:
    base = copy.deepcopy(_load_raw(unit))
    for k in RES_KEYS:
        if payload.get(k) is not None:
            base[k] = payload[k]
    return base


def _prompt(name):
    return (HERE / "prompts" / name).read_text()


def _assign(schedule) -> dict:
    return {e["course_id"]: (e["timeslot_id"], e["room_id"]) for e in schedule or []}


def _remaining(deadline):
    return deadline - time.time()


# ----------------------------------------------------------------------------- entry point
def run_agent(request: dict) -> dict:
    op = request.get("operation")
    unit = request.get("unit")
    resp = {"protocol_version": request.get("protocol_version", PROTOCOL_VERSION),
            "request_id": request.get("request_id"), "unit": unit,
            "status": "completed", "result": {}, "warnings": [], "errors": []}
    handlers = {"generate_schedule": handle_generate, "evaluate_change": handle_evaluate,
                "repair_schedule": handle_repair}
    if op not in handlers:
        resp.update(status="failed", errors=[f"Unsupported operation: {op!r}"])
        return resp
    deadline = time.time() + BUDGET[op]
    try:
        resp["result"] = handlers[op](request, deadline, resp["warnings"])
    except Exception as e:  # never raise into the connector; report a structured failure
        resp.update(status="failed", errors=[f"{type(e).__name__}: {e}"])
    return resp


# ----------------------------------------------------------------------------- generate_schedule
def handle_generate(req, deadline, warnings):
    p, unit = req.get("payload", {}), req.get("unit")
    raw = {k: p.get(k) for k in RES_KEYS if p.get(k) is not None}
    _save_raw(unit, raw)
    res = core.Resources.from_raw(raw, unit)
    _note_unknown(res, warnings)

    solver = core.Solver(res, deadline - 30)  # leave time for LLM review + validation
    board = core.Board(res)
    failed = solver.place_all(board, list(res.courses), allow_eject=True)
    solver.improve(board)

    notes = _llm_review(res, board, deadline, warnings)

    assign, dropped = core.drop_violators(res, board.a)  # safety net; should be empty
    unresolved = _unresolved(res, [c for c in res.courses if c not in assign], dropped)
    schedule = [_entry(res, c, assign[c], notes) for c in sorted(assign)]
    n, m = len(schedule), len(res.courses)
    summary = (f"All {m} courses scheduled with no hard-constraint violations." if not unresolved else
               f"{n} of {m} courses scheduled with no hard-constraint violations; "
               f"{len(unresolved)} unresolved (see reasons).")
    return {"schedule": schedule, "unresolved": unresolved, "summary": summary}


def _entry(res, cid, place, notes):
    ts, room = place
    rationale = res.explain(cid, ts, room) + ([notes[cid]] if cid in notes else [])
    return {"course_id": cid, "timeslot_id": ts, "room_id": room, "rationale": rationale,
            "preference_score": round(core.clip01(res.score(cid, ts, room)), 2)}


def _unresolved(res, cids, dropped=None):
    return [{"course_id": c, "reason": (dropped or {}).get(c) or res.diagnose(c)} for c in sorted(cids)]


def _note_unknown(res, warnings):
    for g in res.unknown_constraints:
        warnings.append(f"Unrecognised global constraint ignored (not enforced): {json.dumps(g)[:200]}")


def _llm_review(res, board, deadline, warnings) -> dict:
    """LLM picks among pre-validated soft-preference improvements. Returns {course_id: note}."""
    if not llm.available() or _remaining(deadline) < 45:
        return {}
    scored = sorted(((core.clip01(res.score(c, *pl)), c) for c, pl in board.a.items()))
    targets = [c for s, c in scored if s < 0.6][:15]
    if not targets and not res.context:
        return {}
    items = []
    for cid in targets:
        cur = board.a[cid]
        opts = []
        for ts, room, s in res.cands(cid)[:80]:
            if (ts, room) == cur:
                continue
            board.remove(cid)
            free = not board.blockers(cid, ts, room)
            board.place(cid, *cur)
            if free:
                opts.append({"i": len(opts), "timeslot_id": ts, "room_id": room, "score": round(core.clip01(s), 2)})
            if len(opts) == 4:
                break
        c = res.courses[cid]
        items.append({"course_id": cid, "title": c.get("title"), "instructor_id": c.get("instructor_id"),
                      "current": {"timeslot_id": cur[0], "room_id": cur[1], "score": round(core.clip01(res.score(cid, *cur)), 2)},
                      "preferred_times": c.get("preferred_times", []), "avoid_times": c.get("avoid_times", []),
                      "options": opts})
    out = llm.complete_json(_prompt("review_system.txt"),
                            json.dumps({"context": res.context, "courses": items}), timeout=30)
    if not out:
        warnings.append("LLM review unavailable; deterministic preference optimisation only.")
        return {}
    notes, opt_map = {}, {it["course_id"]: it["options"] for it in items}
    for mv in out.get("moves", []):
        cid, ch = mv.get("course_id"), mv.get("choice")
        if cid not in board.a:
            continue
        if isinstance(ch, int) and 0 <= ch < len(opt_map.get(cid, [])):
            o, cur = opt_map[cid][ch], board.a[cid]
            board.remove(cid)
            if not board.blockers(cid, o["timeslot_id"], o["room_id"]):  # re-validate before applying
                board.place(cid, o["timeslot_id"], o["room_id"])
            else:
                board.place(cid, *cur)
        if isinstance(mv.get("note"), str) and mv["note"].strip():
            notes[cid] = mv["note"].strip()[:300]
    return notes


# ----------------------------------------------------------------------------- evaluate_change
def _impact(res, cid, old, new, n_new_viol):
    if n_new_viol:
        return round(min(1.0, 0.8 + 0.05 * n_new_viol), 2)
    try:
        s_old = res.score(cid, *old) if old else 0.5
        s_new = res.score(cid, *new)
    except Exception:
        return 0.5
    moved_ts = bool(old) and new[0] != old[0]
    moved_room = bool(old) and new[1] != old[1]
    return round(min(0.75, 0.6 * max(0.0, s_old - s_new) + 0.1 * moved_ts + 0.05 * moved_room), 2)


def handle_evaluate(req, deadline, warnings):
    p, unit = req.get("payload", {}), req.get("unit")
    raw = _merge(unit, p)
    cur_list = p.get("current_schedule", [])
    if not (raw.get("courses") and raw.get("timeslots") and raw.get("rooms")):
        raw = core.limited_raw(cur_list)
        warnings.append("No resource envelope available; only room/time double-booking could be checked.")
    res = core.Resources.from_raw(raw, unit)
    cur = _assign(cur_list)

    ch = p["proposed_change"]
    cid = ch["course_id"]
    old = cur.get(cid)
    new = (ch.get("new_timeslot_id") or (old[0] if old else None),
           ch.get("new_room_id") or (old[1] if old else None))
    proposed = dict(cur)
    proposed[cid] = new
    before = {core.violation_key(v) for v in core.check_schedule(res, cur)}
    new_viol = [v for v in core.check_schedule(res, proposed) if core.violation_key(v) not in before]
    impact = _impact(res, cid, old, new, len(new_viol))

    accept = not new_viol and impact <= ACCEPT_THRESHOLD
    if accept:
        reason = (f"{cid} can move to {new[0]} in {new[1]} with no hard-constraint violations "
                  f"(preference impact {impact}).")
        return {"decision": "accept", "reason": reason, "impact_score": impact, "alternatives": []}

    if new_viol:
        reason = "Hard-constraint violation: " + "; ".join(v["detail"] for v in new_viol[:3]) + "."
    else:
        reason = (f"Feasible but too costly for the unit: preference impact {impact} exceeds the "
                  f"acceptance threshold {ACCEPT_THRESHOLD}.")
    alts = _alternatives(res, cur, cid, old, new)
    reason, alts = _llm_polish(res, cid, old, new, reason, alts, deadline)
    return {"decision": "reject", "reason": reason, "impact_score": impact,
            "alternatives": [{k: a[k] for k in ("timeslot_id", "room_id", "impact_score", "reason")} for a in alts]}


def _alternatives(res, cur, cid, old, proposed, limit=3):
    if cid not in res.courses:
        return []
    others = core.Board(res, {c: v for c, v in cur.items() if c != cid})
    found = []
    for ts, room, s in res.cands(cid):
        if (ts, room) in (old, proposed) or others.blockers(cid, ts, room):
            continue
        trial = dict(cur)
        trial[cid] = (ts, room)
        if any(cid in v["courses"] for v in core.check_schedule(res, trial)):  # independent re-check
            continue
        imp = _impact(res, cid, old, (ts, room), 0)
        near = 0 if (ts == proposed[0] or room == proposed[1]) else 1
        found.append((imp, near, ts, room, s))
    found.sort()
    out = []
    for imp, _, ts, room, s in found[:limit]:
        cur_s = round(core.clip01(res.score(cid, *old)), 2) if old and old[0] in res.slots else None
        why = ("No hard conflicts; " + (f"preference score {round(core.clip01(s), 2)} vs {cur_s} currently"
                                        if cur_s is not None else f"preference score {round(core.clip01(s), 2)}")
               + (", same room." if old and room == old[1] else "."))
        out.append({"timeslot_id": ts, "room_id": room, "impact_score": imp, "reason": why})
    return out


def _llm_polish(res, cid, old, new, reason, alts, deadline):
    if not alts or not llm.available() or _remaining(deadline) < 28:
        return reason, alts
    payload = {"course": res.courses.get(cid, {}).get("title", cid), "course_id": cid,
               "current": old, "proposed": new, "decision": "reject", "deterministic_reason": reason,
               "alternatives": [{"i": i, **a} for i, a in enumerate(alts)]}
    out = llm.complete_json(_prompt("evaluate_system.txt"), json.dumps(payload), timeout=20, max_tokens=800)
    if not out:
        return reason, alts
    if isinstance(out.get("reason"), str) and out["reason"].strip():
        reason = out["reason"].strip()[:500]
    ar = out.get("alternative_reasons") or {}
    for i, a in enumerate(alts):
        if isinstance(ar.get(str(i)), str) and ar[str(i)].strip():
            a["reason"] = ar[str(i)].strip()[:300]
    order = out.get("order")
    if isinstance(order, list) and sorted(order) == list(range(len(alts))):
        alts = [alts[i] for i in order]
    return reason, alts


# ----------------------------------------------------------------------------- repair_schedule
def handle_repair(req, deadline, warnings):
    p, unit = req.get("payload", {}), req.get("unit")
    raw = _merge(unit, p)
    raw = core.apply_disruptions(raw, p.get("disruptions", []), warnings)
    _save_raw(unit, raw)
    res = core.Resources.from_raw(raw, unit)
    _note_unknown(res, warnings)

    cur = {c: v for c, v in _assign(p.get("current_schedule")).items() if c in res.courses}
    viol = core.check_schedule(res, cur)
    affected, why = set(), {}
    for v in viol:  # greedy cover: move the easiest-to-move course of each violation
        if any(c in affected for c in v["courses"]):
            continue
        victim = max(v["courses"], key=lambda c: (len(res.cands(c)), c))
        affected.add(victim)
        why[victim] = v["detail"]
    fixed = {c: v for c, v in cur.items() if c not in affected}
    board = core.Board(res, fixed)
    to_place = sorted(affected | {c for c in res.courses if c not in cur})

    solver = core.Solver(res, deadline - 5, old=cur)
    failed = solver.place_all(board, to_place, allow_eject=False)  # minimal-change first
    if failed:
        failed = solver.place_all(board, failed, allow_eject=True)  # displace others only if needed

    assign, dropped = core.drop_violators(res, board.a)
    unresolved = _unresolved(res, [c for c in res.courses if c not in assign], dropped)
    changes = []
    for cid in sorted(assign):
        if cur.get(cid) != assign[cid]:
            o = cur.get(cid)
            reason = (why.get(cid) or ("Newly added course placed." if o is None else
                                       "Displaced to free a slot for an affected course.")).rstrip(".") + "."
            changes.append({"course_id": cid, "old_timeslot_id": o[0] if o else None,
                            "old_room_id": o[1] if o else None, "new_timeslot_id": assign[cid][0],
                            "new_room_id": assign[cid][1], "reason": reason})
    notes = {}
    schedule = [_entry(res, c, assign[c], notes) for c in sorted(assign)]
    summary = (f"Schedule repaired with {len(changes)} course(s) moved; {len(unresolved)} unresolved."
               if viol or changes else "No hard-constraint violations after the disruption; no changes needed.")
    return {"schedule": schedule, "changes": changes, "change_count": len(changes),
            "unresolved": unresolved, "summary": summary}
