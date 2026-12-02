"""Deterministic core of the scheduling agent.

Everything in this file is plain Python with no LLM calls. It provides:
  * Resources   - parsed view of a coordinator envelope (courses, slots, rooms, constraints)
  * check_schedule - the hard-constraint checker (the source of truth for validity)
  * Board / Solver - constraint-respecting placement with bounded ejection search
  * apply_disruptions - turns disruption events into updated resources

The LLM layer (agent.py / llm.py) may only *choose among* options produced here, and every
final schedule is re-validated by check_schedule before it is returned.
"""
from __future__ import annotations

import copy
import json
import re
import time
from operator import itemgetter
from pathlib import Path

HERE = Path(__file__).parent

DEFAULT_WEIGHTS = {
    "base": 0.5,          # score of a valid placement with no signals
    "course_pref": 0.2,   # time in course.preferred_times
    "faculty_pref": 0.1,  # time in faculty preferred_times
    "avoid": 0.3,         # time in course.avoid_times (penalty)
    "early": 0.08,        # starts before 09:00 (penalty)
    "late": 0.08,         # ends after 18:00 (penalty)
    "friday": 0.05,       # meets on Friday (penalty)
    "room_fit": 0.1,      # bonus for not wasting a huge room
    "hist_course": 0.06,  # block this course used historically (weak signal: ~20% top-1 hit in backtest)
    "hist_unit": 0.05,    # block is common for this academic unit (stronger: unit top-15 blocks cover ~50%)
    "hist_bldg": 0.03,    # room is in a building historically used by this course/unit
    "hist_global": 0.02,  # block is common university-wide (tie-breaker so unseen blocks aren't picked alphabetically)
}
# Penalties for late/Friday/early are scaled down for units where those times are normal
# (late share ranges 1%..56% across Chapman units): scale = max(PEN_FLOOR, 1 - PEN_K * unit_share).
PEN_K, PEN_FLOOR = 2.0, 0.25

UNIT_CODES = [  # (keyword in unit name, code) - checked in order; a bare code also works
    ("argyros", "SBE"), ("attallah", "CES"), ("performing", "COPA"), ("crean", "CHBS"), ("dodge", "CFMA"),
    ("wilkinson", "CHSS"), ("engineering", "SENG"), ("law", "SOL"), ("schmid", "COS"),
    ("communication", "SOC"), ("pharmacy", "SOP"),
]
_COURSE_RE = re.compile(r"^([A-Za-z]+)[\s_-]*(\d+[A-Za-z]?)")

_PSEUDO = re.compile(r"^([MTWRFSU]+)[-_ ]?(\d{2}):?(\d{2})$")
DAY_ORDER = "MTWRFSU"


# ----------------------------------------------------------------------------- helpers
def _mins(s) -> int:
    h, m = str(s).split(":")[:2]
    return int(h) * 60 + int(m)


def _hhmm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def pseudo_slot(tid):
    """Parse ids like 'TR-1300' into a point-like slot (used when an id isn't in the supplied grid)."""
    m = _PSEUDO.match(str(tid).strip())
    if not m:
        return None
    start = int(m[2]) * 60 + int(m[3])
    return {"id": str(tid), "days": set(m[1]), "start": start, "end": start + 1}


def _overlap(a, b) -> bool:
    return bool(a["days"] & b["days"]) and a["start"] < b["end"] and b["start"] < a["end"]


_SCORE = itemgetter(2)


def clip01(x):
    """Internal scores are unclipped (cheaper); clip only when reporting."""
    return max(0.0, min(1.0, x))


def _as_list(v):
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple, set)) else [v]


def _ids(g: dict, *keys):
    out = []
    for k in keys:
        out += _as_list(g.get(k))
    return out


def _load_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


_HIST_CACHE: dict = {}


def history() -> dict:
    """Historical aggregates (built by tools/build_history.py). Loaded once per process.
    Override path with CPSC370_HISTORY=<file>. Missing/invalid file => empty history (agent still works)."""
    import os
    path = os.environ.get("CPSC370_HISTORY") or str(HERE / "data" / "history.json")
    if path not in _HIST_CACHE:
        h = _load_json(path, {})
        h.setdefault("course_patterns", {})
        h.setdefault("course_buildings", {})
        h.setdefault("units", {})
        h.setdefault("global_block_freq", {})
        h["_bldgs"] = sorted({b for d in list(h["course_buildings"].values()) + [u.get("building_freq", {}) for u in h["units"].values()]
                              for b in d}, key=lambda b: -len(b))
        _HIST_CACHE[path] = h
    return _HIST_CACHE[path]


def unit_code(unit_name):
    n = str(unit_name or "").lower()
    if str(unit_name or "").upper() in {c for _, c in UNIT_CODES}:
        return str(unit_name).upper()
    for kw, code in UNIT_CODES:
        if kw in n:
            return code
    return None


def course_key(course_id):
    m = _COURSE_RE.match(str(course_id))
    return (m[1] + m[2]).upper() if m else str(course_id).upper()


# ----------------------------------------------------------------------------- resources
class Resources:
    def __init__(self, raw: dict, unit=None):
        self.raw = raw
        self.unit_code = unit_code(unit)
        H = history()
        self.h_course = H["course_patterns"]
        self.h_cbldg = H["course_buildings"]
        self.h_unit = H["units"].get(self.unit_code, {})
        self.h_blocks = self.h_unit.get("block_freq") or H["global_block_freq"]
        self.h_ubldg = self.h_unit.get("building_freq", {})
        self.h_global = H["global_block_freq"]
        self.h_bldgs = H["_bldgs"]
        self._tp, self._rp, self._bl, self._ck = {}, {}, {}, {}
        self.context = raw.get("context") or {}
        self.w = {**DEFAULT_WEIGHTS, **_load_json(HERE / "config" / "weights.json", {})}
        self.unknown_constraints: list = []

        self.courses = {c["course_id"]: c for c in raw.get("courses", [])}
        self.slots = {}
        for t in raw.get("timeslots", []):
            self.slots[t["timeslot_id"]] = {
                "id": t["timeslot_id"], "days": set(t.get("days", [])),
                "start": _mins(t["start"]), "end": _mins(t["end"]),
            }
        self.rooms = {r["room_id"]: r for r in raw.get("rooms", [])}
        self.ov = {a: {b for b in self.slots if _overlap(self.slots[a], self.slots[b])} for a in self.slots}
        self.sig = {ts: "".join(d for d in DAY_ORDER if d in sl["days"]) + f"|{_hhmm(sl['start'])}-{_hhmm(sl['end'])}"
                    for ts, sl in self.slots.items()}
        sc = self.h_unit
        pen = lambda share: max(PEN_FLOOR, 1.0 - PEN_K * share)  # noqa: E731
        self.pen_early, self.pen_late, self.pen_fri = (pen(sc.get("early_share", 0)), pen(sc.get("late_share", 0)),
                                                       pen(sc.get("friday_share", 0)))

        self.fac_unavail: dict = {}
        self.fac_pref: dict = {}
        self.blocked_slots: set = set()
        self.blocked_rooms: set = set()
        self.blocked_room_slots: set = set()
        self.course_forbidden: dict = {}
        self.pairs: dict = {}
        self._cands: dict = {}

        for cid, c in self.courses.items():
            for o in _as_list(c.get("conflicts_with")):
                self._add_pair(cid, o)
            for t in _as_list(c.get("unavailable_times")):
                self.course_forbidden.setdefault(cid, set()).update(self._expand(t))
        for f in raw.get("faculty_constraints", []):
            inst = f.get("instructor_id")
            self.fac_pref.setdefault(inst, set()).update(_as_list(f.get("preferred_times")))
            self.add_fac_unavailable(inst, f.get("unavailable_times"))
        for g in raw.get("global_constraints", []):
            self._add_global(g)

    # -- constraint intake
    def _expand(self, t):
        """Timeslot ids that overlap a (possibly unknown-to-the-grid) time reference."""
        if isinstance(t, dict):
            t = t.get("timeslot_id") or t.get("id")
        if t in self.slots:
            return set(self.ov[t])
        ps = pseudo_slot(t)
        if ps:
            return {s for s, sl in self.slots.items() if _overlap(ps, sl)}
        return set()

    def add_fac_unavailable(self, inst, times):
        blocked = self.fac_unavail.setdefault(inst, set())
        for t in _as_list(times):
            blocked |= self._expand(t)

    def _add_pair(self, a, b):
        if a != b:
            self.pairs.setdefault(a, set()).add(b)
            self.pairs.setdefault(b, set()).add(a)

    def _add_global(self, g: dict):
        t = str(g.get("type", "")).lower()
        rooms, slots = _ids(g, "room_id", "room_ids"), _ids(g, "timeslot_id", "timeslot_ids", "times")
        courses = _ids(g, "course_id", "course_ids")
        pair = [g.get("course_a"), g.get("course_b")] if g.get("course_a") else courses
        if ("pair" in t or "conflict" in t) and len(pair) >= 2:
            for i in range(len(pair)):
                for j in range(i + 1, len(pair)):
                    self._add_pair(pair[i], pair[j])
        elif "room" in t and rooms and any(k in t for k in ("unavail", "block", "closed", "out")):
            for r in rooms:
                if slots:
                    self.blocked_room_slots.update((r, s) for s in slots)
                else:
                    self.blocked_rooms.add(r)
        elif ("instructor" in t or "faculty" in t) and any(k in t for k in ("unavail", "block")):
            for i in _ids(g, "instructor_id", "instructor_ids"):
                self.add_fac_unavailable(i, slots or g.get("unavailable_times"))
        elif slots and any(k in t for k in ("unavail", "forbid", "block", "blackout", "avoid")):
            ex = set().union(*[self._expand(s) for s in slots]) if slots else set()
            if courses:
                for c in courses:
                    self.course_forbidden.setdefault(c, set()).update(ex)
            else:
                self.blocked_slots |= ex
        else:
            self.unknown_constraints.append(g)

    # -- queries
    def instructor(self, cid):
        return self.courses[cid].get("instructor_id")

    def enrollment(self, cid):
        return self.courses[cid].get("expected_enrollment") or 0

    def static_violation(self, cid, ts, room):
        """Constraints that depend on only one course's own placement. Returns (rule, detail) or None."""
        c = self.courses[cid]
        if ts not in self.slots:
            return ("timeslot_not_supplied", f"{cid}: timeslot {ts} is not in the supplied grid")
        if room not in self.rooms:
            return ("room_not_supplied", f"{cid}: room {room} is not allocated to this unit (or was removed)")
        r = self.rooms[room]
        if room in self.blocked_rooms or any((room, o) in self.blocked_room_slots for o in self.ov[ts]):
            return ("room_unavailable", f"{cid}: room {room} is unavailable at {ts}")
        if ts in self.blocked_slots:
            return ("timeslot_blocked", f"{cid}: timeslot {ts} is blocked by a global constraint")
        if ts in self.course_forbidden.get(cid, ()):
            return ("course_time_forbidden", f"{cid}: timeslot {ts} is forbidden for this course")
        if self.enrollment(cid) > (r.get("capacity") or 0):
            return ("capacity", f"{cid}: enrollment {self.enrollment(cid)} exceeds {room} capacity {r.get('capacity')}")
        need = set(_as_list(c.get("required_features")))
        if not need <= set(_as_list(r.get("features"))):
            return ("room_feature", f"{cid}: {room} lacks required feature(s) {sorted(need - set(_as_list(r.get('features'))))}")
        if ts in self.fac_unavail.get(c.get("instructor_id"), ()):
            return ("instructor_unavailable", f"{cid}: instructor {c.get('instructor_id')} is unavailable at {ts}")
        return None

    def cands(self, cid):
        """All individually-valid (timeslot, room, score), best first. Time and room score parts are
        computed once per slot/room (not per pair), so building a domain costs O(T + R) scoring + O(T*R) adds."""
        if cid in self._cands:
            return self._cands[cid]
        c = self.courses[cid]
        need = set(_as_list(c.get("required_features")))
        rooms = [r for r, rv in self.rooms.items()
                 if r not in self.blocked_rooms and (rv.get("capacity") or 0) >= self.enrollment(cid)
                 and need <= set(_as_list(rv.get("features")))]
        banned = self.blocked_slots | self.fac_unavail.get(c.get("instructor_id"), set()) | self.course_forbidden.get(cid, set())
        tps = {ts: self._tpart(cid, ts) for ts in self.slots if ts not in banned}
        rps = {r: self._rpart(cid, r) for r in rooms}
        bro, rp_items, out = self.blocked_room_slots, list(rps.items()), []
        for ts, tp in tps.items():
            if bro:
                ovs = self.ov[ts]
                out.extend([(ts, r, tp + rp) for r, rp in rp_items if not any((r, o) in bro for o in ovs)])
            else:
                out.extend([(ts, r, tp + rp) for r, rp in rp_items])
        out.sort(key=_SCORE, reverse=True)  # stable: ties keep the coordinator's slot/room order
        self._cands[cid] = out
        return out

    # -- soft preferences
    def _ckey(self, cid):
        if cid not in self._ck:
            self._ck[cid] = course_key(cid)
        return self._ck[cid]

    def _bldg_of(self, room):
        if room not in self._bl:
            up, found = str(room).upper(), None
            for b in self.h_bldgs:  # longest first, so 'RK-95' wins over 'RK'
                if up.startswith(b.upper()) and (len(up) == len(b) or not up[len(b)].isalpha()):
                    found = b
                    break
            self._bl[room] = found or re.split(r"[\s_-]", up)[0]
        return self._bl[room]

    def _tpart(self, cid, ts):
        """Everything about a placement that depends on the time only."""
        k = (cid, ts)
        if k in self._tp:
            return self._tp[k]
        w, c, sl = self.w, self.courses[cid], self.slots[ts]
        s = w["base"]
        if ts in _as_list(c.get("preferred_times")):
            s += w["course_pref"]
        if ts in self.fac_pref.get(c.get("instructor_id"), ()):
            s += w["faculty_pref"]
        if ts in _as_list(c.get("avoid_times")):
            s -= w["avoid"]
        if sl["start"] < 9 * 60:
            s -= w["early"] * self.pen_early
        if sl["end"] > 18 * 60:
            s -= w["late"] * self.pen_late
        if "F" in sl["days"]:
            s -= w["friday"] * self.pen_fri
        sig = self.sig[ts]
        s += w["hist_course"] * self.h_course.get(self._ckey(cid), {}).get(sig, 0.0)
        s += w["hist_unit"] * self.h_blocks.get(sig, 0.0)
        s += w["hist_global"] * self.h_global.get(sig, 0.0)
        self._tp[k] = s
        return s

    def _rpart(self, cid, room):
        """Everything about a placement that depends on the room only."""
        k = (cid, room)
        if k in self._rp:
            return self._rp[k]
        cap = self.rooms[room].get("capacity") or 1
        b = self._bldg_of(room)
        bf = self.h_cbldg.get(self._ckey(cid), {}).get(b, 0.0) or 0.5 * self.h_ubldg.get(b, 0.0)
        s = self.w["room_fit"] * min(1.0, self.enrollment(cid) / cap) + self.w["hist_bldg"] * bf
        self._rp[k] = s
        return s

    def score(self, cid, ts, room):
        """Unclipped preference score (use clip01 for reporting)."""
        return self._tpart(cid, ts) + self._rpart(cid, room)

    # -- explanations
    def explain(self, cid, ts, room):
        c, r = self.courses[cid], self.rooms[room]
        out = [f"Room {room} (capacity {r.get('capacity')}) fits expected enrollment of {self.enrollment(cid)}."]
        feats = _as_list(c.get("required_features"))
        if feats:
            out.append(f"Room {room} provides required feature(s): {', '.join(feats)}.")
        if ts in _as_list(c.get("preferred_times")):
            out.append(f"{ts} is one of the course's preferred times.")
        if ts in self.fac_pref.get(c.get("instructor_id"), ()):
            out.append(f"{ts} is preferred by instructor {c.get('instructor_id')}.")
        if ts in _as_list(c.get("avoid_times")):
            out.append(f"{ts} is on the avoid list, but no better conflict-free option remained.")
        out.append("No room, instructor, or course-pair conflict at this time.")
        return out

    def diagnose(self, cid):
        """Why a course could not be placed (used for `unresolved` reasons)."""
        c, enr = self.courses[cid], self.enrollment(cid)
        need = set(_as_list(c.get("required_features")))
        rooms = [r for r, rv in self.rooms.items() if (rv.get("capacity") or 0) >= enr and need <= set(_as_list(rv.get("features")))]
        if not rooms:
            return f"No allocated room has capacity >= {enr}" + (f" with features {sorted(need)}" if need else "") + "."
        banned = self.blocked_slots | self.fac_unavail.get(c.get("instructor_id"), set()) | self.course_forbidden.get(cid, set())
        if len(banned) >= len(self.slots):
            return f"Instructor {c.get('instructor_id')} and global constraints leave no usable timeslot."
        if not self.cands(cid):
            return "Room unavailability/blocks leave no valid (time, room) pair."
        return (f"All {len(self.cands(cid))} individually-feasible (time, room) options collide with room, "
                "instructor or course-pair conflicts of other courses.")

    @classmethod
    def from_raw(cls, raw, unit=None):
        return cls(raw, unit)


# ----------------------------------------------------------------------------- checker
def violation_key(v):
    return (v["rule"], tuple(sorted(v["courses"])))


def check_schedule(res: Resources, assign: dict) -> list:
    """Return every hard-constraint violation in `assign` ({course_id: (timeslot_id, room_id)})."""
    out = []
    for cid, (ts, room) in assign.items():
        if cid not in res.courses:
            out.append({"rule": "unknown_course", "courses": [cid], "detail": f"{cid} is not in this unit's course list"})
            continue
        r = res.static_violation(cid, ts, room)
        if r:
            out.append({"rule": r[0], "courses": [cid], "detail": r[1]})
    valid = [c for c in assign if c in res.courses and assign[c][0] in res.slots]
    by_room, by_inst = {}, {}
    for c in valid:
        by_room.setdefault(assign[c][1], []).append(c)
        by_inst.setdefault(res.instructor(c), []).append(c)
    for room, cs in by_room.items():
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                if assign[cs[j]][0] in res.ov[assign[cs[i]][0]]:
                    out.append({"rule": "room_double_booked", "courses": [cs[i], cs[j]],
                                "detail": f"{cs[i]} and {cs[j]} both use {room} at overlapping times"})
    for inst, cs in by_inst.items():
        if inst is None:
            continue
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                if assign[cs[j]][0] in res.ov[assign[cs[i]][0]]:
                    out.append({"rule": "instructor_conflict", "courses": [cs[i], cs[j]],
                                "detail": f"instructor {inst} teaches {cs[i]} and {cs[j]} at overlapping times"})
    seen = set()
    for a in valid:
        for b in res.pairs.get(a, ()):
            if b in assign and b in res.courses and assign[b][0] in res.slots and (b, a) not in seen:
                seen.add((a, b))
                if assign[b][0] in res.ov[assign[a][0]]:
                    out.append({"rule": "course_pair_conflict", "courses": [a, b],
                                "detail": f"conflicting courses {a} and {b} overlap in time"})
    return out


# ----------------------------------------------------------------------------- board + solver
class Board:
    """Mutable partial schedule with fast conflict lookup."""

    def __init__(self, res: Resources, assign: dict | None = None):
        self.res = res
        self.a: dict = {}
        self.room_map: dict = {}
        self.inst_map: dict = {}
        for cid, (ts, room) in (assign or {}).items():
            self.place(cid, ts, room)

    def place(self, cid, ts, room):
        self.a[cid] = (ts, room)
        self.room_map.setdefault(room, {})[ts] = cid
        inst = self.res.instructor(cid) if cid in self.res.courses else None
        if inst is not None:
            self.inst_map.setdefault(inst, {})[ts] = cid

    def remove(self, cid):
        ts, room = self.a.pop(cid)
        if self.room_map.get(room, {}).get(ts) == cid:
            del self.room_map[room][ts]
        inst = self.res.instructor(cid) if cid in self.res.courses else None
        if inst is not None and self.inst_map.get(inst, {}).get(ts) == cid:
            del self.inst_map[inst][ts]

    def blockers(self, cid, ts, room):
        res, out = self.res, set()
        rm, im = self.room_map.get(room, {}), self.inst_map.get(res.instructor(cid), {})
        for o in res.ov[ts]:
            for m in (rm, im if res.instructor(cid) is not None else {}):
                x = m.get(o)
                if x and x != cid:
                    out.add(x)
        for other in res.pairs.get(cid, ()):
            if other in self.a and other != cid and self.a[other][0] in res.ov[ts]:
                out.add(other)
        return out


class Solver:
    def __init__(self, res: Resources, deadline: float, old: dict | None = None):
        self.res, self.deadline, self.old = res, deadline, old or {}

    def _timeup(self):
        return time.time() > self.deadline

    def ordered(self, cid):
        cands = self.res.cands(cid)
        if cid in self.old:
            ots, orm = self.old[cid]
            return sorted(cands, key=lambda x: ((x[0] != ots) + (x[1] != orm), -x[2], x[0], x[1]))
        return cands

    def place_one(self, board: Board, cid, allow_eject=False, protected=frozenset()):
        cands = self.ordered(cid)
        for ts, room, _ in cands:
            if self._timeup():
                return False
            if not board.blockers(cid, ts, room):
                board.place(cid, ts, room)
                return True
        if not allow_eject:
            return False
        for ts, room, _ in cands[:60]:
            if self._timeup():
                return False
            b = board.blockers(cid, ts, room)
            if not b or len(b) > 2 or (b & set(protected)):
                continue
            saved = {x: board.a[x] for x in b}
            for x in b:
                board.remove(x)
            board.place(cid, ts, room)
            if all(self.place_one(board, x, False) for x in b):
                return True
            for x in list(b) + [cid]:
                if x in board.a:
                    board.remove(x)
            for x, (t, r) in saved.items():
                board.place(x, t, r)
        return False

    def place_all(self, board: Board, cids, allow_eject=False):
        order = sorted(cids, key=lambda c: (len(self.res.cands(c)), -self.res.enrollment(c), c))
        failed = []
        for cid in order:
            if self._timeup() or not self.place_one(board, cid, allow_eject):
                failed.append(cid)
        return failed

    def improve(self, board: Board, passes=2):
        """Hill-climb on preference score using only single-course, conflict-free moves."""
        for _ in range(passes):
            moved = False
            for cid in sorted(board.a):
                if self._timeup():
                    return
                ts, room = board.a[cid]
                cur = self.res.score(cid, ts, room)
                for t2, r2, s2 in self.res.cands(cid):
                    if s2 <= cur + 1e-9:
                        break
                    board.remove(cid)
                    if not board.blockers(cid, t2, r2):
                        board.place(cid, t2, r2)
                        moved = True
                        break
                    board.place(cid, ts, room)
            if not moved:
                return


def drop_violators(res: Resources, assign: dict):
    """Safety net: remove courses until the schedule has zero hard violations."""
    assign, dropped = dict(assign), {}
    for _ in range(len(assign) + 1):
        viol = check_schedule(res, assign)
        if not viol:
            break
        v = viol[0]
        victim = v["courses"][-1]
        dropped[victim] = v["detail"]
        assign.pop(victim, None)
    return assign, dropped


# ----------------------------------------------------------------------------- disruptions
def apply_disruptions(raw: dict, disruptions: list, warnings: list) -> dict:
    """Return a copy of `raw` (resources dict) with each disruption applied. Idempotent."""
    raw = copy.deepcopy(raw)
    raw.setdefault("global_constraints", [])
    raw.setdefault("faculty_constraints", [])
    for d in disruptions or []:
        t = str(d.get("type", "")).lower()
        room, slots = d.get("room_id"), _ids(d, "timeslot_id", "timeslot_ids", "times")
        inst, cid = d.get("instructor_id"), d.get("course_id")
        if t.startswith("room_unavail") or t in ("room_closed", "room_removed", "room_lost"):
            if slots:
                raw["global_constraints"].append({"type": "room_unavailable", "room_id": room, "timeslot_ids": slots})
            else:
                raw["rooms"] = [r for r in raw.get("rooms", []) if r["room_id"] != room]
        elif t.startswith("timeslot_") or t.startswith("time_"):
            raw["timeslots"] = [s for s in raw.get("timeslots", []) if s["timeslot_id"] not in slots]
        elif t.startswith(("faculty_", "instructor_")):
            times = slots or _as_list(d.get("unavailable_times"))
            raw["faculty_constraints"].append({"instructor_id": inst, "unavailable_times": times})
        elif "capacity" in t:
            new = d.get("new_capacity", d.get("capacity"))
            for r in raw.get("rooms", []):
                if r["room_id"] == room and new is not None:
                    r["capacity"] = new
        elif "feature" in t:
            for r in raw.get("rooms", []):
                if r["room_id"] == room:
                    r["features"] = [f for f in _as_list(r.get("features")) if f != d.get("feature")]
        elif "enrollment" in t:
            new = d.get("new_enrollment", d.get("expected_enrollment"))
            for c in raw.get("courses", []):
                if c["course_id"] == cid and new is not None:
                    c["expected_enrollment"] = new
        elif "cancel" in t or t == "course_removed":
            raw["courses"] = [c for c in raw.get("courses", []) if c["course_id"] != cid]
        else:
            warnings.append(f"Unrecognised disruption type '{t}'; applied generic handling.")
            if room and not slots:
                raw["rooms"] = [r for r in raw.get("rooms", []) if r["room_id"] != room]
            elif slots and not room:
                raw["timeslots"] = [s for s in raw.get("timeslots", []) if s["timeslot_id"] not in slots]
    return raw


def limited_raw(current_schedule: list) -> dict:
    """Last-resort resources when no envelope is available: only room/time double-booking can be checked."""
    slots, rooms, courses = {}, {}, []
    for e in current_schedule:
        ts = e["timeslot_id"]
        ps = pseudo_slot(ts)
        if ts not in slots:
            if ps:
                slots[ts] = {"timeslot_id": ts, "days": sorted(ps["days"]),
                             "start": _hhmm(ps["start"]), "end": _hhmm(ps["start"] + 75)}
            else:
                slots[ts] = {"timeslot_id": ts, "days": ["?" + ts], "start": "00:00", "end": "00:01"}
        rooms[e["room_id"]] = {"room_id": e["room_id"], "capacity": 10 ** 9, "features": []}
        courses.append({"course_id": e["course_id"], "expected_enrollment": 0})
    return {"courses": courses, "timeslots": list(slots.values()), "rooms": list(rooms.values()),
            "faculty_constraints": [], "global_constraints": [], "context": {}}
