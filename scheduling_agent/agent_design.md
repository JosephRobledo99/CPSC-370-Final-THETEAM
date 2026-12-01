# Agent Design

## Principle
Hard constraints are *validated by code*, never trusted to an LLM. The LLM only chooses among options the
code has already proven feasible, and writes explanations.

## Pipeline (per request)
1. **Parse** the envelope into `Resources` (time-overlap matrix, room/instructor/pair/global constraints).
2. **Deterministic solve** (`core.Solver`): most-constrained-course-first greedy placement; if stuck, bounded
   ejection search (displace ≤2 blockers and re-place them); then hill-climb on preference score.
3. **LLM judgment** (`agent.py`, optional): reviews the lowest-scoring placements using free-text `context` and
   picks from ≤4 pre-validated alternatives each. Every pick is re-checked for conflicts before applying.
4. **Final validation**: `check_schedule` over the whole result; any violator is moved to `unresolved`
   (never emitted). Every course ends in `schedule` or `unresolved`.

## Operations
- **generate_schedule** – steps above. Unplaceable courses get a specific diagnosis (e.g. "no room with capacity ≥ 90 and feature X").
- **evaluate_change** – apply proposal to a copy; reject if it creates any *new* hard violation (`impact_score ≥ 0.8`);
  otherwise `impact = 0.6·score_drop + 0.1·time_moved + 0.05·room_moved`, accept if ≤ 0.35.
  On reject: up to 3 alternatives, each independently re-checked, ranked by impact. LLM rewrites reasons / order only.
- **repair_schedule** – apply disruptions to the envelope, find violating courses (greedy cover: move the
  easiest-to-move course per violation), keep everything else fixed, place affected courses preferring
  same-time/other-room, then same-room/other-time, then both; displace others only as a last resort.
  This minimises changes (repair-stability metric).

## Hard constraints enforced
Supplied slot; supplied/available room; room double-booking and instructor double-booking using **time overlap**
(not id equality); capacity; required features; `conflicts_with` pairs; faculty `unavailable_times`;
recognised global constraints and disruptions.

## Soft preferences (config/weights.json)
Course/faculty preferred times (+), `avoid_times` (−), early (<09:00), late (>18:00), Friday (−), room-fit (+),
history (+). Score is clipped to [0,1] and reported as `preference_score`.

## Historical-data decision
**Not used by default.** `data/history.json` is an optional hook that adds a ≤0.05 score bonus when a timeslot
matches a historically common pattern for that course stem. It is advisory, never overrides hard constraints, and
is empty in this submission. Limitation: past schedules reflect past resources; copying them would not reason about
the current allocation. If populated, document its source (Chapman schedule export, instructors pseudonymised).

## Failure handling
Any exception → `status: "failed"` with an error string (no crash). LLM unavailable/timeouts → deterministic result
with a warning. Internal budgets (150s/45s/150s) sit below provost timeouts (180s/60s/180s).

## Known limitations
- Unknown global-constraint/disruption types are surfaced as warnings, not enforced.
- Ejection search is bounded (depth 1, ≤2 blockers); a feasible schedule requiring deeper rearrangement may
  leave a course unresolved.
- Soft preferences are optimised greedily (hill-climb), not globally.
