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
**Used, as a weak prior, built from Chapman's Spring 2026 and Fall 2026 registrar exports** (`tools/build_history.py`
→ `data/history.json`). Instructor names/IDs are never written (the provost uses different pseudonymised IDs, so
instructor-level history could not be matched anyway). Only Active, in-person, timed meetings are used.

What it contributes (all advisory; hard constraints are never relaxed):
| Signal | Weight | Why this weight (back-test: build from one term, predict the other) |
|---|---|---|
| Course block history | 0.06 | Weak: only ~20% top-1 / 34% top-3 hit among courses seen before (~65% of courses) |
| Unit block profile | 0.05 | Stronger: a unit's 15 most common blocks cover ~50% of its meetings vs ~35% university-wide |
| Building affinity | 0.03 | Course's, else half the unit's, historical building |
| University-wide block freq | 0.02 | Tie-breaker so unseen blocks aren't picked alphabetically |
| Unit-scaled penalties | ×0.25–1.0 | Late share ranges 1% (SOP)–56% (CES); Friday 3%–43%. Penalty = base × max(0.25, 1 − 2·unit share) |

Rebuild whenever new terms are available: `python tools/build_history.py Spring2026.csv Fall2026.csv`
(`--backtest` with exactly two files prints the hit rates above).

Limitations: two terms only, and Spring→Fall mixes seasons; units are matched from the request's unit name
(`core.UNIT_CODES`); course keys are normalised (`CPSC-350-01` → `CPSC350`) and assume the provost uses Chapman
subject codes; building affinity assumes `room_id` starts with the registrar building code. Unmatched
courses/rooms simply get no history bonus.

## Benchmarks (real Fall 2026 sections: real rooms, capacities, enrollments, instructor conflicts; history from Spring only)
| Unit | Sections × slots × rooms | Previous code | Current code | Hard violations |
|---|---|---|---|---|
| SENG | 101 × 213 × 15 | 1.73 s | 0.10 s | 0 |
| COPA | 214 × 269 × 31 | 7.77 s | 0.57 s | 0 |
| CHBS | 287 × 268 × 61 | 18.25 s | 1.19 s | 0 |
Repair (3 busiest rooms removed, CHBS/COPA): 0.5 s / 0.2 s (was 9.3 s / 4.6 s), 0 violations, changes == sections that had to move.
Real-block agreement (same time block as Chapman's actual Fall schedule): ~0% with no history → 11–16% with Spring history
(consistent with the ~20% back-test ceiling). This measures history use, not schedule quality. Reproduce with `tools/bench.py`.
Speed-ups: scoring split into per-slot and per-room parts (O(T+R) instead of O(T·R) score calls), no per-candidate
clipping or sort-key lambda, cached course keys/buildings/signatures.

## Failure handling
Any exception → `status: "failed"` with an error string (no crash). LLM unavailable/timeouts → deterministic result
with a warning. Internal budgets (150s/45s/150s) sit below provost timeouts (180s/60s/180s).

## Known limitations
- Unknown global-constraint/disruption types are surfaced as warnings, not enforced.
- Ejection search is bounded (depth 1, ≤2 blockers); a feasible schedule requiring deeper rearrangement may
  leave a course unresolved.
- Soft preferences are optimised greedily (hill-climb), not globally.
