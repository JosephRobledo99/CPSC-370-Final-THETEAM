# Unit Scheduling Agent (CPSC370 Final Project)

LLM-assisted scheduling agent for one academic unit. Entry point: `agent.py` → `run_agent(request) -> dict`.

## Run against the practice provost
```bash
# in the course repo:  docker compose up
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY; omit for deterministic-only mode
python student_kit/connect.py --unit SENG --team "Your Team" --agent /path/to/this/agent.py
```
Integration day: add `--provost http://<instructor-ip>:8370`.

## Files
| File | Purpose |
|---|---|
| `agent.py` | `run_agent`, the three operation handlers, LLM review/polish steps |
| `core.py` | Deterministic hard-constraint checker, solver, disruption handling (no LLM) |
| `llm.py` | Dependency-free LLM client (Anthropic or OpenAI-compatible); all failures → `None` |
| `prompts/` | System prompts for the LLM review and negotiation steps |
| `config/weights.json` | Soft-preference weights (tunable) |
| `data/history.json` | Optional historical patterns (empty by default) |
| `tests/run_tests.py` | 15 cases + independent checker; writes `evaluation.csv` |
| `agent_design.md` | Architecture, historical-data decision, limitations |

## Environment variables
`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`, `LLM_PROVIDER`, `LLM_MODEL`, `LLM_DISABLED=1` (force offline).
Never commit keys.

## Tests
```bash
python tests/run_tests.py     # offline, deterministic, no API key needed
```
Also run `student_kit/check_response.py` on `input_samples/*` and `connect.py --save-dir captured/`
to turn real provost traffic into extra test cases.

## Verify before relying on this (assumptions)
This was written from the spec PDF and getting-started handout, **without** `PROTOCOL.md` or
`input_samples/`. Check these against them:
1. `unresolved` entries are emitted as `{"course_id", "reason"}`.
2. `evaluate_change` decisions are `"accept"` / `"reject"`.
3. Global-constraint and disruption `type` names (see `core._add_global`, `core.apply_disruptions`).
   Unrecognised global constraints are **not enforced** and are reported in `warnings`.
4. `evaluate_change` payloads carry no resource envelope in the spec sample, so the agent caches the
   envelope from `generate_schedule` (memory + `.cache/`). If a unit reconnects mid-run, the cache file restores it.
