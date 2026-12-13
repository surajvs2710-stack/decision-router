# AGENTS.md — instructions for AI coding agents

This file tells an AI coding agent (or a new human contributor) how this
repository works, what must not be broken, and how to extend it safely.
Human-facing overview: [README.md](README.md). Design depth:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Machine-readable index:
[llms.txt](llms.txt).

## What this project is

A local, CPU-only decision router. It classifies a rough user request with
the `t-tech/T-Decision-1-0.8B-GGUF` model served by a local llama.cpp
`llama-server`, answering three typed questions (task type, prompt
framework, needs-clarification) from first-token label log-probabilities —
no text generation — then assembles a ready-to-use prompt from templates.
Pure Python 3.10+ standard library on the client side. Model weights and
llama.cpp are **not** in this repo; they are downloaded/built separately.

## File map

| File | Role |
|---|---|
| `run_router.py` | CLI entry point. Arg parsing, single/`--pretty`/`--batch` modes, JSON output assembly (`build_result`), exit codes 0/2/3/4. |
| `router.py` | Core. Question definitions and criteria, `RouterConfig`, `DecisionRouter` (llama-server lifecycle, HTTP, scoring), `RouteResult`/`ChoiceResult`, memory diagnostics. |
| `templates.py` | `TASK_TYPES` (6), `PROMPT_FRAMEWORKS` (5), `CLARIFICATION_THRESHOLD = 0.65`, task/framework profiles, the explicit 30-entry `TEMPLATES` map, `assemble_prompt()`, clarification questions. |
| `test_router.py` | Offline unit tests (unittest). No model or server needed. |
| `requirements.txt` | Intentionally no third-party dependencies. |
| `docs/ARCHITECTURE.md` | Data flow, scoring contract, failure behaviour. |
| `llms.txt` | Machine-readable summary + annotated file index. Keep in sync. |

There is no package directory and no build step; modules import each other
by bare name (`from router import ...`), so run everything from the repo
root.

## Entry points

- CLI: `python3 run_router.py [--pretty|--batch] "request text"`
- Library: `from router import DecisionRouter, RouterConfig`, then
  `router.route(text) -> RouteResult`; `templates.assemble_prompt(...)`
  turns a route into `(prompt, clarification_questions)`.
- Tests: `python3 -m unittest -v` (10 tests, offline, must stay offline).

## How routing works (do not change casually)

1. `build_state()` wraps the request with classification instructions.
   Inputs over `max_input_chars` (2400) are middle-truncated for
   classification only; the assembled prompt keeps the full original.
2. `build_questions()` returns exactly three questions, in order:
   `task_type` (choice, 6 criteria), `prompt_framework` (choice, 5),
   `needs_clarification` (noul, criteria order `false` then `true` — this
   order mirrors the model publisher's adapter; do not reorder).
3. Each question is rendered as its own prompt (`_render_prompt`) with
   options labelled `A`, `B`, `C`, …, sent through the server's
   `/apply-template`, tokenized via `/tokenize` (no added specials, specials
   parsed), then scored with `/completion` at `n_predict=1`,
   `temperature=0`, `n_probs>=4096`. The label tokens' log-probabilities
   are renormalised across the options; their pre-renormalisation total is
   reported as `label_mass`.
4. `templates.assemble_prompt()` picks the `(task_type, framework)`
   template, or, when `P(clarification) > 0.65` (strictly greater), emits a
   `[CLARIFICATION NEEDED]` prompt with three targeted questions.
   `{raw_input}` substitution uses `str.replace`, never `str.format`, so
   braces in user text are inert. Keep it that way.

Server invariants in `_server_command()` / `_ensure_server()`:
bound to `127.0.0.1`, `--parallel 1`, prompt cache disabled,
`--batch-size == --ubatch-size` (single-microbatch evaluation is required
for the model's bidirectional attention), CPU only (`--n-gpu-layers 0`),
loopback traffic never proxied. If a healthy server already occupies the
port, it is reused **only** if its model alias identifies as T-Decision;
otherwise a free port is chosen. Never silently route through an
unidentified server or a different model.

The label profile (`new256-profile.json`) is validated at startup:
contract `oss-new256-ascii-v1`, status `verified`, 256 unique token ids.
Any mismatch raises `RouterError`. Fail loudly; never guess around a
broken contract, a missing label token, or a probability distribution that
does not sum to ~1.0 (`_choice_result` tolerates only ±0.02 float drift).

## Invariants — never break these

- **Probabilities are uncalibrated.** Never describe them (in code, docs, or
  output) as calibrated confidence or accuracy. `confidence` is a rescaled
  top probability, `margin`/`entropy`/`label_mass` are diagnostics.
- **The 0.65 threshold is policy**, defined once as
  `CLARIFICATION_THRESHOLD` in `templates.py`, compared with strict `>`.
  Changing it is a product decision, not a bug fix; tests pin the boundary.
- **No silent model swap.** `MODEL_ID`, `MODEL_REVISION`, and
  `LLAMA_CPP_COMMIT` in `router.py` record what the code was verified
  against. If you change model/quant/server, update those constants, the
  README, and re-verify behaviour; do not just point paths elsewhere.
- **No weights, binaries, or secrets in git.** `.gitignore` covers
  `models/`, `vendor/`, `*.gguf`, `.env*`, logs. Paths come from
  repo-relative defaults, `DECISION_ROUTER_*` environment variables, or CLI
  flags — never hard-code a personal absolute path. Runtime output reports
  the model file **basename only**, never a local absolute path.
- **Standard library only.** Adding a dependency needs a strong reason and
  a `requirements.txt` + README update.
- **Offline tests stay offline.** `test_router.py` must pass with no model,
  no server, no network.

## Extension points

- **Add a task type:** add the label to `TASK_TYPES` and a `TaskProfile` +
  clarification questions in `templates.py`; add matching criteria (same
  key, sensible position) to `TASK_TYPE_CRITERIA` in `router.py`. The
  criteria order defines the option letters. `TEMPLATES` grows
  automatically (task × framework); update the 30-combination test count
  and the README/llms.txt lists.
- **Add a framework:** same pattern with `PROMPT_FRAMEWORKS`,
  `FRAMEWORK_PROFILES`, `FRAMEWORK_CRITERIA`.
- **Change template wording:** edit the profiles in `templates.py` only;
  keep the `{raw_input}` placeholder exactly once per template and keep
  the guardrail lines (verbatim task, no invented facts, clarification
  rule) unless deliberately revising them.
- **New output fields:** extend `build_result()` in `run_router.py` and
  bump `SCHEMA_VERSION` if the shape changes incompatibly; document the
  field in the README output section.

## Working rules for agents

- Read `router.py` and `templates.py` before editing; criteria text is
  model-facing prompt content, not comments — wording changes change
  routing behaviour.
- After any change: `python3 -m unittest -v` and
  `python3 -m py_compile router.py run_router.py templates.py test_router.py`.
- If you cannot run the model (no weights/server), say so plainly and limit
  claims to the offline tests. Never invent routing results or benchmarks.
- Keep README.md, AGENTS.md, llms.txt, and docs/ARCHITECTURE.md in sync
  with code changes (labels, flags, env vars, defaults, exit codes).
- Licence: Apache-2.0 (code only). Author: Suraj Singh. Do not add model
  weights or third-party code without checking their licences.
