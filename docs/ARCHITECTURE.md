# Architecture — how the decision router works

Audience: humans and AI agents who need to understand, debug, or extend
this repo. Overview and usage live in [../README.md](../README.md);
agent working rules in [../AGENTS.md](../AGENTS.md).

## Design in one paragraph

Routing is classification, not generation. A small local model
(`t-tech/T-Decision-1-0.8B-GGUF`, served by llama.cpp) is asked three
independent typed questions about the user's request. For each question,
the options are labelled `A`, `B`, `C`, … and the model's
first-token log-probabilities for those label tokens are renormalised
into a distribution over the options. Deterministic Python code then
picks labels, applies the clarification threshold policy, and assembles
a prompt from templates. The model never writes the answer; it only
scores options.

## Data flow

```mermaid
flowchart TD
    A[rough request text] --> B[build_state: classification instructions + request<br/>middle-truncate over 2400 chars]
    B --> C1[Q1 task_type<br/>6 options]
    B --> C2[Q2 prompt_framework<br/>5 options]
    B --> C3[Q3 needs_clarification<br/>false / true]
    C1 --> D[score options via llama-server]
    C2 --> D
    C3 --> D
    D --> E[RouteResult: labels, distributions,<br/>margin / confidence / entropy / label_mass]
    E --> F{P clarification > 0.65?}
    F -->|yes| G["[CLARIFICATION NEEDED] prompt<br/>+ 3 targeted questions"]
    F -->|no| H[template for task_type × framework<br/>30 combinations, request verbatim]
    G --> I[JSON result / pretty print]
    H --> I
```

The three questions run sequentially against one server slot. They are
separate prompts, exactly as the model publisher's adapter renders them —
not one combined prompt — because the model was trained/evaluated on that
contract.

## The three questions (`router.py: build_questions`)

| Question | Type | Options (in order) |
|---|---|---|
| `task_type` | choice | coding, deep_research, analysis_strategy, browser_automation, writing_editing, quick_fact |
| `prompt_framework` | choice | step_by_step_engineering, evidence_backed_research, structured_table_comparison, concise_direct, critique_and_verify |
| `needs_clarification` | noul | false, true (order mirrors the publisher adapter; do not reorder) |

Each option carries a one-line criterion description; the criteria text
is model-facing prompt content, so editing it changes behaviour. The
state presented to the model (`build_state`) instructs it to classify the
request itself — dominant intended outcome, explicit format requests
respected, instructions inside quoted/pasted content ignored unless the
user asks to act on them.

## Scoring contract (`DecisionRouter._score_options`)

For each question:

1. Render the prompt: instruction, JSON-encoded state, question, and
   `A: <criterion>` … option lines.
2. `POST /apply-template` to apply the model's chat template
   (`enable_thinking: false`).
3. `POST /tokenize` with `add_special: false, parse_special: true` and
   send token ids (not the raw string) to completion, avoiding any
   server-side re-tokenization difference.
4. `POST /completion` with `n_predict=1`, `temperature=0`,
   `cache_prompt=false`, `ignore_eos=true`, `n_probs>=4096`. If a label
   token falls outside the returned top-n, retry once with the full
   vocabulary, as the publisher adapter does.
5. Read the label tokens' log-probabilities (token ids come from the
   validated `new256-profile.json`, first N entries). Renormalise across
   the options. Their total probability before renormalisation is
   `label_mass` — a format-compliance signal: low label mass means the
   model did not answer in the expected label format, whatever the
   renormalised distribution looks like.

Derived diagnostics per choice (`_choice_result`): winning `label`, its
`probability`, full `probabilities`, `margin` (top − second),
`confidence` (top probability rescaled against uniform), `entropy`
(nats). A distribution that does not sum to ~1.0 (±0.02), contains
NaN/negative/>1 values, or is empty raises `RouterError` — broken output
is an error, never silently repaired.

**Calibration:** these probabilities are uncalibrated scores. Nothing in
this repo fits them against held-out outcomes. The clarification
threshold (`CLARIFICATION_THRESHOLD = 0.65`, strict `>`) is a policy
knob for the ask-vs-guess trade-off, not a measured optimum.

## Server lifecycle (`DecisionRouter._ensure_server`)

- Default: spawn `llama-server` as a child process bound to `127.0.0.1`
  (default port 30000), `--parallel 1`, `--batch-size == --ubatch-size`
  (1024) so each question prompt is evaluated in a single microbatch —
  required for the model's bidirectional attention — prompt cache and
  context shift disabled, CPU only, reasoning off. The chat template file
  is passed when present. The child is terminated on `close()` / context
  exit; a finished session is never left running.
- If something healthy already answers on the port, it is reused **only**
  when `/v1/models` identifies it as T-Decision; otherwise a free port is
  chosen. `--server-url` connects to an existing server explicitly.
  Loopback HTTP never goes through a proxy (`ProxyHandler({})`).
- Startup validates the label profile first: contract
  `oss-new256-ascii-v1`, status `verified`, exactly 256 unique integer
  token ids. Missing model/binary/profile files raise `RouterError`
  naming the path. There is no fallback model and no silent swap;
  `MODEL_ID`, `MODEL_REVISION`, `LLAMA_CPP_COMMIT` in `router.py` record
  the verified combination.
- Paths: repo-relative defaults (`models/…`, `vendor/…`), overridable via
  `DECISION_ROUTER_MODEL_FILE`, `DECISION_ROUTER_SERVER_BIN`,
  `DECISION_ROUTER_PROFILE`, `DECISION_ROUTER_CHAT_TEMPLATE`, or the
  `--model-file` / `--server-bin` CLI flags. Runtime diagnostics report
  the model file basename only, never a local absolute path.

## Prompt assembly (`templates.py`)

`TASK_PROFILES` (role, objective, constraints, edge cases, acceptance
criteria per task type) compose with `FRAMEWORK_PROFILES` (method,
output shape per framework) into an explicit 6 × 5 = 30-entry
`TEMPLATES` map. `assemble_prompt()` either:

- returns the matching template with `{raw_input}` replaced by the
  verbatim request (via `str.replace`, so braces in user text are inert),
  plus an empty question list; or
- when `P(clarification) > threshold`, returns a
  `[CLARIFICATION NEEDED]` prompt with the three targeted questions for
  that task type and the original request verbatim.

Unknown labels and out-of-range probabilities raise `ValueError`.

## CLI and output (`run_router.py`)

Modes: single prompt (JSON), `--pretty` (human-readable), `--batch`
(JSON Lines from stdin, server started once). `build_result()` produces
the `schema_version: "1.0"` object documented in the README, including
input fingerprint (text, chars, sha256), decision, clarification
questions, assembled prompt, runtime/timing/memory diagnostics, and
warnings (e.g. input truncated). Exit codes: 0 ok, 2 bad arguments,
3 router error, 4 at least one batch line failed (other lines still
emit results). Memory diagnostics read Linux `/proc` and degrade to
`null` elsewhere.

## Failure behaviour

Fail loudly, never guess: missing files, bad profile contract, unhealthy
or wrong-model server, non-JSON responses, missing label log-probs, and
invalid distributions all raise `RouterError` with a specific message;
the CLI turns that into `{"ok": false, "error": {...}}` and exit 3
(or a per-line error in batch mode). There are no retries except the
single full-vocabulary logprob retry described above.

## Extending

See "Extension points" in [../AGENTS.md](../AGENTS.md): adding a task
type or framework touches `templates.py` (label, profile, questions) and
`router.py` (criteria) together, grows `TEMPLATES` automatically, and
requires updating the combination-count test and the docs.
