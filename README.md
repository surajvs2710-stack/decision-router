# Decision Router

**By Suraj Singh.** A small, local, CPU-only "System-1" router that classifies a
rough user request before a bigger model (or a human) acts on it. It answers
three typed questions and assembles a ready-to-use prompt:

1. **Task type** — one of `coding`, `deep_research`, `analysis_strategy`,
   `browser_automation`, `writing_editing`, `quick_fact`
2. **Prompt framework** — one of `step_by_step_engineering`,
   `evidence_backed_research`, `structured_table_comparison`, `concise_direct`,
   `critique_and_verify`
3. **Needs clarification?** — a probability; if it is above the policy
   threshold (0.65), the output asks targeted clarification questions instead
   of pretending the missing constraints are known.

The classifier is
[`t-tech/T-Decision-1-0.8B-GGUF`](https://huggingface.co/t-tech/T-Decision-1-0.8B-GGUF)
running in a local [llama.cpp](https://github.com/ggml-org/llama.cpp) server.
**No text generation is used for routing:** for each question the server is
asked for exactly one token position (`n_predict=1`) and the first-position
log-probabilities of the option-label tokens (`A`, `B`, `C`, …) are
renormalised across the supplied options. The client is pure Python 3.10+
standard library — no PyTorch, no Transformers, no third-party packages.

> **Honesty note:** the probabilities are **uncalibrated**. They are useful for
> ranking options and for a threshold policy, but a value of 0.93 does **not**
> mean "93% chance of being right". The 0.65 clarification threshold is a
> policy choice, not a measured optimum. See
> [Thresholds and calibration](#thresholds-and-calibration).

## How it works

```
rough request
   │
   ├─ Q1 task_type            (6 options, one model prompt)
   ├─ Q2 prompt_framework     (5 options, one model prompt)
   └─ Q3 needs_clarification  (false/true, one model prompt)
   │
   ▼
decision JSON + assembled prompt (6 × 5 = 30 templates)
   └─ if P(clarification) > 0.65: "[CLARIFICATION NEEDED]" + 3 questions
```

Each question is a separate model prompt rendered exactly as the model
publisher's adapter renders it. The llama-server child process is bound to
`127.0.0.1` only, one parallel slot, prompt cache disabled, and
`batch == ubatch` so every question prompt is evaluated in a single
microbatch (required for the model's bidirectional attention). Details:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Install

Requirements:

- Python 3.10+ (standard library only; `requirements.txt` is intentionally
  empty of dependencies)
- A `llama-server` binary from llama.cpp (build it yourself; the code was
  developed against llama.cpp commit
  `4c92c5bfb7cab395af9fc0fe0939e34ae5083345`)
- The model weights, downloaded separately under the model publisher's
  licence — **weights are not included in this repository**

Default layout (paths are repo-relative and overridable, see below):

```
decision-router/
├── models/
│   └── T-Decision-1-0.8B-GGUF/
│       ├── T-Decision-1-0.8B-Q5_K_M.gguf      # weights (Q5_K_M quant)
│       └── tokenizer/
│           ├── new256-profile.json            # label-token profile
│           └── chat_template.jinja            # chat template
└── vendor/
    └── llama.cpp/build-cpu/bin/llama-server   # your llama.cpp build
```

Download the GGUF, the `tokenizer/new256-profile.json` label profile, and the
chat template from the model repository
(`t-tech/T-Decision-1-0.8B-GGUF`, revision
`03bbed48a65b0df9afcba4e767935ca888fa46e3` is the one this code was verified
against). The profile must declare contract `oss-new256-ascii-v1` with status
`verified` and 256 unique token ids, or the router refuses to start — it never
guesses around a broken contract.

### Overriding paths

Environment variables (CLI flags `--model-file` / `--server-bin` take
precedence where they exist):

| Variable | Default |
|---|---|
| `DECISION_ROUTER_MODEL_FILE` | `models/T-Decision-1-0.8B-GGUF/T-Decision-1-0.8B-Q5_K_M.gguf` |
| `DECISION_ROUTER_SERVER_BIN` | `vendor/llama.cpp/build-cpu/bin/llama-server` |
| `DECISION_ROUTER_PROFILE` | `models/T-Decision-1-0.8B-GGUF/tokenizer/new256-profile.json` |
| `DECISION_ROUTER_CHAT_TEMPLATE` | `models/T-Decision-1-0.8B-GGUF/tokenizer/chat_template.jinja` |

Alternatively, point `--server-url` at an already-running llama-server that
serves this model; the router checks the server's model alias and refuses to
route through a server that does not identify as T-Decision.

## Usage

```bash
# Human-readable
python3 run_router.py --pretty "make my app faster"

# JSON (default)
python3 run_router.py "write a python sqlite FTS5 sync trigger with delete support"

# Batch: one prompt per line on stdin, JSON Lines on stdout
# (server is started once for the whole batch)
printf '%s\n' "prompt one" "prompt two" | python3 run_router.py --batch
```

Useful flags: `--port` (default 30000), `--ctx-size` (4096), `--batch-size`
(1024; batch = ubatch), `--threads` (2), `--timeout` (120 s), `--log-file`.
Run `python3 run_router.py --help` for the full list. Exit codes: `0` ok,
`2` bad arguments, `3` router error, `4` at least one batch line failed.

As a library:

```python
from router import DecisionRouter, RouterConfig
from templates import assemble_prompt

with DecisionRouter(RouterConfig()) as router:
    route = router.route("compare open-source vector databases")
    print(route.task_type.label, route.task_type.probability)
    print(route.prompt_framework.label)
    print(route.needs_clarification_probability, route.needs_clarification)
    prompt, questions = assemble_prompt(
        "compare open-source vector databases",
        route.task_type.label,
        route.prompt_framework.label,
        route.needs_clarification_probability,
    )
```

Inputs longer than 2,400 characters are truncated in the middle (beginning
and end preserved) before routing, and the result says so
(`input_truncated` / a warning). The assembled prompt always contains the
original request verbatim.

## Output format

One JSON object (`schema_version: "1.0"`):

```jsonc
{
  "schema_version": "1.0",
  "ok": true,
  "input": { "text": "...", "chars": 42, "sha256": "..." },
  "decision": {
    "task_type": {
      "label": "coding",              // winning option
      "probability": 0.98,            // renormalised, UNCALIBRATED
      "probabilities": { "coding": 0.98, "deep_research": 0.01, "...": 0.0 },
      "margin": 0.97,                 // top minus second
      "confidence": 0.98,             // rescaled top probability
      "entropy": 0.05,                // nats, over the options
      "label_mass": 0.99              // raw mass on label tokens pre-renormalisation
    },
    "prompt_framework": { "...": "same shape" },
    "needs_clarification": {
      "probability_yes": 0.12,
      "probability_no": 0.88,
      "threshold": 0.65,
      "required": false,              // probability_yes > threshold (strict)
      "label_mass": 0.99
    }
  },
  "clarification_questions": [],      // 3 questions when required, else []
  "assembled_prompt": "Role: Act as a ...",
  "runtime": { "...": "model/server/timing/memory diagnostics" },
  "warnings": []
}
```

`label_mass` is a useful sanity signal: it is the total probability the model
put on the option-label tokens before renormalisation. A very low label mass
means the model did not really answer in the expected format, even if the
renormalised distribution looks confident.

## Thresholds and calibration

- Probabilities come from renormalising first-token label log-probabilities.
  They are **not calibrated** against held-out outcomes; treat them as scores.
- `CLARIFICATION_THRESHOLD = 0.65` in `templates.py` is a **policy** value:
  clarification is required only when `probability_yes > 0.65` (strictly).
  Tune it for your own cost of asking vs. guessing.
- Author-reported smoke results (not an in-repo benchmark; no benchmark data
  ships with this repository): a vague request ("make it better"-style)
  routed to `coding` at 0.930 with clarification 0.685; a concrete SQLite
  FTS5 request routed to `coding` at 0.982; a compare-models request routed
  to `deep_research` at 0.956; roughly 5 s per input on CPU. Reproduce on
  your own hardware and inputs before relying on these numbers.

## Tests

Offline unit tests (templates, threshold rule, probability contract, question
schema) need neither the model nor llama-server:

```bash
python3 -m unittest -v     # 10 tests
```

## Limitations

- One small (0.8B) model, CPU inference, English-oriented prompts; routing
  quality is bounded by the model.
- The three questions are independent; there is no joint reasoning across
  them, and no learning/feedback loop.
- Long inputs are middle-truncated at 2,400 characters for classification
  (the assembled prompt keeps the full original text).
- Memory reporting reads Linux `/proc`; on other platforms those fields may
  be `null` (routing itself is platform-independent Python + llama.cpp).
- This is a router, not an agent: it classifies and assembles a prompt. It
  does not execute the task.

## Repository map

| File | What it is |
|---|---|
| `run_router.py` | CLI entry point (single, `--pretty`, `--batch`) |
| `router.py` | Model/server management, the three typed questions, scoring |
| `templates.py` | Task/framework profiles, 30 prompt templates, threshold |
| `test_router.py` | Offline unit tests (`python3 -m unittest -v`) |
| `docs/ARCHITECTURE.md` | Design and data flow in depth |
| `AGENTS.md` | Instructions for AI coding agents working in this repo |
| `llms.txt` | Machine-readable summary and file index |
| `CONTRIBUTING.md` | How to contribute |

## Licence and author

Code: **Apache-2.0** (see [LICENSE](LICENSE)). Model weights are **not**
included and remain under the model publisher's licence; llama.cpp is a
separate project under its own licence.

Author: **Suraj Singh**.
