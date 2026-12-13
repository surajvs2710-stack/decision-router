# Contributing

Thanks for your interest. This is a small, focused project: a local
decision router with a standard-library-only Python client. Contributions
that keep it small, honest, and offline-testable are welcome.

## Before you start

- Read [README.md](README.md) and [AGENTS.md](AGENTS.md) — especially the
  invariants (uncalibrated probabilities, 0.65 threshold is policy, no
  silent model swap, no weights/secrets in git).
- Model weights and llama.cpp are not in this repo. You can run the full
  test suite without them; you need them only to exercise live routing.

## Making a change

1. Keep the client dependency-free (Python 3.10+ standard library). If you
   believe a dependency is essential, open an issue first.
2. Criteria text in `router.py` and profiles in `templates.py` are
   model-facing prompt content: wording changes change routing behaviour.
   Explain the intent and, if you can, show before/after routing on a few
   example inputs.
3. Add or update tests in `test_router.py`. Tests must stay offline (no
   model, no server, no network).
4. Run the checks:

   ```bash
   python3 -m unittest -v
   python3 -m py_compile router.py run_router.py templates.py test_router.py
   ```

5. Keep docs in sync: README.md, AGENTS.md, llms.txt, and
   docs/ARCHITECTURE.md whenever labels, flags, env vars, defaults, or
   output fields change.
6. Never commit model weights, built binaries, `.env` files, API keys, or
   personal absolute paths. Paths come from repo-relative defaults,
   `DECISION_ROUTER_*` environment variables, or CLI flags.

## Reporting routing problems

Include the exact input, the full JSON output (it contains the decision
distribution, `label_mass`, and runtime diagnostics), your model quant and
llama.cpp version, and what you expected. Probabilities are uncalibrated
scores, so "the top label was wrong" plus the distribution is far more
useful than "confidence was too high".

## Licence

By contributing you agree your code is licensed under Apache-2.0, the
project licence. Do not add model weights or third-party code without
checking their licences first.
