#!/usr/bin/env python3
"""CLI for the T-Decision-1 System-1 decision router.

Examples:
    python3 run_router.py "make my app faster"
    python3 run_router.py --pretty "write a python sqlite FTS5 sync trigger with delete support"
    printf '%s\n' "prompt one" "prompt two" | python3 run_router.py --batch

Default output is one JSON object on stdout.  Diagnostics go to stderr.
The local llama-server child process is started once per CLI invocation
(once for a whole --batch run) and stopped on exit, unless --server-url
points at an already-running server.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from router import (
    DecisionRouter,
    RouterConfig,
    RouterError,
    client_memory,
    input_fingerprint,
)
from templates import CLARIFICATION_THRESHOLD, assemble_prompt

SCHEMA_VERSION = "1.0"


def build_result(
    router: DecisionRouter, raw_input: str, *, total_start_ns: int
) -> dict[str, Any]:
    assembly_start = time.perf_counter_ns()
    route = router.route(raw_input)
    prompt, questions = assemble_prompt(
        raw_input,
        route.task_type.label,
        route.prompt_framework.label,
        route.needs_clarification_probability,
    )
    assembly_ms = (time.perf_counter_ns() - assembly_start) / 1e6
    warnings: list[str] = []
    if route.input_truncated:
        warnings.append("input was truncated (beginning and end preserved) before routing")
    runtime = router.runtime_info()
    runtime["timings_ms"] = {
        "server_start": router.server_start_ms,
        "inference": route.inference_ms,
        "per_question": route.question_latency_ms,
        "prompt_assembly_and_routing": assembly_ms,
        "total_internal": (time.perf_counter_ns() - total_start_ns) / 1e6,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "ok": True,
        "input": input_fingerprint(raw_input),
        "decision": {
            "task_type": route.task_type.to_dict(),
            "prompt_framework": route.prompt_framework.to_dict(),
            "needs_clarification": {
                "probability_yes": route.needs_clarification_probability,
                "probability_no": 1.0 - route.needs_clarification_probability,
                "threshold": CLARIFICATION_THRESHOLD,
                "required": route.needs_clarification,
                "label_mass": route.clarification_label_mass,
            },
        },
        "clarification_questions": questions,
        "assembled_prompt": prompt,
        "runtime": runtime,
        "warnings": warnings,
    }


def print_pretty(result: dict[str, Any]) -> None:
    decision = result["decision"]
    task = decision["task_type"]
    framework = decision["prompt_framework"]
    clarification = decision["needs_clarification"]
    timings = result["runtime"]["timings_ms"]
    server = result["runtime"]["server"]
    client = result["runtime"]["client_memory"]
    flag = "  [CLARIFICATION NEEDED]" if clarification["required"] else ""
    print("Decision")
    print(f"  Task type:             {task['label']} ({task['probability']:.1%})")
    print(
        f"  Prompt framework:      {framework['label']} "
        f"({framework['probability']:.1%})"
    )
    print(
        f"  Needs clarification:   {clarification['probability_yes']:.1%}{flag}"
    )
    print()
    print("Latency")
    if timings["server_start"] is not None:
        print(f"  Server/model load:     {timings['server_start']:.1f} ms")
    print(f"  Inference (3 questions): {timings['inference']:.1f} ms")
    for name, ms in timings["per_question"].items():
        print(f"    {name}: {ms:.1f} ms")
    print(f"  Total internal:        {timings['total_internal']:.1f} ms")
    print()
    print("Memory")
    if server["peak_rss_mib"] is not None:
        print(f"  llama-server peak RSS: {server['peak_rss_mib']:.1f} MiB")
    print(f"  CLI client peak RSS:   {client['peak_rss_mib']:.1f} MiB")
    combined = result["runtime"]["combined_peak_rss_upper_bound_mib"]
    if combined is not None:
        print(f"  Combined upper bound:  {combined:.1f} MiB")
    for warning in result["warnings"]:
        print(f"Warning: {warning}", file=sys.stderr)
    print()
    print("Assembled prompt")
    print("----------------")
    print(result["assembled_prompt"])


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Route a rough prompt with T-Decision-1-0.8B (local CPU, no text generation)."
    )
    parser.add_argument("prompt", nargs="*", help="the rough prompt to route")
    parser.add_argument("--pretty", action="store_true", help="human-readable output")
    parser.add_argument(
        "--batch",
        action="store_true",
        help="read one prompt per line from stdin, emit JSON Lines",
    )
    parser.add_argument("--model-file", type=Path, default=None)
    parser.add_argument("--server-bin", type=Path, default=None)
    parser.add_argument(
        "--server-url",
        default=None,
        help="use an already-running llama-server instead of starting one",
    )
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1024, help="batch=ubatch; each question prompt must fit in one microbatch")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="append llama-server logs to this file (default: discard)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    total_start = time.perf_counter_ns()
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.batch and args.prompt:
        print("error: --batch reads prompts from stdin; do not pass a prompt", file=sys.stderr)
        return 2
    if not args.batch and not args.prompt:
        print('error: pass a prompt, e.g. python3 run_router.py "make my app faster"', file=sys.stderr)
        return 2
    if args.ctx_size < 512:
        print("error: --ctx-size must be at least 512", file=sys.stderr)
        return 2
    if args.threads < 1:
        print("error: --threads must be at least 1", file=sys.stderr)
        return 2

    config = RouterConfig(
        port=args.port,
        ctx_size=args.ctx_size,
        batch_size=args.batch_size,
        threads=args.threads,
        timeout_s=args.timeout,
        server_url=args.server_url,
        log_file=args.log_file,
    )
    if args.model_file is not None:
        config.model_file = args.model_file
    if args.server_bin is not None:
        config.server_bin = args.server_bin

    try:
        with DecisionRouter(config) as router:
            if args.batch:
                exit_code = 0
                for line in sys.stdin:
                    text = line.rstrip("\n")
                    if not text.strip():
                        continue
                    try:
                        result = build_result(router, text, total_start_ns=total_start)
                    except RouterError as exc:
                        exit_code = 4
                        result = {
                            "schema_version": SCHEMA_VERSION,
                            "ok": False,
                            "input": input_fingerprint(text),
                            "error": {"code": "ROUTING_FAILED", "message": str(exc)},
                        }
                    print(json.dumps(result, ensure_ascii=False), flush=True)
                return exit_code
            raw_input = " ".join(args.prompt)
            result = build_result(router, raw_input, total_start_ns=total_start)
            if args.pretty:
                print_pretty(result)
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
    except RouterError as exc:
        error = {
            "schema_version": SCHEMA_VERSION,
            "ok": False,
            "error": {"code": "ROUTER_ERROR", "message": str(exc)},
            "runtime": {"client_memory": client_memory()},
        }
        if args.pretty:
            print(f"error: {exc}", file=sys.stderr)
        else:
            print(json.dumps(error, ensure_ascii=False, indent=2))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
