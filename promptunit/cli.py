"""
Command-line interface for prompt-unit-tester.

Usage
-----
    promptunit run   --prompts suite.json --input "your text" [options]
    promptunit check --results results.json --max-flicker 0.3
    promptunit demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from promptunit import __version__
from promptunit.adapters import EchoAdapter, OllamaAdapter, OpenAIAdapter
from promptunit.models import PromptConfig
from promptunit.reporters.console import print_report
from promptunit.reporters.json_reporter import save as save_json
from promptunit.suite import PromptSuite, run_suite


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_prompts(path: str) -> list[PromptConfig]:
    """Load prompt configs from a JSON file.

    Expected format::

        [
          {"id": "v1", "template": "Summarise: {input}", "description": "..."},
          ...
        ]
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        PromptConfig(
            id=p["id"],
            template=p["template"],
            description=p.get("description", ""),
            tags=p.get("tags", []),
        )
        for p in raw
    ]


def _progress(done: int, total: int, prompt_id: str) -> None:
    pct = int(done / total * 100)
    print(f"\r  [{pct:>3}%] {done}/{total} — {prompt_id:<30}", end="", file=sys.stderr)


# ---------------------------------------------------------------------------
# Sub-commands
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> int:
    """Execute a prompt suite and report results."""
    # Build adapter
    if args.adapter == "ollama":
        adapter = OllamaAdapter(model=args.model, base_url=args.url, timeout=args.timeout)
    elif args.adapter == "openai":
        import os
        key = args.api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GROQ_API_KEY", "")
        if not key:
            print("Error: --api-key or OPENAI_API_KEY env var required for openai adapter.", file=sys.stderr)
            return 1
        adapter = OpenAIAdapter(api_key=key, model=args.model, base_url=args.url, timeout=args.timeout)
    else:
        adapter = EchoAdapter()

    # Load prompts
    try:
        prompts = _load_prompts(args.prompts)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
        print(f"Error loading prompts: {exc}", file=sys.stderr)
        return 1

    # Build inputs
    if args.input_file:
        inputs = Path(args.input_file).read_text(encoding="utf-8").splitlines()
        inputs = [line.strip() for line in inputs if line.strip()]
    else:
        inputs = args.input or ["Hello, world!"]

    suite = PromptSuite(
        name=args.suite_name or Path(args.prompts).stem,
        prompts=prompts,
        inputs=inputs,
    )

    print(f"\n  Running suite '{suite.name}' — {len(prompts)} prompts x {len(inputs)} inputs...", file=sys.stderr)

    result = run_suite(suite, adapter, on_progress=_progress if not args.quiet else None)

    if not args.quiet:
        print(file=sys.stderr)  # newline after progress

    if args.json:
        import json as _json
        from promptunit.reporters.json_reporter import to_dict
        print(_json.dumps(to_dict(result), indent=2))
    else:
        print_report(result, show_outputs=args.show_outputs)

    if args.output:
        save_json(result, args.output)
        print(f"  Results saved to {args.output}")

    # Exit 1 if any prompt exceeds the flicker threshold
    if args.max_flicker is not None:
        for stat in result.stats:
            if stat.flicker_score > args.max_flicker:
                print(
                    f"\n  FAIL: '{stat.prompt_id}' flicker {stat.flicker_score:.3f} "
                    f"> threshold {args.max_flicker}",
                    file=sys.stderr,
                )
                return 1
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Check a saved results JSON against a flicker threshold (CI use)."""
    try:
        data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    failed = []
    for stat in data.get("stats", []):
        if stat["flicker_score"] > args.max_flicker:
            failed.append(stat)

    if failed:
        print(f"\n  FAIL — {len(failed)} prompt(s) exceed flicker threshold {args.max_flicker}:")
        for s in failed:
            print(f"    {s['prompt_id']}: {s['flicker_score']:.3f}")
        return 1

    print(f"  PASS — all prompts within flicker threshold {args.max_flicker}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:  # noqa: ARG001
    """Run a built-in demo suite using the EchoAdapter (no LLM needed)."""
    from promptunit.models import PromptConfig
    from promptunit.suite import PromptSuite, run_suite
    from promptunit.adapters import StaticAdapter

    prompts = [
        PromptConfig("concise",  "Summarise in one sentence: {input}",  "Concise summary"),
        PromptConfig("detailed", "Give a detailed summary of: {input}", "Detailed summary"),
        PromptConfig("bullets",  "List 3 key points from: {input}",     "Bullet points"),
    ]
    inputs = [
        "Python is a high-level programming language known for readability.",
        "Machine learning is a subset of artificial intelligence.",
        "Docker containers package applications with their dependencies.",
    ]
    suite  = PromptSuite("demo", prompts, inputs, description="Built-in demo suite")
    result = run_suite(suite, StaticAdapter("This is a demo response."))
    print_report(result, show_outputs=True)
    return 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="promptunit",
        description="Test LLM prompt stability by measuring output variance across inputs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", "-V", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # -- run --
    run_p = sub.add_parser("run", help="Run a prompt suite against an LLM")
    run_p.add_argument("--prompts",    "-p", required=True, metavar="FILE",
                       help="JSON file containing prompt configs")
    run_p.add_argument("--input",      "-i", nargs="+",     metavar="TEXT",
                       help="One or more input strings")
    run_p.add_argument("--input-file", "-I", metavar="FILE",
                       help="Text file with one input per line")
    run_p.add_argument("--adapter",    "-a", default="echo",
                       choices=["ollama", "openai", "echo"],
                       help="LLM adapter to use (default: echo)")
    run_p.add_argument("--model",      "-m", default="llama3",
                       help="Model name (for ollama/openai adapters)")
    run_p.add_argument("--url",        default="http://localhost:11434",
                       help="Adapter base URL")
    run_p.add_argument("--api-key",    metavar="KEY",
                       help="API key (openai adapter; or set OPENAI_API_KEY)")
    run_p.add_argument("--timeout",    type=int, default=60,
                       help="Per-request timeout in seconds")
    run_p.add_argument("--output",     "-o", metavar="FILE",
                       help="Save results to JSON file")
    run_p.add_argument("--max-flicker", type=float, metavar="N",
                       help="Fail (exit 1) if any prompt exceeds this flicker score")
    run_p.add_argument("--suite-name", metavar="NAME",
                       help="Override suite name in report")
    run_p.add_argument("--show-outputs", action="store_true",
                       help="Print a sample output for each prompt")
    run_p.add_argument("--json",       action="store_true",
                       help="Output results as JSON to stdout")
    run_p.add_argument("--quiet",      "-q", action="store_true",
                       help="Suppress progress output")

    # -- check --
    chk_p = sub.add_parser("check", help="Check saved results against a flicker threshold (CI)")
    chk_p.add_argument("--results",    "-r", required=True, metavar="FILE",
                       help="JSON results file from a previous run")
    chk_p.add_argument("--max-flicker", type=float, default=0.3, metavar="N",
                       help="Maximum allowed flicker score (default: 0.3)")

    # -- demo --
    sub.add_parser("demo", help="Run a built-in demo suite (no LLM needed)")

    args = parser.parse_args(argv)

    if args.command == "run":
        sys.exit(cmd_run(args))
    elif args.command == "check":
        sys.exit(cmd_check(args))
    elif args.command == "demo":
        sys.exit(cmd_demo(args))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
