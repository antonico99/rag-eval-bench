"""Command line: ``ragbench run`` and ``ragbench gate``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import load_beir
from .report import gate, to_markdown
from .runner import run_benchmark
from .systems import DEFAULT_SYSTEMS, build_system


def _run(args: argparse.Namespace) -> int:
    data = load_beir(args.data, split=args.split)
    names = [s.strip() for s in args.systems.split(",") if s.strip()]
    results = run_benchmark([build_system(n) for n in names], data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    markdown = to_markdown(results)
    (out / "RESULTS.md").write_text(markdown)
    print(markdown)
    return 0


def _gate(args: argparse.Namespace) -> int:
    results = json.loads(Path(args.results).read_text())
    baseline = json.loads(Path(args.baseline).read_text())
    problems = gate(results, baseline, args.tolerance)
    if problems:
        print("REGRESSION DETECTED")
        print("\n".join(f"  - {p}" for p in problems))
        return 1
    print(f"OK: no metric dropped more than {args.tolerance} vs baseline")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ragbench", description="Retrieval benchmark for RAG.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Evaluate systems on a BEIR-format dataset")
    r.add_argument("--data", default="data/northwind_synth")
    r.add_argument("--split", default="test")
    r.add_argument("--systems", default=",".join(DEFAULT_SYSTEMS),
                   help="comma list; also embedding:<model> and hybrid-embedding:<model>")
    r.add_argument("--out", default="results")
    r.set_defaults(func=_run)

    g = sub.add_parser("gate", help="Fail (exit 1) if metrics regressed vs a baseline")
    g.add_argument("--results", default="results/results.json")
    g.add_argument("--baseline", default="results/baseline.json")
    g.add_argument("--tolerance", type=float, default=0.02)
    g.set_defaults(func=_gate)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
