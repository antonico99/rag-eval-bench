"""Render benchmark results as Markdown and implement the regression gate."""

from __future__ import annotations

from typing import Any

GATE_METRICS = ("recall@5", "mrr@10", "ndcg@10")


def to_markdown(results: dict[str, Any]) -> str:
    d, systems = results["dataset"], results["systems"]
    lines = [
        f"# Results on `{d['name']}`",
        "",
        f"{d['docs']} documents, {d['queries']} queries. Higher is better; best per column in bold.",
        "",
    ]
    cols = ["recall@1", "recall@5", "mrr@10", "ndcg@10"]
    lines += ["| system | " + " | ".join(cols) + " | search p50 (ms) |",
              "|---|" + "---|" * (len(cols) + 1)]
    best = {c: max(s["metrics"][c] for s in systems.values()) for c in cols}
    for name, s in systems.items():
        cells = [f"**{s['metrics'][c]:.3f}**" if s["metrics"][c] == best[c] else
                 f"{s['metrics'][c]:.3f}" for c in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {s['latency_ms']['search_p50']} |")

    types = sorted({t for s in systems.values() for t in s["by_type"]})
    if len(types) > 1:
        lines += ["", "## nDCG@10 by query type", "",
                  "| system | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
        for name, s in systems.items():
            vals = " | ".join(f"{s['by_type'][t]['ndcg@10']:.3f}" for t in types)
            lines.append(f"| {name} | {vals} |")

    lines += ["", "## Example failures (first system with any)", ""]
    for name, s in systems.items():
        if s["failures"]:
            lines.append(f"`{name}`:")
            for f in s["failures"][:5]:
                lines.append(f"- [{f['type']}] \"{f['query']}\" expected {f['relevant']}, "
                             f"got {f['top3']}")
            break
    return "\n".join(lines) + "\n"


def gate(results: dict[str, Any], baseline: dict[str, Any], tolerance: float = 0.02,
         metrics: tuple[str, ...] = GATE_METRICS) -> list[str]:
    """Return a list of human-readable regressions (empty list means pass)."""
    problems: list[str] = []
    for system, base in baseline["systems"].items():
        if system not in results["systems"]:
            problems.append(f"{system}: missing from results")
            continue
        for m in metrics:
            old, new = base["metrics"][m], results["systems"][system]["metrics"][m]
            if new < old - tolerance:
                problems.append(f"{system} {m}: {old:.3f} -> {new:.3f} (drop > {tolerance})")
    return problems
