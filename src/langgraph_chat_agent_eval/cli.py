#!/usr/bin/env python3
"""Render evaluation JSON output as a color-coded terminal report."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from langgraph_chat_agent_eval.runner import OUTPUT_DIR

console = Console()


# ---------------------------------------------------------------------------
# File loading
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any] | None:
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return None
    return data  # type: ignore[return-value]


def load_eval_file(path: str | None) -> list[tuple[dict[str, Any], str]]:
    """Load one or all evaluation JSON files.

    When *path* is given, load that file. Otherwise auto-select the latest
    run for each scenario from ``OUTPUT_DIR``.
    """
    if path:
        data = _load_json(Path(path))
        if data is None:
            console.print("[red]Old-format file (raw message list). Not supported.[/red]")
            sys.exit(1)
        return [(data, Path(path).name)]

    json_files = sorted(f for f in OUTPUT_DIR.glob("*.json") if f.name[:1].isdigit())
    if not json_files:
        console.print(f"[red]No evaluation files found in {OUTPUT_DIR}[/red]")
        sys.exit(1)

    latest_by_scenario: dict[str, Path] = {}
    for f in json_files:
        scenario = _extract_scenario_name(f.name)
        latest_by_scenario[scenario] = f

    results: list[tuple[dict[str, Any], str]] = []
    for scenario, p in latest_by_scenario.items():
        data = _load_json(p)
        if data is not None:
            console.print(f"[dim]Auto-selected ({scenario}): {p.name}[/dim]")
            results.append((data, p.name))

    if not results:
        console.print("[red]No valid evaluation files found.[/red]")
        sys.exit(1)

    console.print()
    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_scenario_name(filename: str) -> str:
    """Strip YYYYMMDD_HHMMSS_ prefix and .json suffix, then title-case."""
    name = filename.removesuffix(".json")
    parts = name.split("_", 2)
    if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
        name = parts[2]
    return name.replace("_", " ").title()


def _format_latency(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}m {secs}s" if minutes > 0 else f"{secs}s"


def _color_score(value: float) -> str:
    pct = f"{value:.0%}"
    if value >= 0.8:
        return f"[green]{pct}[/green]"
    if value >= 0.5:
        return f"[yellow]{pct}[/yellow]"
    return f"[red]{pct}[/red]"


def _score_bar(value: float, width: int = 20) -> str:
    filled = round(value * width)
    bar = "\u2588" * filled + "\u2591" * (width - filled)
    if value >= 0.8:
        color = "green"
    elif value >= 0.5:
        color = "yellow"
    else:
        color = "red"
    return f"[{color}]{bar}[/{color}] {value:.0%}"


# ---------------------------------------------------------------------------
# Render sections
# ---------------------------------------------------------------------------


def render_summary(data: dict[str, Any], filename: str) -> None:
    metrics = data.get("metrics", {})
    scenario_name = _extract_scenario_name(filename)

    all_passed = metrics.get("all_steps_completed", False)
    badge = "[green bold]PASS[/green bold]" if all_passed else "[red bold]FAIL[/red bold]"

    steps_metrics = metrics.get("steps", [])
    completed = sum(1 for s in steps_metrics if s.get("step_completed"))
    total = len(data.get("scenario", {}).get("steps", []))

    latency = (
        _format_latency(metrics["total_latency_seconds"])
        if "total_latency_seconds" in metrics
        else "N/A"
    )
    avg_latency = (
        _format_latency(metrics["avg_latency_seconds"])
        if "avg_latency_seconds" in metrics
        else "N/A"
    )
    avg_recall = metrics.get("avg_tool_recall", 0.0)
    avg_quality = metrics.get("avg_response_quality", 0.0)

    lines = [
        f"Scenario: [bold]{scenario_name}[/bold]  {badge}",
        f"Steps: {completed}/{total}   Latency: {latency}   Avg/turn: {avg_latency}",
        f"Avg Tool Recall:      {_score_bar(avg_recall)}",
        f"Avg Response Quality: {_score_bar(avg_quality)}",
    ]
    console.print(
        Panel("\n".join(lines), title="Evaluation Summary", border_style="bright_blue")
    )


def render_steps_table(data: dict[str, Any]) -> None:
    metrics = data.get("metrics", {})
    steps_metrics = metrics.get("steps", [])
    scenario_steps = data.get("scenario", {}).get("steps", [])

    table = Table(title="Steps Overview", show_lines=True)
    table.add_column("Step", style="bold", width=4, justify="center")
    table.add_column("User Message", max_width=60)
    table.add_column("Status", width=6, justify="center")
    table.add_column("Tool Recall", width=12, justify="center")
    table.add_column("Quality", width=12, justify="center")
    table.add_column("Latency", width=8, justify="right")
    table.add_column("Turns", width=5, justify="center")

    for i, step in enumerate(scenario_steps):
        msg = step["user_message"]
        if len(msg) > 60:
            msg = msg[:57] + "..."

        if i < len(steps_metrics):
            sm = steps_metrics[i]
            status = (
                "[green]\u2713[/green]" if sm["step_completed"] else "[red]\u2717[/red]"
            )
            recall = _color_score(sm["tool_recall"])
            quality = _color_score(sm["response_quality"])
            latency = _format_latency(sm["latency_seconds"])
            turns = str(sm["num_turns"])
        else:
            status = recall = quality = "[dim]-[/dim]"
            latency = turns = "-"

        table.add_row(str(i), msg, status, recall, quality, latency, turns)

    console.print(table)


def render_step_detail(
    step_index: int,
    scenario_step: dict[str, Any],
    step_metrics: dict[str, Any] | None,
    messages: list[dict[str, Any]],
) -> None:
    parts: list[str] = [
        f"[bold]Expected Answer:[/bold] {scenario_step['expected_answer']}\n"
    ]

    # --- Tool comparison ---
    expected_tools: list[dict[str, Any]] = scenario_step.get("expected_tools", [])
    if step_metrics:
        actual_calls: list[dict[str, Any]] = step_metrics.get("tools_called", [])
    else:
        actual_calls = []
        for m in messages:
            if m.get("type") == "ai":
                for tc in m.get("tool_calls", []):
                    actual_calls.append({"name": tc["name"], "args": tc.get("args", {})})

    if expected_tools or actual_calls:
        tool_table = Table(title="Tool Comparison", show_lines=False, padding=(0, 1))
        tool_table.add_column("Tool", style="bold")
        tool_table.add_column("Expected")
        tool_table.add_column("Called")

        shown: set[str] = set()
        for et in expected_tools:
            name: str = et["name"]
            shown.add(name)
            req_tag = (
                "[bold]required[/bold]" if et.get("required") else "[dim]optional[/dim]"
            )
            with_args: dict[str, Any] | None = et.get("with_args")

            # Check for a matching call.
            matched = False
            name_found = False
            for call in actual_calls:
                if call["name"] != name:
                    continue
                name_found = True
                if with_args is None or all(
                    call.get("args", {}).get(k) == v for k, v in with_args.items()
                ):
                    matched = True
                    break

            if matched:
                called_mark = "[green]\u2713[/green]"
            elif name_found:
                called_mark = "[red]\u2717 ARG MISMATCH[/red]"
            elif et.get("required"):
                called_mark = "[red]\u2717 MISS[/red]"
            else:
                called_mark = "[dim]-[/dim]"

            tool_table.add_row(name, req_tag, called_mark)

        for call in actual_calls:
            if call["name"] not in shown:
                shown.add(call["name"])
                tool_table.add_row(
                    f"[dim]{call['name']}[/dim]",
                    "[dim]extra[/dim]",
                    "[dim]\u2713[/dim]",
                )

        console.print(tool_table)

    # --- Conversation replay ---
    parts.append("[bold]Conversation:[/bold]")
    console.print(Panel("\n".join(parts), title=f"Step {step_index}", border_style="cyan"))

    for msg in messages:
        msg_type = msg["type"]
        content = msg.get("content", "")
        if isinstance(content, list):
            content = str(content)  # pyright: ignore[reportUnknownArgumentType]

        if msg_type == "human":
            console.print(Text(f"  User: {content}", style="blue"))
        elif msg_type == "ai":
            for tc in msg.get("tool_calls", []):
                args_str = json.dumps(tc.get("args", {}))
                if len(args_str) > 100:
                    args_str = args_str[:97] + "..."
                console.print(
                    Text(f"  Agent [tool_call]: {tc['name']}({args_str})", style="cyan")
                )
            if content:
                display = content if len(content) <= 300 else content[:297] + "..."
                console.print(Text(f"  Agent: {display}", style="green"))
        elif msg_type == "tool":
            name = msg.get("name") or "tool"
            display = content if len(content) <= 300 else content[:297] + "..."
            console.print(Text(f"  [{name}]: {display}", style="dim"))

    console.print()


def _segment_conversation(
    messages: list[dict[str, Any]], scenario_steps: list[dict[str, Any]]
) -> list[list[dict[str, Any]]]:
    """Split the flat message list into per-step segments."""
    step_msgs = [s["user_message"] for s in scenario_steps]
    segments: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    next_idx = 0

    for msg in messages:
        if (
            msg["type"] == "human"
            and next_idx < len(step_msgs)
            and msg["content"] == step_msgs[next_idx]
        ):
            if current:
                segments.append(current)
            current = [msg]
            next_idx += 1
        else:
            current.append(msg)

    if current:
        segments.append(current)
    return segments


def render_eval(data: dict[str, Any], filename: str) -> None:
    render_summary(data, filename)
    console.print()
    render_steps_table(data)
    console.print()

    scenario_steps = data.get("scenario", {}).get("steps", [])
    steps_metrics = data.get("metrics", {}).get("steps", [])
    messages = data.get("conversation", {}).get("messages", [])
    segments = _segment_conversation(messages, scenario_steps)

    for i, step in enumerate(scenario_steps):
        sm = steps_metrics[i] if i < len(steps_metrics) else None
        step_messages = segments[i] if i < len(segments) else []
        render_step_detail(i, step, sm, step_messages)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else None
    results = load_eval_file(path)
    for data, filename in results:
        console.print()
        render_eval(data, filename)


if __name__ == "__main__":
    main()
