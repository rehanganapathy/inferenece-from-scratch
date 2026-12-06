"""Figure 4: gaps between tokens of running streams while a burst of long
prompts arrives, whole-prompt prefill versus chunked prefill (phase 2, B1).

Input: bench/results/burst.json (`make burst`).
Top: every running stream's inter-token gap over time, one panel per budget.
Bottom: p99 gap during the burst against the burst's own TTFT, one point per budget.
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np

from figures.style import COLORS, RESULTS, TEXT2, load, save, setup

WHOLE = COLORS["static"]      # the phase 1 behaviour
CHUNKED = COLORS["continuous"]


def name(budget) -> str:
    return "whole prompt" if budget is None else f"budget {budget}"


def main() -> None:
    setup()
    data = load(RESULTS / "burst.json")
    if data is None:
        sys.exit("need bench/results/burst.json: run `make burst`")
    runs = data["runs"]
    show = [r for r in runs if r["prefill_budget"] is None][:1] + \
        sorted((r for r in runs if r["prefill_budget"] is not None), key=lambda r: -r["prefill_budget"])[:1]

    fig = plt.figure(figsize=(10, 7))
    gs = fig.add_gridspec(len(show) + 1, 1, height_ratios=[1] * len(show) + [1.2], hspace=0.55)
    ymax = max(r["gap_s"]["max"] for r in show) * 1000 * 1.1
    for i, run in enumerate(show):
        ax = fig.add_subplot(gs[i])
        color = WHOLE if run["prefill_budget"] is None else CHUNKED
        for s in run["timeline"]:
            t = np.array(s["t"])
            ax.plot(t[1:], np.diff(t) * 1000, color=color, linewidth=0.8, alpha=0.6, drawstyle="steps-pre")
        ax.axvspan(0, run["burst_window_s"], color=TEXT2, alpha=0.06, linewidth=0)
        g = run["gap_s"]
        ax.set_title(f"{name(run['prefill_budget'])}: p99 gap {g['p99'] * 1000:.0f} ms, "
                     f"max {g['max'] * 1000:.0f} ms during the burst")
        ax.set_ylabel("gap (ms)")
        ax.set_ylim(0, ymax)
        ax.set_xlim(-0.5, None)
        if i == len(show) - 1:
            ax.set_xlabel("time since burst arrived (s); shaded: until every burst request has its first token")

    ax = fig.add_subplot(gs[-1])
    for run in runs:
        b = run["prefill_budget"]
        x, y = run["burst_ttft_s"]["p50"] * 1000, run["gap_s"]["p99"] * 1000
        ax.scatter([x], [y], color=WHOLE if b is None else CHUNKED, s=40, zorder=3)
        ax.annotate(name(b), (x, y), xytext=(6, 4), textcoords="offset points", fontsize=9, color=TEXT2)
    ax.set_xlabel("burst TTFT p50 (ms)")
    ax.set_ylabel("stream gap p99 (ms)")
    ax.set_title("The trade: smaller chunks keep streams smooth, the burst waits a little longer")
    m = data["meta"]
    fig.suptitle(f"{m['streams']} running streams, {m['burst']} prompts of {m['burst_len']} tokens arrive at once, "
                 f"{m.get('gpu', m['device'])} {m['dtype']}", x=0.01, ha="left", fontsize=10, color=TEXT2)
    save(fig, "fig_prefill_burst")


if __name__ == "__main__":
    main()
