"""Recover two CartPole objectives from saved traces, without running the simulator."""

import argparse
import csv
import math
from itertools import accumulate
from pathlib import Path

LOGS = Path(__file__).resolve().parent / "logs"
TRACE = "task33_true_eval_model_vs_true_policy.csv"
SCORES = "task33_model_vs_true_policy_eval.csv"
POLICIES = ("model_optimised", "true_optimised")
DT = 0.1
STEPS = 100


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def effort(command):
    """Cost of the effective force, from true_rollout_loss in the Task 3.3 notebook."""
    if not math.isfinite(command):
        raise ValueError("Non-finite control command")
    return 0.002 * math.tanh(command / 20.0) ** 2


def step_costs(rows, policy):
    """The loss_* columns store the state term alone. Add effort exactly once."""
    costs = []
    for row in rows:
        state = float(row["loss_" + policy])
        if not math.isfinite(state) or state < 0:
            raise ValueError("Invalid state loss")
        costs.append(state + effort(float(row["u_" + policy])))
    return costs


def compare(rows, scores):
    """Check all four recorded simulator means before interpreting a difference."""
    if len(rows) != STEPS:
        raise ValueError("Expected the full 10-second trace")
    for i, row in enumerate(rows, 1):
        if not math.isclose(float(row["time"]), i * DT, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Unexpected time at step {i}")

    by_policy = {row["policy"]: row for row in scores}
    if len(scores) != 2 or set(by_policy) != set(POLICIES):
        raise ValueError("Expected exactly one summary row per policy")

    costs = {}
    for name in POLICIES:
        record = by_policy[name]
        if int(record["optimisation_horizon_steps"]) != 40:
            raise ValueError("This comparison is for the two 40-step policies")
        costs[name] = step_costs(rows, name)
        for horizon, field in [(40, "true_loss_short"), (100, "true_loss_long")]:
            recovered = math.fsum(costs[name][:horizon]) / horizon
            if not math.isclose(recovered, float(record[field]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Cannot reproduce {field} for {name}")

    model, simulator = (costs[key] for key in POLICIES)
    delta = [a - b for a, b in zip(model, simulator)]
    return model, simulator, list(accumulate(delta))


def analyse(folder=LOGS):
    return compare(read_rows(folder / TRACE), read_rows(folder / SCORES))


def report(model, simulator, gap):
    print("Simulator objective, including control effort")
    print("Time    Model-trained   Simulator-trained   Cumulative gap")
    for n in (1, 2, 10, 20, 40, 100):
        a, b = math.fsum(model[:n]) / n, math.fsum(simulator[:n]) / n
        print(f"{n * DT:4.1f}s     {a:11.8f}         {b:11.8f}      {gap[n-1]:+.6f}")
    if abs(gap[-1]) > 1e-12:
        print(f"First second / full signed gap = {gap[9] / gap[-1]:.1%}")


def plot_gap(model, simulator, gap):
    """Return a Matplotlib figure. Plotting is optional for numerical checks."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    ink, grey, teal, orange = "#142e46", "#415b70", "#007b79", "#bd521c"
    times = [i * DT for i in range(1, STEPS + 1)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="white")
    fig.subplots_adjust(left=.072, right=.975, bottom=.18, top=.78, wspace=.27)
    fig.text(.024, .90, "When does the gap in control cost emerge?",
             color=ink, size=18, weight="bold")
    for panel, title in [(ax, "Per-step cost  /  first 1.5 s"),
                         (bx, "Cumulative difference  /  full 10 s")]:
        panel.set_title(title, loc="left", size=12, pad=10, color=ink, weight="bold")
        panel.set_xlabel("Elapsed time (s)", size=10, color=grey, labelpad=7)
        panel.spines[:].set_visible(False)
        panel.grid(axis="y", color="#e0e7ec", linewidth=.8)
        panel.tick_params(colors=grey, labelsize=9, length=0, pad=6)
        panel.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        panel.set_axisbelow(True)
    ax.plot(times[:15], model[:15], "o-", color=orange, lw=2, ms=4,
            label="Trained on learned model")
    ax.plot(times[:15], simulator[:15], "s--", color=teal, lw=2, ms=4,
            label="Trained on simulator")
    ax.set(xlim=(0, 1.55), ylim=(0, .32), xticks=[0, .5, 1, 1.5],
           yticks=[0, .1, .2, .3])
    ax.legend(loc="upper right", frameon=False, fontsize=9.5, labelcolor=ink)
    bx.axvspan(0, 1, color="#fff0e4", zorder=-2)
    bx.axhline(gap[-1], color=grey, linestyle="--", lw=1.2)
    bx.plot([0] + times, [0] + gap, lw=2.5, color=ink)
    bx.plot(1, gap[9], "o", color=orange, ms=7, zorder=3)
    bx.annotate(f"{gap[9] / gap[-1]:.1%} by 1 s", xy=(1, gap[9]), xytext=(2.3, .222),
                color=orange, fontsize=13, weight="bold",
                arrowprops={"arrowstyle": "-", "color": orange, "lw": 1.2})
    bx.text(9.96, .345, f"Final gap  {gap[-1]:.4f}", color=ink, ha="right", size=10)
    bx.text(9.96, .045, "Model-trained minus simulator-trained",
            ha="right", color=grey, size=9)
    bx.set(xlim=(0, 10), ylim=(-.035, .385), xticks=[0, 1, 2, 4, 6, 8, 10],
           yticks=[0, .1, .2, .3])
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Also save the chart to this path")
    args = parser.parse_args()
    series = analyse()
    report(*series)
    if args.plot:
        plot_gap(*series).savefig(args.plot, dpi=160)
