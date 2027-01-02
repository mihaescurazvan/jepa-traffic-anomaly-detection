"""Usage: python scratch_checks.py [--runs scratch_latent_low_full ...] [--budget short long] [--out results/dota/scratch_checks.md]

Tests of collapse of the twins trained from scratch, from their logs, before any AUC. With --budget, the fall of the error on
normal frames between two trainings of different lengths."""
import argparse
import json
from pathlib import Path

import numpy as np

from tad.models.lewm import TARGETS
from tad.scores import GIT_HASH

RATES, WEIGHTS = ("low", "high"), ("small", "full")
RUNS = [f"scratch_{t}_{r}_{w}" for t in TARGETS for r in RATES for w in WEIGHTS]
BUDGET = 0.02       # relative fall of the error above which all final trainings are longer


def load_log(run):
    """Log of a finished training."""
    log = json.loads((Path("runs") / run / "log.json").read_text())
    if log["points"][-1]["step"] != log["config"]["steps"]:
        raise ValueError(f"{run} is not finished")
    return log


def state(log):
    """stopped, marked or passed, from the tests at the last training step."""
    v = log["points"][-1]["verdict"]
    return "stopped" if v["stop"] else "marked" if v["mark"] else "passed"


def allowed_steps(log):
    """Training steps that may give the scores: those that are not stopped by the variation between places."""
    return [p["step"] for p in log["points"] if p["space"]["verdict"] != "stop"]


def budget(short, long):
    """Relative fall of the error of the model / error of the mean of the context, last step of each training."""
    a, b = (log["points"][-1]["average"][0] for log in (short, long))
    return 1 - b / a


def cell(v, digits=2):
    return f"{v[0]:.{digits}f} [{v[1]:.{digits}f}, {v[2]:.{digits}f}]"


def table(logs):
    text = ("| training | state | stopped by | marked by | error / copy | error / mean of the context | reversed | other clip | first two swapped "
            "| Z alive | s raw | s standardised | growth without places | probe linear | probe MLP | steps allowed |\n" + "|---|---|---|---|" + "---:|" * 12 + "\n")
    for run, log in logs.items():
        p = log["points"][-1]
        d, s, q = p["damage"], p["space"], p["probe"]["z"]
        text += (f"| {run} | {state(log)} | {', '.join(p['verdict']['stop']) or '–'} | {', '.join(p['verdict']['mark']) or '–'} | "
                 + " | ".join(cell(v) for v in (p["copy"], p["average"])) + " | " + " | ".join(cell(d[k], 3) for k in ("reversed", "other", "swapped"))
                 + f" | {p['z']['alive']:.2f} | " + " | ".join(cell(s[k]) for k in ("raw", "standard", "growth"))
                 + " | " + " | ".join(cell(q[k], 3) for k in ("linear", "mlp")) + f" | {len(allowed_steps(log))}/{len(log['points'])} |\n")
    return text


def curves(logs):
    """Reported values without a limit, at every evaluation."""
    text = "| training | step | error on dev | error on fit | H alive | H time | Z time | H rank | Z rank | space |\n|---|" + "---:|" * 8 + "---|\n"
    for run, log in logs.items():
        for p in log["points"]:
            text += (f"| {run} | {p['step']} | {np.mean(p['errors']['model']):.4f} | {p['fit']['model']:.4f} | {p['h']['alive']:.2f} | {p['h']['time']:.2f} | "
                     f"{p['z']['time']:.2f} | {p['h']['rank']:.0f} | {p['z']['rank']:.0f} | {p['space']['verdict']} |\n")
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", default=RUNS)
    p.add_argument("--budget", nargs=2, action="append", default=[], metavar=("SHORT", "LONG"), help="two trainings of one twin")
    p.add_argument("--out", default="results/dota/scratch_checks.md")
    a = p.parse_args()
    logs = {r: load_log(r) for r in a.runs}
    text = (f"Twins trained from scratch: tests of collapse on the normal frames of the DoTA development split, commit {GIT_HASH}. No AUC was "
            "computed. 95% intervals from a bootstrap over the clips. A stopped training is left out; a marked one is looked at before its "
            f"scores are evaluated.\n\n## Last training step\n\n{table(logs)}\n## Every evaluation\n\n{curves(logs)}")
    if a.budget:
        pairs = [(short, long, load_log(short), load_log(long)) for short, long in a.budget]
        text += "\n## Budget\n\n| short | long | relative fall of the error | tests of the long training |\n|---|---|---:|---|\n"
        for short, long, x, y in pairs:
            text += f"| {short} | {long} | {100 * budget(x, y):.2f}% | {state(y)} |\n"
        longer = any(budget(x, y) > BUDGET for *_, x, y in pairs) and all(state(y) != "stopped" for *_, y in pairs)
        text += f"\n**Final trainings: {'the longer' if longer else 'the shorter'} budget, for both twins** (limit {100 * BUDGET:.0f}%).\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
