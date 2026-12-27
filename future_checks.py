"""Usage: python future_checks.py --config configs/vjepa2.yaml [--steps 1 2 3] [--clips 40]
                               [--out results/dota/vjepa2_checks.md] [--errors runs/vjepa2_checks.npz]

Checks of a frozen model on normal frames of the development split, before any AUC: no leak from the future, causal
score, larger error for a shuffled future or for another moment of the clip, smaller error than copying the last
context tokens or than their average."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from tad.config import load_config
from tad.data.color import ColorBank
from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.future import TUBELETS, frame_scores, normalise, window_errors, window_index, window_scores
from tad.models.frozen import load_frozen
from tad.scores import GIT_HASH
from train import pick_device

WINDOWS = 4                 # per clip, evenly spaced over the normal frames
LONG = 60                   # frames of the clips used to check that the score is causal
FUTURES = {"shuffled frames": "later frames in a random order",
           "shuffled tubelets": "pairs of later frames in a random order",
           "other clip": "later frames of another clip"}
OTHER = "other moment"      # added after the first results of V-JEPA 2, like the comparison with the average
FAR = 20                    # frames between the other moment and every frame of the window: 2 seconds
MIN_CLIPS = 20              # fewer clips give no verdict
REAL = "real, surprise"


def normal_index(bank, cfg):
    """(positions, clip) of at most WINDOWS windows per clip; the bank holds only normal frames."""
    rows, clip, span = [], [], (cfg["length"] - 1) * cfg["step"]
    for i, (n, at) in enumerate(zip(bank.lengths, bank.offset)):
        if n > span:
            index = window_index([n], [at], cfg["length"], cfg["step"])
            index = index[np.unique(np.linspace(0, len(index) - 1, WINDOWS).round().astype(int))]
            rows.append(index)
            clip += [i] * len(index)
    return np.concatenate(rows), np.array(clip)


def changed_futures(index, clip, n_ctx, seed=0):
    """{name: positions}: the same context, another future."""
    rng, out = np.random.default_rng(seed), {k: index.copy() for k in FUTURES}
    pairs = np.arange(index.shape[1] - n_ctx).reshape(-1, 2)

    def reorder(n):
        while (p := rng.permutation(n))[-1] == n - 1 or (p == np.arange(n)).all():
            pass  # the last one always moves, because it gives the main score
        return p
    for i, row in enumerate(index):
        out["shuffled frames"][i, n_ctx:] = row[n_ctx:][reorder(pairs.size)]
        out["shuffled tubelets"][i, n_ctx:] = row[n_ctx:][pairs[reorder(len(pairs))].ravel()]
        out["other clip"][i, n_ctx:] = index[rng.choice(np.flatnonzero(clip != clip[i])), n_ctx:]
    return out


def other_moments(index, clip, lengths, offset, n_ctx, seed=0):
    """(positions, windows that have one): the later frames come from another normal moment of the same clip."""
    rng, out, found = np.random.default_rng(seed), index.copy(), np.zeros(len(index), bool)
    step = index[0, 1] - index[0, 0]
    block = step * np.arange(index.shape[1] - n_ctx)
    for i, (row, c) in enumerate(zip(index, clip)):
        first = offset[c] + np.arange(lengths[c] - block[-1])
        first = first[(first + block[-1] <= row[0] - FAR) | (first >= row[-1] + FAR)]
        if len(first):
            out[i, n_ctx:], found[i] = rng.choice(first) + block, True
    return out, found


def paired(a, b, clip, group=None, seed=0, samples=2000):
    """Mean of a - b over the clips, its 95% interval and the share of clips where a > b (%).

    The bootstrap draws clips, or whole groups of clips (group: one value per clip number). Windows with NaN, which
    do not have the compared future, are left out."""
    ok = np.isfinite(a - b)
    a, b, clip = a[ok], b[ok], clip[ok]
    clips = np.unique(clip)
    d = np.array([(a - b)[clip == c].mean() for c in clips])
    unit = np.unique(clips if group is None else np.asarray(group)[clips], return_inverse=True)[1]
    total, count = np.bincount(unit, d), np.bincount(unit)
    draw = np.random.default_rng(seed).integers(0, len(total), (samples, len(total)))
    means = total[draw].sum(1) / count[draw].sum(1)
    return [d.mean(), *np.percentile(means, [2.5, 97.5]), 100 * (d > 0).mean()]


@torch.no_grad()
def check_leak(model, frames, index, other, n_ctx, device):
    """Largest change of the context tokens and of the prediction when all later frames are replaced."""
    x, y = (normalise(frames[torch.as_tensor(i)].to(device)) for i in (index, other))
    a, b = model.encode_context(x, n_ctx), model.encode_context(y, n_ctx)
    late = model.encode_late(x, n_ctx) - model.encode_late(y, n_ctx)
    gap = model.predict(a, x, n_ctx) - model.predict(b, y, n_ctx)
    return {"context": (a - b).abs().max().item(), "prediction": gap.abs().max().item(),
            "context, masked after the encoder": late.abs().max().item()}


def check_causal(model, frames, cfg, device, times=6):
    """Changes frame t+1 of one clip and compares the scores until t, and the score at t+1."""
    n, rng = len(frames), np.random.default_rng(0)
    index = window_index([n], [0], cfg["length"], cfg["step"])

    def scores(x):
        e = window_errors(model, x, index, cfg["n_ctx"], device=device)["surprise"]
        return np.stack([frame_scores(index, window_scores(e, k), [n], [0])[0] for k in TUBELETS])
    before, until, after = scores(frames), [], []
    for t1 in rng.choice(index[1:, -1], min(times, len(index) - 1), replace=False):
        x = frames.clone()
        x[t1] = 255 - x[t1]
        d = np.abs(scores(x) - before)
        until.append(np.nanmax(d[:, :t1]))
        after.append(d[:, t1].min())
    return {"until t": float(max(until)), "at t+1": float(min(after))}


def run_step(model, whole, bank, cfg, device, batch):
    """Checks for one distance between frames: the results and the error of every window and later tubelet."""
    n_ctx = cfg["n_ctx"]
    causal = [check_causal(model, whole.frames[at:at + LONG], cfg, device) for at in whole.offset]
    index, clip = normal_index(bank, cfg)
    futures = changed_futures(index, clip, n_ctx)
    few = np.linspace(0, len(index) - 1, 8).astype(int)
    leak = check_leak(model, bank.frames, index[few], futures["other clip"][few], n_ctx, device)
    errors, everywhere = {}, np.ones(len(index), bool)
    moments, found = other_moments(index, clip, bank.lengths, bank.offset, n_ctx)
    todo = {"real": (index, everywhere)} | {k: (i, everywhere) for k, i in futures.items()} | {OTHER: (moments, found)}
    for name, (i, use) in todo.items():
        if use.any():
            for k, v in window_errors(model, bank.frames, i[use], n_ctx, batch, device).items():
                errors[f"{name}, {k}"] = np.full((len(index), v.shape[1]), np.nan)
                errors[f"{name}, {k}"][use] = v.mean((2, 3))
    # which of the later pairs of frames is in the last place, 1 to 4; 4 is the real one
    order = (futures["shuffled tubelets"][:, -1] - index[:, n_ctx - 1]) // cfg["step"] // 2
    checks = {"leak": leak, "causal": {"until t": max(c["until t"] for c in causal),
                                       "at t+1": min(c["at t+1"] for c in causal)}}
    if hasattr(model, "tube_error"):
        own = [model.tube_error(normalise(bank.frames[torch.as_tensor(index[i:i + batch])].to(device))).cpu().numpy()
               for i in range(0, len(index), batch)]
        checks["own task"] = float(clip_mean(np.concatenate(own), clip))
    return checks, errors, clip, order


def score(e, t):
    """The score of the windows from the last tubelet, from all of them or from the tubelet with this number."""
    return e[:, -1] if t == "last" else e.mean(1) if t == "mean" else e[:, t]


def differences(errors, clip, sources, order, keep=None):
    """{comparison: {which tubelets: mean and interval}}: each entry is a paired difference of two errors."""
    keep = np.ones(len(clip), bool) if keep is None else np.isin(clip, keep)
    guesses = [k.split(", ")[1] for k in errors if k.startswith("real, ") and k != REAL]
    later = range(errors[REAL].shape[1])

    def compare(a, b, use=keep):
        return {"clips": paired(a[use], b[use], clip[use]), "sources": paired(a[use], b[use], clip[use], sources)}

    def increase(future, guess, t):
        return score(errors[f"{future}, {guess}"], t) - score(errors[f"real, {guess}"], t)
    changed = [f for f in (*FUTURES, OTHER) if f"{f}, surprise" in errors
               and np.isfinite(errors[f"{f}, surprise"][keep]).any()]
    out = {}
    for g in guesses:
        out[f"{g} - surprise"] = {t: compare(score(errors[f"real, {g}"], t), score(errors[REAL], t))
                                  for t in (*TUBELETS, *later)}
    for f in changed:
        for g in ("surprise", *guesses):
            out[f"{f}: {g}"] = {t: compare(score(errors[f"{f}, {g}"], t), score(errors[f"real, {g}"], t))
                                for t in (*TUBELETS, *later)}
    # analyses added after the first results
    for g in ("copy", "average"):
        for f in changed:
            if f != "other clip":
                out[f"{f}: increase of surprise - increase of {g}"] = {
                    t: compare(increase(f, "surprise", t), increase(f, g, t)) for t in TUBELETS}
    out["copy on the real future - surprise on another clip"] = {
        t: compare(score(errors["real, copy"], t), score(errors["other clip, surprise"], t)) for t in TUBELETS}
    for g in ("surprise", "copy"):
        for i in later[1:]:
            use = keep & (order == i)
            if use.any():
                out[f"shuffled tubelets, pair {i} in the last place: {g}"] = {
                    "last": compare(score(errors[f"shuffled tubelets, {g}"], "last"),
                                    score(errors[f"real, {g}"], "last"), use)}
    return out


def clip_mean(e, clip):
    """Mean over the clips, so that a clip with 4 windows does not count more than one with a single window."""
    ok = np.isfinite(e).reshape(len(e), -1).all(1)
    return np.mean([e[ok & (clip == c)].mean(0) for c in np.unique(clip[ok])], 0)


def verdicts(checks, diff, far_clips):
    """The rules of PLAN.md, phase 4a, fixed before the run; the last two were added after the first results."""
    def above(name):
        return all(diff[name][t]["clips"][1] > 0 for t in TUBELETS)
    out = {"no leak": checks["leak"]["context"] == 0 and checks["leak"]["prediction"] == 0,
           "causal": checks["causal"]["until t"] == 0 and checks["causal"]["at t+1"] > 0,
           "shuffled future": above("shuffled frames: surprise"),
           "better than copy": above("copy - surprise")}
    if "copy_seen - surprise" in diff:
        out["better than copy_seen (stricter)"] = above("copy_seen - surprise")
    return out | {"better than the average (added)": above("average - surprise"),
                  f"{OTHER} (added)": above(f"{OTHER}: surprise") if far_clips >= MIN_CLIPS else None}


def table(results, cfg):
    steps = list(results)
    first = results[steps[0]]

    def rows(names, cell):
        return [f"| {n} | " + " | ".join(cell(results[s], n) for s in steps) + " |" for n in names]

    def header(title):
        return ["", f"| {title} | " + " | ".join(f"Step {s} ({10 / s:.1f} fps)" for s in steps) + " |",
                "|---|" + "---:|" * len(steps)]

    def interval(v):
        return f"{v[0]:+.4f} ({v[1]:+.4f} to {v[2]:+.4f}), {v[3]:.0f}%"

    def differ(title, names, part="diff", unit="clips"):
        cells = [(n, t) for n in names for t in TUBELETS if t in first["diff"][n]]
        return header(title) + [f"| {n}, {t} | " + " | ".join(
            interval(results[s][part][n][t][unit]) if n in results[s][part] else "-" for s in steps) + " |"
            for n, t in cells]
    names = list(first["diff"])
    old = [n for n in names if n.endswith(" - surprise") and "copy" in n and ":" not in n
           or n.split(": ")[0] in FUTURES and n.split(": ")[1] in ("surprise", "copy", "copy_seen")]
    new = [n for n in names if n not in old and (n.startswith("average") or n.startswith(OTHER) and "increase" not in n)]
    after = [n for n in names if "increase" in n or n.startswith(("copy on", "shuffled tubelets, pair"))]
    guesses = [k.split(", ")[1] for k in first["error"] if k.startswith("real, ")]
    lines = [f"# Checks of {cfg['model']}", "",
             f"Normal frames of the development split, at most {WINDOWS} windows of {cfg['length']} frames per clip, "
             f"{cfg['n_ctx']} context frames"
             + (f"; context weights: {cfg['context']}" if "context" in cfg else "")
             + f". Error: mean {'squared' if cfg.get('power') == 2 else 'absolute'} difference per token, "
             "averaged over the clips. No AUC is computed. The rules were fixed before the run; those marked as added, "
             "after the first results of V-JEPA 2.",
             *header("Rule"), *rows(first["verdict"], lambda r, n: {True: "pass", False: "**fail**", None: "too few clips"}[
                 r["verdict"][n]]),
             *header("Data and largest changes"),
             *rows(("clips", "windows", "source videos", f"clips, {OTHER}", f"windows, {OTHER}"), lambda r, n: str(r[n])),
             *rows(first["leak"], lambda r, n: f"{r['leak'][n]:.2g}"),
             *rows(("until t", "at t+1"), lambda r, n: f"{r['causal'][n]:.2g}"),
             *(rows(("own task",), lambda r, n: f"{r[n]:.4f}") if "own task" in first else []), "",
             "context, prediction: change of the context tokens and of the prediction when all later frames are replaced; "
             "until t, at t+1: largest change of the scores until t and smallest change of the score at t+1, when frame "
             "t+1 changes."
             + (" own task: mean squared error with 90% of the places hidden in all frames, as in the pre-training; 1 is "
                "the error of uniform cubes." if "own task" in first else "")]
    for t, title in (("last", "Error, last tubelet"), ("mean", "Error, mean of the later tubelets")):
        lines += header(title) + rows(first["error"], lambda r, n: f"{r['error'][n][t]:.4f}" if n in r["error"] else "-")
    lines += ["", f"The rows of {OTHER} hold only the clips that are long enough, so they are compared with the real "
              "future only through the paired differences below.",
              "", "## Paired differences", "",
              "Mean over the clips, 95% interval from a bootstrap over clips, share of clips with a positive difference. "
              "Changed futures: error with the changed future minus error with the real one."]
    lines += differ("All clips of the step", old)
    lines += differ("Same, bootstrap over source videos", old, unit="sources")
    lines += differ("Only the clips available at every step", old, "common")
    lines += ["", "## Controls added after the first results", "",
              f"average: the mean of the context tubelets at the same place, without the future. {OTHER}: the later frames "
              f"are replaced with consecutive normal frames of the same clip, at least {FAR} frames from every frame of the "
              f"window. A verdict needs at least {MIN_CLIPS} clips."]
    lines += differ("All clips of the step", new) + differ("Same, bootstrap over source videos", new, unit="sources")
    lines += ["", "## Analyses made after the first results", "", "They have no role in the verdict."]
    lines += differ("All clips of the step", after)
    lines += ["", "## Error by distance in the future", "",
              "| Step | Later frames | Until | " + " | ".join(guesses) + " | surprise, shuffled frames | copy - surprise | "
              "average - surprise |", "|---:|---|---:|" + "---:|" * (len(guesses) + 1) + "---|---|"]
    for s in steps:
        r = results[s]
        for i in range(len(r["error"][REAL]["tubelets"])):
            e = [r["error"][k]["tubelets"][i] for k in (*(f"real, {g}" for g in guesses), "shuffled frames, surprise")]
            lines.append(f"| {s} | {2 * i + 1}-{2 * i + 2} | {2 * (i + 1) * s / 10:.1f} s | "
                         + " | ".join(f"{x:.4f}" for x in e) + " | "
                         + " | ".join(interval(r["diff"][f"{g} - surprise"][i]["clips"]) for g in ("copy", "average")) + " |")
    lines += ["", *(f"- {k}: {v}." for k, v in FUTURES.items()),
              "- copy: the target of the last context tubelet, without the future."
              + (" The _seen variants take it from the encoding of the whole window, which has seen the future."
                 if "copy_seen" in guesses else "")]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--steps", type=int, nargs="+", help="distances between frames; default: the one of the file")
    p.add_argument("--clips", type=int, help="only this many clips")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out")
    p.add_argument("--errors", help="npz file for the error of every window")
    a = p.parse_args()
    cfg, device = load_config(a.config), pick_device()
    paths = yaml.safe_load(Path("configs/paths.yaml").read_text())
    dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])[1]
    clips = sample_clips(dev, a.clips)
    model = load_frozen(cfg).to(device)
    whole = ColorBank([c for c in dev if c.num_frames >= LONG][:3], paths["frames"], cfg["size"], normal_only=False)
    bank = ColorBank(clips, paths["frames"], cfg["size"], normal_only=True)
    sources = [c.source for c in bank.clips]
    results, raw = {}, {}
    for step in a.steps or [cfg["step"]]:
        checks, errors, clip, order = run_step(model, whole, bank, cfg | {"step": step}, device, a.batch)
        raw[step] = errors, clip, order
        diff = differences(errors, clip, sources, order)
        far = np.isfinite(errors[f"{OTHER}, surprise"][:, 0]) if f"{OTHER}, surprise" in errors else clip < 0
        far_clips = len(np.unique(clip[far]))
        error = {k: clip_mean(e, clip) for k, e in errors.items()}
        results[step] = checks | {
            "clips": len(np.unique(clip)), "windows": len(clip), "source videos": len({sources[c] for c in clip}),
            "error": {k: {"last": e[-1], "mean": e.mean(), "tubelets": e.tolist()} for k, e in error.items()},
            f"clips, {OTHER}": far_clips, f"windows, {OTHER}": int(far.sum()),
            "diff": diff, "verdict": verdicts(checks, diff, far_clips)}
        print(f"step {step}:", results[step]["verdict"], flush=True)
    common = sorted(set.intersection(*(set(clip) for _, clip, _ in raw.values())))
    for step, (errors, clip, order) in raw.items():
        results[step]["common"] = differences(errors, clip, sources, order, common)
        results[step]["common clips"] = len(common)
    text = table(results, cfg)
    print(text)
    if a.errors:
        Path(a.errors).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.errors, names=[c.name for c in bank.clips], **{
            f"step {s}, {k}": v for s, (e, clip, order) in raw.items() for k, v in {**e, "clip": clip, "order": order}.items()})
    if a.out:
        out = Path(a.out)
        out.write_text(text)
        out.with_suffix(".json").write_text(
            json.dumps({"git": GIT_HASH, "config": cfg, "steps": results}, indent=1, default=float))


if __name__ == "__main__":
    main()
