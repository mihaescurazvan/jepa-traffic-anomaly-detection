"""Usage: python future_checks.py --config configs/vjepa2.yaml [--steps 1 2 3] [--clips 40]
                               [--out results/dota/vjepa2_checks.md] [--errors runs/vjepa2_checks.npz]

Checks of a frozen model on normal frames of the development split, before any AUC: no leak from the future, causal
score, larger error for a shuffled future, smaller error than copying the last context tokens."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from tad.config import load_config
from tad.data.color import ColorBank
from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.future import TUBELETS, frame_scores, window_errors, window_index, window_scores
from tad.models.vjepa2 import load_vjepa2, normalise
from tad.scores import GIT_HASH
from train import pick_device

WINDOWS = 4                 # per clip, evenly spaced over the normal frames
LONG = 60                   # frames of the clips used to check that the score is causal
FUTURES = {"shuffled frames": "later frames in a random order",
           "shuffled tubelets": "pairs of later frames in a random order",
           "other clip": "later frames of another clip"}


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


def paired(a, b, clip, group=None, seed=0, samples=2000):
    """Mean of a - b over the clips, its 95% interval and the share of clips where a > b (%).

    The bootstrap draws clips, or whole groups of clips (group: one value per clip number)."""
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
    k = a.shape[1]
    late = model.context(x)[:, :k] - model.context(y)[:, :k]
    gap = model.predict(a, x, n_ctx) - model.predict(b, y, n_ctx)
    return {"context": (a - b).abs().max().item(), "prediction": gap.abs().max().item(),
            "context, masked after the encoder": late.abs().max().item()}


def check_causal(model, frames, cfg, device, times=6):
    """Changes frame t+1 of one clip and compares the scores until t, and the score at t+1."""
    n, rng = len(frames), np.random.default_rng(0)
    index = window_index([n], [0], cfg["length"], cfg["step"])

    def scores(x):
        e = window_errors(model, x, index, normalise, cfg["n_ctx"], device=device)["surprise"]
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
    errors = {}
    for name, i in {"real": index, **futures}.items():
        for k, v in window_errors(model, bank.frames, i, normalise, n_ctx, batch, device).items():
            errors[f"{name}, {k}"] = v.mean((2, 3))
    return {"leak": leak, "causal": {"until t": max(c["until t"] for c in causal),
                                     "at t+1": min(c["at t+1"] for c in causal)}}, errors, clip


def differences(errors, clip, sources, keep=None):
    """The compared pairs, for the score of the last tubelet, of all tubelets and for every tubelet alone."""
    keep = np.ones(len(clip), bool) if keep is None else np.isin(clip, keep)
    out = {}
    pairs = {f"{c} - surprise": (f"real, {c}", "real, surprise") for c in ("copy", "copy_seen")}
    pairs |= {f"{f}: {k}": (f"{f}, {k}", f"real, {k}") for f in FUTURES for k in ("surprise", "copy", "copy_seen")}
    for name, (a, b) in pairs.items():
        for t in ("last", "mean", *range(errors[a].shape[1])):
            x, y = (e[:, -1] if t == "last" else e.mean(1) if t == "mean" else e[:, t]
                    for e in (errors[a][keep], errors[b][keep]))
            out[f"{name}, {t}"] = {"clips": paired(x, y, clip[keep]), "sources": paired(x, y, clip[keep], sources)}
    return out


def clip_mean(e, clip):
    """Mean over the clips, so that a clip with 4 windows does not count more than one with a single window."""
    return np.mean([e[clip == c].mean(0) for c in np.unique(clip)], 0)


def verdicts(checks, diff):
    """The rules of PLAN.md, phase 4a, fixed before the run."""
    def above(name):
        return all(diff[f"{name}, {t}"]["clips"][1] > 0 for t in TUBELETS)
    return {"no leak": checks["leak"]["context"] == 0 and checks["leak"]["prediction"] == 0,
            "causal": checks["causal"]["until t"] == 0 and checks["causal"]["at t+1"] > 0,
            "shuffled future": above("shuffled frames: surprise"),
            "better than copy": above("copy - surprise"),
            "better than copy_seen (stricter)": above("copy_seen - surprise")}


def table(results, cfg):
    steps = list(results)

    def rows(names, cell):
        return [f"| {n} | " + " | ".join(cell(results[s], n) for s in steps) + " |" for n in names]

    def header(first):
        return ["", f"| {first} | " + " | ".join(f"Step {s} ({10 / s:.1f} fps)" for s in steps) + " |",
                "|---|" + "---:|" * len(steps)]

    def interval(v):
        return f"{v[0]:+.4f} ({v[1]:+.4f} to {v[2]:+.4f}), {v[3]:.0f}%"
    names = list(next(iter(results.values()))["diff"])
    main = [n for n in names if n.endswith(TUBELETS)]
    lines = [f"# Checks of {cfg['model']}", "",
             f"Normal frames of the development split, at most {WINDOWS} windows of {cfg['length']} frames per clip, "
             f"{cfg['n_ctx']} context frames; context weights: {cfg['context']}. Error: mean absolute difference per token, "
             "averaged over the clips. No AUC is computed. The rules were fixed before the run.",
             *header("Rule"), *rows(results[steps[0]]["verdict"], lambda r, n: "pass" if r["verdict"][n] else "**fail**"),
             *header("Data and largest changes"),
             *rows(("clips", "windows", "source videos"), lambda r, n: str(r[n])),
             *rows(results[steps[0]]["leak"], lambda r, n: f"{r['leak'][n]:.2g}"),
             *rows(("until t", "at t+1"), lambda r, n: f"{r['causal'][n]:.2g}"), "",
             "First rows: change of the context tokens and of the prediction when all later frames are replaced; "
             "until t, at t+1: largest change of the scores until t and smallest change of the score at t+1, when frame "
             "t+1 changes."]
    for t, title in (("last", "Error, last tubelet"), ("mean", "Error, mean of the later tubelets")):
        lines += header(title) + rows(results[steps[0]]["error"], lambda r, n: f"{r['error'][n][t]:.4f}")
    lines += ["", "## Paired differences", "",
              "Mean over the clips, 95% interval from a bootstrap over clips, share of clips with a positive difference. "
              "Changed futures: error with the changed future minus error with the real one."]
    lines += header("All clips of the step") + rows(main, lambda r, n: interval(r["diff"][n]["clips"]))
    lines += header("Same, bootstrap over source videos") + rows(main, lambda r, n: interval(r["diff"][n]["sources"]))
    lines += header("Only the clips available at every step") + rows(main, lambda r, n: interval(r["common"][n]["clips"]))
    lines += ["", "## Error by distance in the future", "",
              "| Step | Later frames | Until | surprise | copy | copy_seen | surprise, shuffled frames | copy - surprise |",
              "|---:|---|---:|---:|---:|---:|---:|---|"]
    for s in steps:
        r = results[s]
        for i in range(len(r["error"]["real, surprise"]["tubelets"])):
            e = [r["error"][k]["tubelets"][i] for k in ("real, surprise", "real, copy", "real, copy_seen",
                                                        "shuffled frames, surprise")]
            lines.append(f"| {s} | {2 * i + 1}-{2 * i + 2} | {2 * (i + 1) * s / 10:.1f} s | "
                         + " | ".join(f"{x:.4f}" for x in e) + f" | {interval(r['diff'][f'copy - surprise, {i}']['clips'])} |")
    lines += ["", *(f"- {k}: {v}." for k, v in FUTURES.items()),
              "- copy: the last context tubelet, encoded without the future. copy_seen: the same tubelet from the "
              "encoding of the whole window, which has seen the future."]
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
    model = load_vjepa2(cfg["checkpoint"], cfg["context"]).to(device)
    whole = ColorBank([c for c in dev if c.num_frames >= LONG][:3], paths["frames"], cfg["size"], normal_only=False)
    bank = ColorBank(clips, paths["frames"], cfg["size"], normal_only=True)
    sources = [c.source for c in bank.clips]
    results, raw = {}, {}
    for step in a.steps or [cfg["step"]]:
        checks, errors, clip = run_step(model, whole, bank, cfg | {"step": step}, device, a.batch)
        raw[step] = errors, clip
        diff = differences(errors, clip, sources)
        error = {k: clip_mean(e, clip) for k, e in errors.items()}
        results[step] = checks | {
            "clips": len(np.unique(clip)), "windows": len(clip), "source videos": len({sources[c] for c in clip}),
            "error": {k: {"last": e[-1], "mean": e.mean(), "tubelets": e.tolist()} for k, e in error.items()},
            "diff": diff, "verdict": verdicts(checks, diff)}
        print(f"step {step}:", results[step]["verdict"], flush=True)
    common = sorted(set.intersection(*(set(clip) for _, clip in raw.values())))
    for step, (errors, clip) in raw.items():
        results[step]["common"] = differences(errors, clip, sources, common)
        results[step]["common clips"] = len(common)
    text = table(results, cfg)
    print(text)
    if a.errors:
        Path(a.errors).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.errors, names=[c.name for c in bank.clips], **{
            f"step {s}, {k}": v for s, (e, clip) in raw.items() for k, v in {**e, "clip": clip}.items()})
    if a.out:
        out = Path(a.out)
        out.write_text(text)
        out.with_suffix(".json").write_text(
            json.dumps({"git": GIT_HASH, "config": cfg, "steps": results}, indent=1, default=float))


if __name__ == "__main__":
    main()
