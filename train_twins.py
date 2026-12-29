"""Usage: python train_twins.py --config configs/twins_vjepa2.yaml [--resume] [--overfit 8] [--speed 200]

Trains the latent and the pixel twin on a frozen encoder, on normal frames, both learning rates in the same run, and
scores the development clips at regular steps. A configuration with `continues` starts from the state that another run
kept at its last evaluation with a constant learning rate, so that a larger budget repeats no step. With `seen`, a third
predictor rebuilds the pixels of the context, a diagnostic without an anomaly score."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from tad.config import load_config
from tad.data.color import ColorBank
from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.data.windows import training_index
from tad.eval.metrics import Evaluator, fill_missing
from tad.future import normalise, window_index
from tad.models.frozen import load_frozen
from tad.reconstruction import MAIN
from tad.scores import GIT_HASH
from tad.twins import (SEEN, TARGETS, Trainer, augment, clip_means, encode, half, last_constant, make_predictor, mean_targets,
                       measure, predict, rate, references, score_variants)
from train import batch_positions, pick_device, save_atomic

UNTRAINED = range(5)
OVERFIT = {8: ("average", 0.5), 100: ("average", 0.9)}   # largest error allowed, as a share of the reference
OWN = {"vjepa2": "latent", "vjepa21": "latent", "videomae": "pixel"}   # target of the scores saved by frozen_scores.py


def wait(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return time.time()


def few_windows(index, clip, most=4):
    """At most `most` windows of every clip, evenly spaced."""
    rows = [np.flatnonzero(clip == c) for c in np.unique(clip)]
    return index[np.concatenate([r[np.unique(np.linspace(0, len(r) - 1, most).round().astype(int))] for r in rows])]


def check_causal(backbone, predictors, bank, cfg, device, times=4):
    """The prediction ignores the later frames, and the scores until t ignore frame t+1. Exact, or the run stops."""
    n = min(int(bank.lengths[0]), 50)
    frames = bank.frames[bank.offset[0]:bank.offset[0] + n]
    index = window_index([n], [0], cfg["length"], cfg["step"])

    def guesses(x):
        clip = normalise(x[torch.as_tensor(index[:4])].to(device))
        with torch.no_grad(), half(device):
            context = encode(backbone, clip, cfg["n_ctx"])[0]
            return {k: predict(p, context, backbone.split(clip, cfg["n_ctx"]), k.split("_")[0]) for k, p in predictors.items()}

    def scores(x):
        twins = {k: p for k, p in predictors.items() if not k.startswith(SEEN)}
        errors = measure(backbone, twins, x, index, cfg["n_ctx"], 16, device, controls=True)
        return {(k, v): s[0] for k, e in errors.items() for v, s in score_variants(e, index, [n], [0]).items()}
    before = guesses(frames)
    # another future for the first window only: the others share its frames
    x = frames.clone()
    x[torch.as_tensor(index[0][cfg["n_ctx"]:])] = 255 - x[torch.as_tensor(index[0][cfg["n_ctx"]:])]
    leak = max(float((v[0] - before[k][0]).abs().max()) for k, v in guesses(x).items())
    first, worst, still = scores(frames), 0, []
    for t in np.random.default_rng(0).choice(index[1:, -1], min(times, len(index) - 1), replace=False):
        x = frames.clone()
        x[t] = 255 - x[t]
        after = scores(x)
        for k in first:
            worst = max(worst, np.nanmax(np.abs(after[k][:t] - first[k][:t])))
            if k[1] == MAIN and after[k][t] == first[k][t]:
                still.append(k[0])
    print(f"causal check: change of the prediction with another future {leak:.2g}, largest change of a score until t "
          f"{worst:.2g}, scores that ignore frame t+1: {sorted(set(still)) or 'none'}", flush=True)
    if leak or worst or still:
        sys.exit("FAILED: the scores are not causal")


def check_saved(backbone, dev, index, cfg, device, limit=1e-4, n=512):
    """The references must be those of frozen_scores.py on the same windows; the difference of bfloat16 is only shown."""
    path = Path(f"runs/frozen_dev/{cfg['model']}/step{cfg['step']}_errors_000000.npz")
    if not path.exists():
        print(f"{path} is not here: the references are not compared")
        return
    with np.load(path) as f:
        saved = {f"{OWN[cfg['model']]}_{k}": f[k][:n] for k in ("copy", "average")}
    exact = measure(backbone, {}, dev.frames, index[:n], cfg["n_ctx"], 16, device, controls=True, exact=True)
    fast = measure(backbone, {}, dev.frames, index[:n], cfg["n_ctx"], 16, device, controls=True)
    for k, v in saved.items():
        gap, rounding = np.abs(exact[k] - v).max(), np.abs(fast[k] - v).max()
        print(f"{k}: mean {v.mean():.4f}, largest difference to {path.parent}: {gap:.2g}; in bfloat16 {rounding:.2g}", flush=True)
        if gap > limit:
            sys.exit("FAILED: the references are not those of the frozen scores")


def evaluate(backbone, predictors, sets, cfg, device, label, run, **controls):
    """Region errors on disk; for every predictor the errors per clip on normal frames and, for the twins and their
    references, the metrics on dev."""
    (fit, fit_index), (dev, dev_index, normal) = sets
    errors = measure(backbone, predictors, dev.frames, dev_index, cfg["n_ctx"], 32, device, **controls)
    save_atomic(run / f"errors_{label}.npz", lambda p: write_npz(p, errors))
    seen = measure(backbone, predictors, fit.frames, fit_index, cfg["n_ctx"], 32, device, **controls)
    labels, rows = [c.labels for c in dev.clips], {}
    for k, e in errors.items():
        rows[k] = {"dev": clip_means(e[normal], dev.clip_of(dev_index[normal])).round(6).tolist(),
                   "fit": clip_means(seen[k], fit.clip_of(fit_index)).round(6).tolist()}
        if not k.startswith(SEEN):
            scores = score_variants(e, dev_index, dev.lengths, dev.offset)
            rows[k]["scores"] = {v: {m: round(float(x), 2) for m, x in Evaluator(fill_missing(s), labels)().items()}
                                 for v, s in scores.items()}
    return rows


def write_npz(path, arrays):
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def show(rows, controls, title):
    print(title)
    for k, r in rows.items():
        t = k.split("_")[0]
        if t == SEEN:
            print(f"  {k:18s} " + "; ".join(f"{s} {np.mean(r[s]):.4f} ({np.mean(r[s]) / np.mean(controls[SEEN + '_constant'][s]):.3f} "
                                            "of the constant)" for s in ("dev", "fit")), flush=True)
            continue
        parts = [f"{s} {np.mean(r[s]):.4f} ({np.mean(r[s]) / np.mean(controls[t + '_copy'][s]):.3f} of the copy, "
                 f"{np.mean(r[s]) / np.mean(controls[t + '_average'][s]):.3f} of the average)" for s in ("dev", "fit")]
        m = r["scores"][MAIN]
        print(f"  {k:18s} " + "; ".join(parts) + f"; auc_onset {m['auc_onset']:.1f}, auc {m['auc']:.1f}", flush=True)


def overfit(trainer, backbone, bank, index, cfg, steps, run, device):
    """Trains on a few windows, whose tokens are computed once. The learning rates follow the schedule of the training."""
    parts = []
    for i in range(0, len(index), 8):
        with half(device):
            parts.append(encode(backbone, normalise(bank.frames[torch.as_tensor(index[i:i + 8], device=device)]), cfg["n_ctx"]))
    context = torch.cat([p[0] for p in parts])
    future, known = ({t: torch.cat([p[j][t] for p in parts]) for t in TARGETS} for j in (1, 2))
    clip = torch.empty(len(index), 3, cfg["length"], cfg["size"], cfg["size"], device=device)
    ids, per_t = backbone.split(clip, cfg["n_ctx"]), (cfg["size"] // backbone.patch) ** 2
    reference = {f"{t}_{k}": float((g - future[t]).abs().mean()) for t in TARGETS
                 for k, g in references(known[t], future[t], per_t).items()}
    print(f"{len(index)} windows; errors of the references: "
          + ", ".join(f"{k} {v:.4f}" for k, v in reference.items()), flush=True)

    @torch.no_grad()
    def errors():
        out = {}
        for k, model in trainer.predictors.items():
            total = 0
            for i in range(0, len(index), 8):
                rows = slice(i, i + 8)
                with half(device):
                    guess = predict(model, context[rows], [x[rows] for x in ids])
                total += float((guess - future[k.split("_")[0]][rows]).abs().mean((1, 2)).sum())
            out[k] = total / len(index)
        return out
    log, start = [{"step": 0, **errors()}], time.time()
    for step in range(steps):
        rows = torch.as_tensor(batch_positions(step, len(index), cfg["batch"], cfg["seed"]), device=device)
        trainer.step(step, steps, context[rows], [x[rows] for x in ids], {t: z[rows] for t, z in future.items()})
        if (step + 1) % 100 == 0:
            log.append({"step": step + 1, **errors()})
            print(f"step {step + 1}  " + "  ".join(f"{k} {v:.4f} ({100 * v / reference[k.split('_')[0] + '_average']:.0f}%)"
                                                   for k, v in log[-1].items() if k != "step")
                  + f"  {time.time() - start:.0f} s", flush=True)
    save_atomic(run / "log.json", lambda p: p.write_text(json.dumps(
        {"config": cfg, "git": GIT_HASH, "reference": reference, "train": log, "stopped": trainer.stopped})))
    name, share = OVERFIT[len(index)]
    passed = {}
    for t in TARGETS:
        # a twin passes with at least one of its two learning rates; the same rule for both
        limit = min(share * reference[f"{t}_{name}"], reference[f"{t}_copy"])
        passed[t] = min(v for k, v in log[-1].items() if k.startswith(t)) <= limit
        print(f"{t}: limit {limit:.4f}, {'passed' if passed[t] else 'FAILED'}", flush=True)
    if not all(passed.values()):
        sys.exit("FAILED: a twin does not fit a few windows")


def train_step(trainer, backbone, bank, index, cfg, step, device):
    """Step from 0 on. Returns the losses and the seconds of the encoder and of the predictors."""
    rows = batch_positions(step, len(index), cfg["batch"], cfg["seed"])
    start = wait(device)
    x = bank.frames[torch.as_tensor(index[rows], device=bank.frames.device)]
    clip = normalise(augment(x, np.random.default_rng([cfg["seed"], step, 1]), cfg["flip"], cfg["light"]))
    with half(device):
        context, future, _ = encode(backbone, clip, cfg["n_ctx"])
    middle = wait(device)
    losses = trainer.step(step, cfg["steps"], context, backbone.split(clip, cfg["n_ctx"]), future)
    return losses, middle - start, wait(device) - middle


def link(source, target):
    """A second name for a file, without a copy. The runs replace their files, so the kept one does not change."""
    tmp = target.with_name(target.name + ".tmp")
    tmp.unlink(missing_ok=True)
    os.link(source, tmp)
    os.replace(tmp, target)


def keep_constant(run, names):
    """Keeps last.pt, with the optimisers, and the best weights so far. constant.pt comes last: it marks the end."""
    if not (run / "constant.pt").exists():
        for k in names:
            link(run / f"best_{k}.pt", run / f"constant_best_{k}.pt")
        link(run / "last.pt", run / "constant.pt")


def continued_state(cfg, run, device):
    """The kept state of the run in `continues`; its best weights become those of this run."""
    source = run.parent / cfg["continues"]
    state = torch.load(source / "constant.pt", map_location=device, weights_only=True)
    old, free = state["log"]["config"], ("steps", "rise", "continues", "keep")
    changed = [k for k in cfg if k not in free and cfg[k] != old.get(k)]
    if changed:
        raise ValueError(f"{changed} differ from {source}")
    for step in range(state["step"]):
        a, b = (rate(step, c["steps"], c["warmup"], c["start_lr"], c["rise"]) for c in (old, cfg))
        if a != b:
            raise ValueError(f"the learning rate of step {step} is not that of {source}")
    for k in state["predictors"]:
        link(source / f"constant_best_{k}.pt", run / f"best_{k}.pt")
    state["log"] |= {"config": cfg, "git": GIT_HASH,
                     "continued": {"run": source.name, "step": state["step"], "git": state["git"]}}
    return state


def memory(device):
    return f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if device == "cuda" else "not measured"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from last.pt, if there is one")
    ap.add_argument("--overfit", type=int, choices=list(OVERFIT), help="only this number of windows, from different clips")
    ap.add_argument("--overfit-steps", type=int, default=2000)
    ap.add_argument("--speed", type=int, help="only measure this number of steps, on 300 clips")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--paths", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg, device = load_config(a.config), pick_device()
    name = Path(a.config).stem + (f"_overfit{a.overfit}" if a.overfit else "")
    paths, run = yaml.safe_load(Path(a.paths).read_text()), Path("runs") / name
    print(f"{name} on {device}, git {GIT_HASH}\n{json.dumps(cfg)}", flush=True)
    start = time.time()
    span = (cfg["length"] - 1) * cfg["step"]
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    fit = [c for c in fit if c.start > span]
    if a.overfit or a.speed:
        fit = sample_clips(fit, a.overfit or 300, cfg["seed"])
    bank = ColorBank(fit, paths["frames"], cfg["size"], normal_only=True, device=device, workers=a.workers)
    index = training_index(bank, cfg["length"], [cfg["step"]])
    clip = bank.clip_of(index)
    print(f"{len(fit)} clips, {len(bank.frames)} normal frames, {len(index)} windows, loaded in "
          f"{time.time() - start:.0f} s", flush=True)
    backbone = load_frozen({"power": 1, **cfg}).to(device)
    trainer = Trainer(cfg, device)
    print("parameters: " + ", ".join(f"{k} {sum(p.numel() for p in m.parameters()):,}" for k, m in trainer.predictors.items()))

    if a.overfit:
        run.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(cfg["seed"])
        index = np.stack([rng.permutation(index[clip == i])[0] for i in range(len(bank.clips))])
        overfit(trainer, backbone, bank, index, cfg, a.overfit_steps, run, device)
        return
    if a.speed:
        seconds = [train_step(trainer, backbone, bank, index, cfg, i, device)[1:] for i in range(a.speed)][10:]
        encoder, predictors = np.mean(seconds, 0)
        begin = wait(device)
        measure(backbone, trainer.predictors, bank.frames, index[:640], cfg["n_ctx"], 32, device)
        print(f"per 1,000 windows: encoder {1000 * encoder / cfg['batch']:.1f} s, four predictors "
              f"{1000 * predictors / cfg['batch']:.1f} s, evaluation {1000 * (wait(device) - begin) / 640:.1f} s; memory {memory(device)}")
        return

    run.mkdir(parents=True, exist_ok=True)
    dev = ColorBank(dev, paths["frames"], cfg["size"], normal_only=False, device=device, workers=a.workers)
    dev_index = window_index(dev.lengths, dev.offset, cfg["length"], cfg["step"])
    dev_clip = dev.clip_of(dev_index)
    normal = dev_index[:, -1] - dev.offset[dev_clip] < np.array([c.start for c in dev.clips])[dev_clip]
    # as many training clips as development clips, to see whether the predictors overfit
    seen = {c.name for c in sample_clips(fit, len(dev.clips))}
    use = np.array([c.name in seen for c in bank.clips])[clip]
    sets = (bank, few_windows(index[use], clip[use])), (dev, dev_index, normal)
    print(f"{len(dev_index)} development windows, {normal.sum()} normal; {len(sets[0][1])} training windows for the comparison", flush=True)
    check_saved(backbone, dev, dev_index, cfg, device)
    check_causal(backbone, trainer.predictors, dev, cfg, device)

    first = 0
    log = {"config": cfg, "git": GIT_HASH, "windows": len(index), "train": [], "points": []}
    resumed = a.resume and (run / "last.pt").exists()
    if resumed or cfg["continues"]:
        state = (torch.load(run / "last.pt", map_location=device, weights_only=True) if resumed
                 else continued_state(cfg, run, device))
        if state["log"]["config"] != cfg:
            raise ValueError(f"{run}/last.pt was trained with another configuration")
        first, log = state["step"], state["log"]
        if first == cfg["steps"]:
            print("already finished")
            return
        trainer.load(state)
        del state
        if cfg["keep"] and first == last_constant(cfg):   # the job may have stopped before the files were kept
            keep_constant(run, trainer.predictors)
        print(f"continues from step {first}", flush=True)
    else:
        begin = wait(device)
        rng = np.random.default_rng(0)
        one = np.stack([rng.permutation(index[clip == i])[0] for i in np.unique(clip)])   # one window per training clip
        constant = mean_targets(backbone, bank.frames, one, cfg["n_ctx"], 32, device)
        if not cfg["seen"]:
            del constant[SEEN]
        untrained = {f"{t}_untrained{s}": make_predictor(t, cfg["size"], s).to(device) for t in TARGETS for s in UNTRAINED}
        log["controls"] = evaluate(backbone, untrained, sets, cfg, device, "controls", run, constant=constant, controls=True)
        del untrained
        show(log["controls"], log["controls"], f"references without training, {wait(device) - begin:.0f} s")

    losses, seconds = [], []
    for step in range(first, cfg["steps"]):
        loss, *spent = train_step(trainer, backbone, bank, index, cfg, step, device)
        losses.append(loss)
        seconds.append(spent)
        done = step + 1
        if done % 50 == 0:
            mean = {k: float(np.mean([float(x[k]) for x in losses if k in x])) for k in losses[-1]}
            encoder, predictors = np.mean(seconds, 0)
            log["train"].append({"step": done, "encoder_s": round(float(encoder), 4), "predictors_s": round(float(predictors), 4), **mean})
            print(f"step {done}/{cfg['steps']}  epoch {done * cfg['batch'] / len(index):.2f}  "
                  + "  ".join(f"{k} {v:.4f}" for k, v in mean.items()) + f"  encoder {encoder:.2f} s, predictors {predictors:.2f} s per step"
                  + (f"  stopped: {trainer.stopped}" if trainer.stopped else ""), flush=True)
            losses, seconds = [], []
        if done % cfg["eval_every"] == 0:
            begin = wait(device)
            rows = evaluate(backbone, trainer.predictors, sets, cfg, device, f"step{done:06d}", run)
            if isinstance(cfg["predictors"], dict):     # the training steps are already chosen
                for k in (k for k, at in cfg["predictors"].items() if at == done):
                    save_atomic(run / f"chosen_{k}.pt", lambda p: torch.save(
                        {"model": trainer.predictors[k].state_dict(), "config": cfg, "step": done, "git": GIT_HASH}, p))
            for k, r in rows.items():
                if isinstance(cfg["predictors"], dict) or "scores" not in r:
                    continue
                best = max((p["rows"][k]["scores"][MAIN]["auc_onset"] for p in log["points"]), default=-1)
                if r["scores"][MAIN]["auc_onset"] > best:
                    save_atomic(run / f"best_{k}.pt", lambda p: torch.save(
                        {"model": trainer.predictors[k].state_dict(), "config": cfg, "step": done, "git": GIT_HASH}, p))
            log["points"].append({"step": done, "seconds": round(wait(device) - begin, 1), "rows": rows})
            state = trainer.state()
            if done == cfg["steps"]:
                del state["optimizers"]
            save_atomic(run / "last.pt", lambda p: torch.save({**state, "step": done, "git": GIT_HASH, "log": log}, p))
            save_atomic(run / "log.json", lambda p: p.write_text(json.dumps(log)))
            if cfg["keep"] and done == last_constant(cfg):
                keep_constant(run, trainer.predictors)
            show(rows, log["controls"], f"step {done}, evaluated in {log['points'][-1]['seconds']:.0f} s")
    check_causal(backbone, trainer.predictors, dev, cfg, device)
    print(f"DONE in {(time.time() - start) / 60:.1f} min, memory {memory(device)}", flush=True)


if __name__ == "__main__":
    main()
