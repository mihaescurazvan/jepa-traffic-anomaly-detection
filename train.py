"""Usage: python train.py --config configs/convae.yaml [--resume] [--overfit 100]

Trains a model on the normal frames of the training clips and scores the development clips at regular steps."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from tad.config import load_config
from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.data.windows import FrameBank, chunk_index, sliding_index, training_index
from tad.eval.metrics import Evaluator
from tad.models.convae import ConvAE, reconstruction_loss, squared_error
from tad.reconstruction import VARIANTS, clip_scores, frame_errors, window_errors
from tad.scores import GIT_HASH, save_scores


def pick_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def save_atomic(path, write):
    """A job stopped while writing leaves the old file intact."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def batch_positions(step, n, batch, seed):
    """Rows of the training batch at a step. It depends only on the step, so a resumed run sees the same batches."""
    per_epoch = max(n // batch, 1)
    order = np.random.default_rng([seed, step // per_epoch]).permutation(n)
    return order[step % per_epoch * batch:][:batch]


def evaluate_dev(model, dev, index, normal, chunks, cfg, step, name, out):
    """Writes the score files of one training step and returns its row of the log."""
    errors = window_errors(model, dev, index, squared_error)
    frames = frame_errors(index, errors)
    labels = [c.labels for c in dev.clips]
    info = {"config": name, "seed": cfg["seed"], "step": step}
    row = {"step": step, "error_normal": float(errors[normal][..., 0].mean()),
           # per position in the window: a frame at the edge of a window has less context
           "error_by_position": errors[normal][..., 0].mean(0).round(6).tolist(), "variants": {}}
    for v in VARIANTS:
        scores = clip_scores(dev, frames, v)
        save_scores(out / f"step{step:06d}_{v}.npz", scores, info)
        row["variants"][v] = {k: round(float(x), 2) for k, x in Evaluator(list(scores.values()), labels)().items()}
    position, real = chunks
    official = clip_scores(dev, frame_errors(position, window_errors(model, dev, position, squared_error), real),
                           "mean_s1")
    save_scores(out / f"step{step:06d}_official.npz", official, info)
    row["official"] = {k: round(float(x), 2) for k, x in Evaluator(list(official.values()), labels)().items()}
    return row


def overfit(model, optimizer, bank, index, cfg, steps, run):
    """Trains on a few windows only. The error should fall far below the variance of the pixels."""
    x = bank.batch(index)
    variance = float(((x - x.mean((1, 2, 3), keepdim=True)) ** 2).mean())
    print(f"{len(index)} windows, pixel variance {variance:.5f}", flush=True)
    log, start = [], time.time()
    for step in range(steps):
        loss = train_step(model, optimizer, x[batch_positions(step, len(index), cfg["batch"], cfg["seed"])], cfg)
        if step % 10 == 0 or step == steps - 1:
            log.append([step, float(loss) * 2 / x[0].numel()])
            if step % 100 == 0 or step == steps - 1:
                print(f"step {step}  error per pixel {log[-1][1]:.5f}  {time.time() - start:.0f} s", flush=True)
    model.eval()
    final = np.mean([float(squared_error(model, x[i:i + 20]).mean()) for i in range(0, len(x), 20)])
    print(f"evaluation mode: error per pixel {final:.5f}, {100 * final / variance:.1f}% of the variance", flush=True)
    (run / "log.json").write_text(json.dumps({"variance": variance, "train": log, "final": float(final)}))


def train_step(model, optimizer, x, cfg):
    model.train()
    loss = reconstruction_loss(model(x), x)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
    optimizer.step()
    return loss.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from last.pt, if there is one")
    ap.add_argument("--overfit", type=int, default=None, help="only this number of windows, from different clips")
    ap.add_argument("--overfit-steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--paths", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg, name = load_config(a.config), Path(a.config).stem + "_overfit" * bool(a.overfit)
    paths = yaml.safe_load(Path(a.paths).read_text())
    run, out, device = Path("runs") / name, Path(paths["scores"]) / name, pick_device()
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = True

    start = time.time()
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    if a.overfit:
        long_enough = [c for c in fit if c.start >= cfg["frames"]]
        fit = sample_clips(long_enough, a.overfit, cfg["seed"])
    bank = FrameBank(fit, paths["frames"], cfg["size"], normal_only=True, device=device, workers=a.workers)
    index = training_index(bank, cfg["frames"], cfg["frame_steps"])
    model = ConvAE(cfg["frames"]).to(device)
    optimizer = {"adagrad": torch.optim.Adagrad, "adam": torch.optim.Adam}[cfg["optimizer"]](
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    print(f"{name} on {device}, git {GIT_HASH}, {len(bank.clips)} clips, {len(bank.frames)} normal frames, "
          f"{len(index)} windows, loaded in {time.time() - start:.0f} s\n{json.dumps(cfg)}", flush=True)
    if a.overfit:
        clip = np.searchsorted(bank.offset, index[:, 0], side="right") - 1
        rng = np.random.default_rng(cfg["seed"])
        index = np.stack([rng.permutation(index[clip == i])[0] for i in range(len(bank.clips))])
        overfit(model, optimizer, bank, index, cfg, a.overfit_steps, run)
        return

    dev = FrameBank(dev, paths["frames"], cfg["size"], normal_only=False, device=device, workers=a.workers)
    dev_index, normal = sliding_index(dev, cfg["frames"])
    chunks = chunk_index(dev, cfg["frames"])
    first, log = 0, {"config": cfg, "git": GIT_HASH, "windows": len(index), "train": [], "points": []}
    if a.resume and (run / "last.pt").exists():
        state = torch.load(run / "last.pt", map_location=device, weights_only=True)
        if state["log"]["config"] != cfg:
            raise ValueError(f"{run}/last.pt was trained with another configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first, log = state["step"], state["log"]
        print(f"continues from step {first}", flush=True)

    losses, clock = [], time.time()
    for step in range(first + 1, cfg["steps"] + 1):
        rows = batch_positions(step - 1, len(index), cfg["batch"], cfg["seed"])
        losses.append(train_step(model, optimizer, bank.batch(index[rows]), cfg))
        if step % 100 == 0:
            # per pixel, to compare windows of different lengths
            loss = float(torch.stack(losses).mean()) * 2 / (cfg["frames"] * cfg["size"] ** 2)
            speed = len(losses) / (time.time() - clock)
            log["train"].append([step, loss])
            print(f"step {step}/{cfg['steps']}  epoch {step * cfg['batch'] / len(index):.2f}  error per pixel "
                  f"{loss:.5f}  {speed:.1f} steps/s", flush=True)
            if not np.isfinite(loss):
                raise FloatingPointError(f"loss {loss} at step {step}")
            losses, clock = [], time.time()
        if step % cfg["eval_every"] == 0:
            t = time.time()
            row = evaluate_dev(model, dev, dev_index, normal, chunks, cfg, step, name, out)
            row["epoch"] = round(step * cfg["batch"] / len(index), 2)
            best = max((max(m["auc_onset"] for m in p["variants"].values()) for p in log["points"]), default=-1)
            log["points"].append(row)
            weights = {"model": model.state_dict(), "config": cfg, "step": step, "git": GIT_HASH}
            save_atomic(run / f"step{step:06d}.pt", lambda p: torch.save(weights, p))
            if max(m["auc_onset"] for m in row["variants"].values()) > best:
                save_atomic(run / "best.pt", lambda p: torch.save(weights, p))
            save_atomic(run / "last.pt", lambda p: torch.save(
                {**weights, "optimizer": optimizer.state_dict(), "log": log}, p))
            save_atomic(run / "log.json", lambda p: p.write_text(json.dumps(log)))
            print(f"dev at step {step}: error on normal frames {row['error_normal']:.5f}, {time.time() - t:.0f} s")
            for k, m in [*row["variants"].items(), ("official", row["official"])]:
                print(f"  {k:9s} " + "  ".join(f"{x} {m[x]:.1f}" for x in ("auc", "auc_minmax", "auc_position",
                                                                           "auc_onset")), flush=True)
            clock = time.time()


if __name__ == "__main__":
    main()
