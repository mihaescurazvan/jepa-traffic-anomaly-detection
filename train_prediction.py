"""Usage: python train_prediction.py --config configs/anopred.yaml [--resume] [--overfit 100] [--speed 300]

Trains the future frame prediction on normal frames and scores the development clips at regular steps."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from tad.config import load_config
from tad.data.color import ColorBank
from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.data.windows import sliding_index, training_index
from tad.eval.metrics import Evaluator, fill_missing
from tad.models.anopred import (CopyLast, Discriminator, Flow, Generator, discriminator_loss, generator_losses,
                                squared_error)
from tad.reconstruction import MAIN, VARIANTS, causal_errors, clip_scores, window_errors
from tad.scores import GIT_HASH, save_scores
from train import batch_positions, pick_device, save_atomic


class Trainer:
    """Generator, optional discriminator, frozen optical flow and their optimisers."""

    def __init__(self, cfg, device):
        torch.manual_seed(cfg["seed"])
        self.cfg = cfg
        self.model = Generator(cfg["frames"]).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["lr"])
        self.flow = Flow(cfg["flow_weights"]).to(device) if cfg["w_flow"] else None
        self.disc = Discriminator().to(device) if cfg["w_adversarial"] else None
        if self.disc:
            self.disc_optimizer = torch.optim.Adam(self.disc.parameters(), lr=cfg["lr_discriminator"])

    def step(self, x):
        """One update on a batch of windows; returns the terms of the loss before weighting."""
        output, terms = self.model(x[:, :-1]), {}
        if self.disc:
            terms["discriminator"] = discriminator_loss(self.disc, output, x[:, -1])
            self.disc_optimizer.zero_grad()
            terms["discriminator"].backward()
            self.disc_optimizer.step()
            self.disc.requires_grad_(False)
        losses = generator_losses(output, x, self.cfg, self.flow, self.disc)
        self.optimizer.zero_grad()
        sum(self.cfg[f"w_{k}"] * v for k, v in losses.items()).backward()
        self.optimizer.step()
        if self.disc:
            self.disc.requires_grad_(True)
        return {k: v.detach() for k, v in (losses | terms).items()}

    def parts(self):
        parts = {"model": self.model, "optimizer": self.optimizer}
        return parts | ({"disc": self.disc, "disc_optimizer": self.disc_optimizer} if self.disc else {})

    def state(self):
        return {k: p.state_dict() for k, p in self.parts().items()}

    def load(self, state):
        for k, p in self.parts().items():
            p.load_state_dict(state[k])


def clip_errors(bank, index, errors):
    """Mean error of the whole frame for every clip that has windows."""
    clip = bank.clip_of(index)
    return [round(float(errors[clip == i, -1, 0].mean()), 7) for i in np.unique(clip)]


def evaluate(model, sets, cfg, step, name, out):
    """Writes the score files and returns the metrics on dev and the errors per clip on normal frames of fit and dev."""
    (fit, fit_index), (dev, dev_index, normal) = sets
    errors = window_errors(model, dev, dev_index, squared_error)
    causal = causal_errors(dev_index, errors)
    scores = {v: clip_scores(dev, causal, v) for v in VARIANTS}
    # -PSNR with the constant maximum 1: the same order of the frames, but another AUC after min-max per clip
    scores["psnr"] = {k: 10 * np.log10(np.maximum(s, 1e-10)) for k, s in scores[MAIN].items()}
    row = {"step": step, "scores": {},
           "fit": clip_errors(fit, fit_index, window_errors(model, fit, fit_index, squared_error)),
           "dev": clip_errors(dev, dev_index[normal], errors[normal])}
    row["error_normal"] = float(errors[normal][..., 0].mean())
    for v, s in scores.items():
        label = "copy" if step is None else f"step{step:06d}"
        save_scores(out / f"{label}_{v}.npz", s, {"config": name, "seed": cfg["seed"], "step": step})
        m = Evaluator(fill_missing(s.values()), [c.labels for c in dev.clips])()
        row["scores"][v] = {k: round(float(x), 2) for k, x in m.items()}
    return row


def show(row, copy, title):
    print(f"{title}: error on normal frames of dev {row['error_normal']:.5f}; mean of the clips: "
          + ", ".join(f"{s} {np.mean(row[s]):.5f} ({np.mean(row[s]) / np.mean(copy[s]):.3f} of the copy)"
                      for s in ("fit", "dev")))
    for k, m in row["scores"].items():
        print(f"  {k:9s} " + "  ".join(f"{x} {m[x]:.1f}" for x in ("auc", "auc_minmax", "auc_position", "auc_onset")),
              flush=True)


def overfit(trainer, bank, index, cfg, steps, run):
    """Trains on a few windows only. The error should fall far below the one of copying the last frame."""
    x = bank.batch(index).cpu()
    device = bank.frames.device

    def error(model):
        return float(np.mean([float(squared_error(model, w[None].to(device)).mean()) for w in x]))
    copy, log, start = error(CopyLast()), [], time.time()
    print(f"{len(index)} windows, error of the copied frame {copy:.5f}", flush=True)
    for step in range(1, steps + 1):
        terms = trainer.step(x[batch_positions(step - 1, len(index), cfg["batch"], cfg["seed"])].to(device))
        if step % 100 == 0:
            log.append({"step": step, "error": error(trainer.model), **{k: float(v) for k, v in terms.items()}})
            print("  ".join(f"{k} {v:.5g}" for k, v in log[-1].items()) + f"  {time.time() - start:.0f} s", flush=True)
    (run / "log.json").write_text(json.dumps({"copy": copy, "train": log}))
    print(f"final error {log[-1]['error']:.5f}, {100 * log[-1]['error'] / copy:.1f}% of the copy")


def speed(trainer, cfg, steps, device):
    """Steps per second on random frames, without reading the images."""
    x = torch.rand(cfg["batch"], cfg["frames"], 3, cfg["size"], cfg["size"], device=device) * 2 - 1
    for i in range(steps + 20):
        if i == 20:
            float(terms["intensity"])  # waits for the device
            start = time.time()
        terms = trainer.step(x)
    float(terms["intensity"])
    rate = steps / (time.time() - start)
    print(f"{rate:.2f} steps/s, {cfg['steps'] / rate / 3600:.2f} h for {cfg['steps']} steps without evaluations")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from last.pt, if there is one")
    ap.add_argument("--overfit", type=int, default=None, help="only this number of windows, from different clips")
    ap.add_argument("--overfit-steps", type=int, default=2000)
    ap.add_argument("--speed", type=int, default=None, help="only measure this number of steps")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--paths", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg, name = load_config(a.config), Path(a.config).stem + "_overfit" * bool(a.overfit)
    paths = yaml.safe_load(Path(a.paths).read_text())
    run, out, device = Path("runs") / name, Path(paths["scores"]) / name, pick_device()
    torch.backends.cudnn.benchmark = True
    trainer = Trainer(cfg, device)
    print(f"{name} on {device}, git {GIT_HASH}\n{json.dumps(cfg)}", flush=True)
    if a.speed:
        speed(trainer, cfg, a.speed, device)
        return
    run.mkdir(parents=True, exist_ok=True)

    start = time.time()
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    long_enough = [c for c in fit if c.start >= cfg["frames"]]
    if a.overfit:
        fit = sample_clips(long_enough, a.overfit, cfg["seed"])
    bank = ColorBank(fit, paths["frames"], cfg["size"], normal_only=True, device=device, workers=a.workers)
    index = training_index(bank, cfg["frames"], cfg["frame_steps"])
    print(f"{len(bank.clips)} clips, {len(bank.frames)} normal frames, {len(index)} windows, loaded in "
          f"{time.time() - start:.0f} s", flush=True)
    if a.overfit:
        clip, rng = bank.clip_of(index), np.random.default_rng(cfg["seed"])
        index = np.stack([rng.permutation(index[clip == i])[0] for i in range(len(bank.clips))])
        overfit(trainer, bank, index, cfg, a.overfit_steps, run)
        return

    # as many training clips as development clips, to see whether the model overfits
    seen = {c.name for c in sample_clips(long_enough, len(dev))}
    fit_index = index[np.array([c.name in seen for c in bank.clips])[bank.clip_of(index)]]
    dev = ColorBank(dev, paths["frames"], cfg["size"], normal_only=False, device=device, workers=a.workers)
    sets = (bank, fit_index), (dev, *sliding_index(dev, cfg["frames"]))
    first, log = 0, {"config": cfg, "git": GIT_HASH, "windows": len(index), "train": [], "points": []}
    if a.resume and (run / "last.pt").exists():
        state = torch.load(run / "last.pt", map_location=device, weights_only=True)
        if state["log"]["config"] != cfg:
            raise ValueError(f"{run}/last.pt was trained with another configuration")
        trainer.load(state)
        first, log = state["step"], state["log"]
        print(f"continues from step {first}", flush=True)
    else:
        log["copy"] = evaluate(CopyLast(), sets, cfg, None, name, out)
        show(log["copy"], log["copy"], "copy of the last frame")

    terms, clock = [], time.time()
    for step in range(first + 1, cfg["steps"] + 1):
        terms.append(trainer.step(bank.batch(index[batch_positions(step - 1, len(index), cfg["batch"], cfg["seed"])])))
        if step % 100 == 0:
            mean = {k: float(torch.stack([t[k] for t in terms]).mean()) for k in terms[0]}
            rate = len(terms) / (time.time() - clock)
            log["train"].append({"step": step, "rate": round(rate, 2), **mean})
            if not np.isfinite(list(mean.values())).all():
                raise FloatingPointError(f"losses {mean} at step {step}")
            if step % 500 == 0:
                print(f"step {step}/{cfg['steps']}  epoch {step * cfg['batch'] / len(index):.2f}  "
                      + "  ".join(f"{k} {v:.4g}" for k, v in mean.items()) + f"  {rate:.1f} steps/s", flush=True)
            terms, clock = [], time.time()
        if step % cfg["eval_every"] == 0:
            t = time.time()
            row = evaluate(trainer.model, sets, cfg, step, name, out)
            row["epoch"] = round(step * cfg["batch"] / len(index), 2)
            row["seconds"] = round(time.time() - t, 1)
            best = max((p["scores"][MAIN]["auc_onset"] for p in log["points"]), default=-1)
            log["points"].append(row)
            weights = {"model": trainer.model.state_dict(), "config": cfg, "step": step, "git": GIT_HASH}
            save_atomic(run / f"step{step:06d}.pt", lambda p: torch.save(weights, p))
            if row["scores"][MAIN]["auc_onset"] > best:
                save_atomic(run / "best.pt", lambda p: torch.save(weights, p))
            save_atomic(run / "last.pt", lambda p: torch.save({**weights, **trainer.state(), "log": log}, p))
            save_atomic(run / "log.json", lambda p: p.write_text(json.dumps(log)))
            show(row, log["copy"], f"step {step}, evaluated in {row['seconds']:.0f} s")
            terms, clock = [], time.time()


if __name__ == "__main__":
    main()
