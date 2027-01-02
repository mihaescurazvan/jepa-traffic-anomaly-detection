"""Usage: python train_scratch.py --config configs/scratch_latent_low_full.yaml [--resume] [--overfit 8] [--speed 60]

Trains the latent or the pixel twin from scratch on normal frames. At regular steps it saves the weights, the errors of the
regions on the development clips and the tests of collapse on their normal frames. It computes no AUC: scratch_checks.py shows
the tests first."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from tad.classic.descriptors import REGIONS
from tad.classic.motion import optical_flow
from tad.collapse import effective_rank, energy, gain, probe_errors, ratio, space, verdict
from tad.config import load_config
from tad.data.color import ColorBank
from tad.data.dota import Clip, is_consistent, load_split, sample_clips, split_dev
from tad.data.windows import training_index
from tad.future import window_index
from tad.models.lewm import TARGETS, Twin, patch_pixels
from tad.scores import GIT_HASH
from tad.scratch import calibrate, draw_batch, encode_windows, make_optimizer, measure, update, windows
from tad.twins import augment, clip_means
from train import pick_device, save_atomic
from train_twins import few_windows, memory, wait, write_npz
from twins_motion import partners

LENGTH = 4                          # three frames of context and the next one
RESERVED = 240_000 + 33_454 + 15_000  # frames that stay on the GPU in the longest case: BDD100K, development and comparison clips
UNTRAINED = range(100, 105)         # seeds of the encoders without training
OVERFIT = {8: 0.5, 100: 0.9}        # largest error allowed, as a share of the mean of the context
BDD100K = "e32f656e2000fc72f75c768fe492eec18f049cc12fc5e7b996b311ccece1861f"     # sha256 of configs/bdd100k_final.csv


def bdd100k_clips(path="configs/bdd100k_final.csv", frames=100):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != BDD100K:
        raise ValueError(f"{path} is not the final list")
    with open(path) as f:
        return [Clip(r["video"], frames, frames, frames, "", False, r["video"]) for r in csv.DictReader(f)]


def pretraining_steps(cfg):
    return round(cfg["pretrain"] * cfg["steps"])


def flow_targets(frames, index):
    """(windows, regions): log of 1 + mean size of the optical flow, in pixels, between the last two frames of every window."""
    out = []
    for before, now in index[:, -2:]:
        a, b = (cv2.cvtColor(frames[int(i)].permute(1, 2, 0).cpu().numpy(), cv2.COLOR_RGB2GRAY) for i in (before, now))
        size = np.linalg.norm(optical_flow(a, b), axis=-1)
        h, w = size.shape
        out.append(size.reshape(REGIONS[0], h // REGIONS[0], REGIONS[1], w // REGIONS[1]).mean((1, 3)).ravel())
    return torch.tensor(np.log1p(np.array(out)), dtype=torch.float32)


def region_tokens(x):
    """(windows, 2, places, dim) -> (windows * regions, values): the tokens of a region in both frames."""
    side = int(x.shape[2] ** 0.5)
    x = x.unflatten(2, (REGIONS[0], side // REGIONS[0], REGIONS[1], side // REGIONS[1]))
    return x.permute(0, 2, 4, 1, 3, 5, 6).flatten(3).flatten(0, 2)


class Checks:
    """Fixed normal windows of the development clips and everything that is measured on them."""

    def __init__(self, dev, cfg, device):
        self.dev, self.cfg, self.device = dev, cfg, device
        self.index = window_index(dev.lengths, dev.offset, LENGTH, cfg["step"], stride=1)
        clip = dev.clip_of(self.index)
        self.normal = self.index[:, -1] - dev.offset[clip] < np.array([c.start for c in dev.clips])[clip]
        normal, self.clip = self.index[self.normal], clip[self.normal]
        self.other = normal[partners(self.clip)]
        self.one = normal[np.unique(self.clip, return_index=True)[1]]           # the first window of every clip
        self.source = [dev.clips[c].source for c in np.unique(self.clip)]
        few = few_windows(normal, self.clip)
        regions = REGIONS[0] * REGIONS[1]
        self.pairs = few[:, -2:]
        self.pair_clip = np.repeat(dev.clip_of(few), regions)
        self.pair_source = [dev.clips[c].source for c in self.pair_clip]
        self.flow = flow_targets(dev.frames, few).flatten()

    def probes(self, model):
        """{h, z: {linear, mlp: error per clip}}: the motion read from the tokens of two consecutive frames."""
        tokens = encode_windows(model, self.dev.frames, self.pairs, self.cfg["eval_batch"], self.device)
        return {k: probe_errors(region_tokens(x), self.flow, self.pair_clip, self.pair_source, self.device) for k, x in zip("hz", tokens)}

    def tokens(self, model):
        """Energy, rank and variation between places on one window per clip."""
        h, z = encode_windows(model, self.dev.frames, self.one, self.cfg["eval_batch"], self.device)
        last = patch_pixels(windows(self.dev.frames, self.one[:, -1:], "cpu"), model.patch)[:, 0]
        return {k: {**energy(x), "rank": effective_rank(x[:, -1])} for k, x in (("h", h), ("z", z))} | {
            "space": space(z[:, -1], last, self.source)}

    def untrained(self, batches, **shape):
        """The same probes and token statistics for encoders without training; the probes are averaged over the seeds."""
        rows, probes = [], []
        for seed in UNTRAINED:
            model = calibrate(Twin(self.cfg["target"], seed, **shape).to(self.device), batches)
            rows.append(self.tokens(model))
            probes.append(self.probes(model))
        return {"tokens": rows, "probe": {s: {k: np.mean([p[s][k] for p in probes], 0).tolist() for k in probes[0][s]} for s in "hz"}}

    def row(self, model, untrained):
        """Everything known about a model at one training step, without the anomaly labels, and the tests that it fails."""
        e = measure(model, self.dev.frames, self.index[self.normal], self.cfg["eval_batch"], self.device, self.other)
        e = {k: clip_means(v, self.clip) for k, v in e.items()}
        probes = self.probes(model)
        row = {"errors": {k: v.round(6).tolist() for k, v in e.items()}, "copy": ratio(e["model"], e["copy"]), "average": ratio(e["model"], e["average"]),
               "damage": {k: gain(e[k], e["model"]) for k in ("reversed", "other", "swapped")}, **self.tokens(model),
               "probe": {s: {k: gain(untrained["probe"][s][k], v) for k, v in p.items()} for s, p in probes.items()}}
        return row | {"verdict": verdict(row)}


def check_causal(model, frames, cfg, device):
    """The prediction ignores the later frames and the errors until t ignore frame t+1. Exact, or the run stops."""
    n = min(len(frames), 40)
    frames, index = frames[:n], window_index([n], [0], LENGTH, cfg["step"], stride=1)
    before = measure(model, frames, index, 16, device)
    for t in (index[3, -1], index[len(index) // 2, -1]):
        x = frames.clone()
        x[t] = 255 - x[t]
        after, row = measure(model, x, index, 16, device), int(t - index[0, -1])
        for k in before:
            if not np.array_equal(after[k][:row], before[k][:row]):
                sys.exit(f"FAILED: {k} before frame {t} depends on it")
        if after["model"][row, 0, 0] == before["model"][row, 0, 0]:
            sys.exit(f"FAILED: the error of frame {t} ignores it")
    print("causal check passed", flush=True)


def show(step, row):
    def cell(v):
        return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    s, d = row["space"], row["damage"]
    print(f"step {step}: error {np.mean(row['errors']['model']):.4f}, of the copy {cell(row['copy'])}, of the average {cell(row['average'])}\n"
          f"  growth reversed {cell(d['reversed'])}, other clip {cell(d['other'])}, swapped {cell(d['swapped'])}\n"
          f"  Z alive {row['z']['alive']:.3f}, time {row['z']['time']:.3f}, rank {row['z']['rank']:.0f}; H alive {row['h']['alive']:.3f}, "
          f"time {row['h']['time']:.3f}, rank {row['h']['rank']:.0f}\n"
          f"  space raw {cell(s['raw'])}, standardised {cell(s['standard'])}, regression {cell(s['growth'])}: {s['verdict']}\n"
          f"  probes against no training, Z: linear {cell(row['probe']['z']['linear'])}, mlp {cell(row['probe']['z']['mlp'])}\n"
          f"  verdict {row['verdict']}", flush=True)


def overfit(model, frames, index, cfg, steps, device):
    """Trains on a few windows, all in every batch and without augmentation; the limit is a share of the mean of the context."""
    optimizer, start = make_optimizer(model, cfg), time.time()
    x = windows(frames, index, device).float()
    for step in range(steps):
        error, spread = update(model, optimizer, x, cfg, step, steps)
        if (step + 1) % 100 == 0:
            e = {k: v[:, 0, 0].mean() for k, v in measure(model, frames, index, cfg["eval_batch"], device).items()}
            print(f"step {step + 1}  training {float(error):.4f}, regulariser {float(spread):.3f}; error {e['model']:.4f}, "
                  f"{e['model'] / e['average']:.2f} of the average, {e['model'] / e['copy']:.2f} of the copy  {time.time() - start:.0f} s", flush=True)
    if not e["model"] <= min(OVERFIT[len(index)] * e["average"], e["copy"]):
        sys.exit("FAILED: the twin does not fit a few windows")
    print("passed")


def speed(cfg, frames, index, clip, steps, device, warm=10):
    """Seconds per step and memory of both twins, with and without gradient checkpointing, and seconds of the evaluation.

    On the GPU the memory of all frames is taken first, so that a model that does not fit is seen here. Nothing is saved."""
    frames_of_training = torch.empty((RESERVED - len(frames), *frames.shape[1:]), dtype=torch.uint8, device=device) if device == "cuda" else None
    for target, save_memory in ((t, s) for t in TARGETS for s in (False, True)):
        name = f"{target}, checkpointing {'on' if save_memory else 'off'}"
        model = Twin(target, cfg["seed"], save_memory=save_memory).to(device)
        optimizer = make_optimizer(model, cfg)
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            for step in range(steps):
                start = wait(device) if step == warm else start if step else 0
                x = augment(windows(frames, index[draw_batch(clip, step, cfg["batch"], cfg["seed"])], device),
                            np.random.default_rng([cfg["seed"], step, 1]), cfg["flip"], cfg["light"])
                update(model, optimizer, x, cfg, step, cfg["steps"])
            print(f"{name}: {(wait(device) - start) / (steps - warm):.3f} s per step, memory {memory(device)} with all frames", flush=True)
            if not save_memory:
                start = wait(device)
                measure(model, frames, index[:640], cfg["eval_batch"], device)
                print(f"{target}: {(wait(device) - start) / 0.64:.1f} s for the errors of 1,000 windows", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"{name}: does not fit", flush=True)
        del model, optimizer
    del frames_of_training


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true", help="continue from last.pt, if there is one")
    ap.add_argument("--overfit", type=int, choices=list(OVERFIT), help="only this number of windows, from different clips")
    ap.add_argument("--overfit-steps", type=int, default=2000)
    ap.add_argument("--speed", type=int, help="only measure this number of steps for both twins, on 300 clips")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--paths", default="configs/paths.yaml")
    a = ap.parse_args()
    cfg, device = load_config(a.config), pick_device()
    paths, run = yaml.safe_load(Path(a.paths).read_text()), Path("runs") / Path(a.config).stem
    print(f"{run.name} on {device}, git {GIT_HASH}\n{json.dumps(cfg)}", flush=True)
    start = time.time()
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    fit = [c for c in fit if c.start > (LENGTH - 1) * cfg["step"]]

    def load(stage):
        """Frames, windows and clip numbers of a stage of the training: only one of the two sets is in memory."""
        clips, root = (bdd100k_clips(), cfg["bdd100k"]) if stage == "bdd100k" else (fit, paths["frames"])
        if a.overfit or a.speed:
            clips = sample_clips(clips, a.overfit or 300, cfg["seed"])
        bank = ColorBank(clips, root, cfg["size"], normal_only=True, device=device, workers=a.workers)
        index = training_index(bank, LENGTH, [cfg["step"]])
        print(f"{stage}: {len(clips)} clips, {len(bank.frames)} normal frames, {len(index)} windows, {time.time() - start:.0f} s", flush=True)
        return bank, index, bank.clip_of(index)

    def stage_at(step):
        return "bdd100k" if step < pretraining_steps(cfg) else "dota"

    if a.overfit or a.speed:
        bank, index, clip = load("dota")
        if a.speed:
            speed(cfg, bank.frames, index, clip, a.speed, device)
            return
        model = Twin(cfg["target"], cfg["seed"], save_memory=cfg["save_memory"]).to(device)
        overfit(model, bank.frames, index[draw_batch(clip, 0, a.overfit, cfg["seed"])], cfg, a.overfit_steps, device)
        return

    run.mkdir(parents=True, exist_ok=True)
    model = Twin(cfg["target"], cfg["seed"], save_memory=cfg["save_memory"]).to(device)
    optimizer = make_optimizer(model, cfg)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    first, log = 0, {"config": cfg, "git": GIT_HASH, "train": [], "points": []}
    if a.resume and (run / "last.pt").exists():
        state = torch.load(run / "last.pt", map_location=device, weights_only=True)
        if state["log"]["config"] != cfg:
            raise ValueError(f"{run}/last.pt was trained with another configuration")
        first, log = state["step"], state["log"]
        if first == cfg["steps"]:
            print("already finished")
            return
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        del state
        print(f"continues from step {first}", flush=True)
    dev = ColorBank(dev, paths["frames"], cfg["size"], normal_only=False, device=device, workers=a.workers)
    checks = Checks(dev, cfg, device)
    # as many training clips as development clips, to see whether the model overfits
    seen = ColorBank(sample_clips(fit, len(dev.clips)), paths["frames"], cfg["size"], normal_only=True, device=device, workers=a.workers)
    seen_index = training_index(seen, LENGTH, [cfg["step"]])
    seen_index = few_windows(seen_index, seen.clip_of(seen_index))
    check_causal(model, dev.frames[:dev.lengths[0]], cfg, device)

    stage, losses, begin = None, [], time.time()
    for step in range(first, cfg["steps"]):
        if stage != stage_at(step):
            stage, bank = stage_at(step), None      # the frames of the first stage leave the memory first
            bank, index, clip = load(stage)
        if "untrained" not in log:
            batches = [windows(bank.frames, index[draw_batch(clip, i, cfg["batch"], 1)], device) for i in range(8)]
            log["untrained"] = checks.untrained(batches)
            del batches
        x = augment(windows(bank.frames, index[draw_batch(clip, step, cfg["batch"], cfg["seed"])], device),
                    np.random.default_rng([cfg["seed"], step, 1]), cfg["flip"], cfg["light"])
        losses.append(update(model, optimizer, x, cfg, step, cfg["steps"]))
        done = step + 1
        if done % 50 == 0:
            error, spread = (float(np.mean([float(v[i]) for v in losses])) for i in (0, 1))
            seconds = (wait(device) - begin) / len(losses)
            log["train"].append({"step": done, "error": error, "regulariser": spread, "seconds": round(seconds, 4)})
            print(f"step {done}/{cfg['steps']}  {stage}  error {error:.4f}  regulariser {spread:.3f}  {seconds:.2f} s per step", flush=True)
            losses, begin = [], time.time()
        if done % cfg["eval_every"] == 0:
            begin = wait(device)
            errors = measure(model, dev.frames, checks.index, cfg["eval_batch"], device)
            save_atomic(run / f"errors_step{done:06d}.npz", lambda p: write_npz(p, errors))
            if cfg["keep_weights"]:
                save_atomic(run / f"weights_step{done:06d}.pt", lambda p: torch.save(
                    {"model": model.state_dict(), "config": cfg, "step": done, "git": GIT_HASH}, p))
            row = checks.row(model, log["untrained"])
            fit_errors = measure(model, seen.frames, seen_index, cfg["eval_batch"], device)
            row["fit"] = {k: float(clip_means(v, seen.clip_of(seen_index)).mean()) for k, v in fit_errors.items()}
            log["points"].append({"step": done, "seconds": round(wait(device) - begin, 1), **row})
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": done, "git": GIT_HASH, "log": log}
            if done == cfg["steps"]:
                del state["optimizer"]
                if cfg["keep_weights"]:     # already in the file of the last step
                    del state["model"]
            save_atomic(run / "last.pt", lambda p: torch.save(state, p))
            save_atomic(run / "log.json", lambda p: p.write_text(json.dumps(log)))
            show(done, row)
            print(f"  evaluated in {log['points'][-1]['seconds']:.0f} s", flush=True)
            losses, begin = [], time.time()
    check_causal(model, dev.frames[:dev.lengths[0]], cfg, device)
    print(f"DONE in {(time.time() - start) / 60:.1f} min, memory {memory(device)}", flush=True)


if __name__ == "__main__":
    main()
