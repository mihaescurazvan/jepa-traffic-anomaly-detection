"""Usage: python final_twins.py --only vjepa2 videomae [--split dev]
       python final_twins.py --check      compares scores/final_dev_twins with the errors saved during the training
       python final_twins.py --list       writes the table of the methods

Scores of the twins of configs/final_twins.yaml and of their controls with fixed weights, one file per method and seed in
scores/final_<split>_twins. The test split is run once, with the rules of final_scores.py. On the development split, the
constant of an encoder is computed from the training clips if its file does not exist; its sha256 then goes in the list."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from final_scores import allow_test, read, sha256, verify_frames, verify_weights, write_check
from tad.config import load_config
from tad.data.dota import is_consistent, load_split, split_dev
from tad.future import window_index
from tad.scores import GIT_HASH, save_scores
from tad.twins import TARGETS, score_variants
from twins_motion import load_twin

PENDING, BATCH = "pending", 32      # as in the evaluations of train_twins.py


def twin_methods(root="configs"):
    """{file name: how the score is made and `saved`, the errors of the training that it must reproduce}."""
    c, out = read("final_twins", root), {}
    for encoder, model in c["encoders"].items():
        run = Path("runs") / Path(model["config"]).stem
        own = {t: c["twins"][f"{encoder}_{t}"]["score"] for t in TARGETS}
        for t in TARGETS:
            twin = c["twins"][f"{encoder}_{t}"]
            base = {"group": encoder, "target": t, "config": model["config"]}
            # with the score of the other twin too, for the comparison at the same score
            for score in dict.fromkeys((own[t], *own.values())):
                method = f"{encoder}_{t}" + ("" if score == own[t] else f"_{score}")
                for seed, w in twin["seeds"].items():
                    folder = Path(w["weights"]).parent
                    out[f"{method}_seed{seed}"] = base | {
                        "method": method, "role": "main" if score == own[t] else "same score", "key": f"{t}_seed{seed}", "seed": seed,
                        "step": twin["step"], "score": score, "weights": w["weights"], "sha256": w["sha256"],
                        "saved": (f"{folder}/errors_step{twin['step']:06d}.npz", f"{t}_low")}
            for kind in c["controls"]["kinds"]:
                for seed in c["controls"]["untrained_seeds"] if kind == "untrained" else [None]:
                    key = f"{t}_{kind}" + ("" if seed is None else str(seed))
                    out[f"{encoder}_{t}_{kind}" + ("" if seed is None else f"_seed{seed}")] = base | {
                        "method": f"{encoder}_{t}_{kind}", "role": "control", "key": key, "seed": seed, "score": own[t],
                        "saved": (f"{run}/errors_controls.npz", key)}
    return out


def listed_files(encoder, methods, root="configs"):
    """Encoder, twins and constant of one group, in the form of verify_weights."""
    c = read("final_twins", root)
    constant = c["controls"]["constant"][encoder]
    return {"encoder": c["encoders"][encoder], "constant": {"weights": constant["file"], "sha256": constant["sha256"]},
            **{n: m for n, m in methods.items() if "weights" in m}}


def make_constant(path, backbone, cfg, fit, paths, device, workers):
    """The constant of train_twins.py: mean target of one normal window of every training clip."""
    import torch
    from tad.data.color import ColorBank
    from tad.data.windows import training_index
    from tad.twins import mean_targets
    from train import save_atomic
    bank = ColorBank([c for c in fit if c.start > (cfg["length"] - 1) * cfg["step"]], paths["frames"], cfg["size"], normal_only=True,
                     device=device, workers=workers)
    index = training_index(bank, cfg["length"], [cfg["step"]])
    clip, rng = bank.clip_of(index), np.random.default_rng(0)
    one = np.stack([rng.permutation(index[clip == i])[0] for i in np.unique(clip)])
    mean = mean_targets(backbone, bank.frames, one, cfg["n_ctx"], BATCH, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(path, lambda p: torch.save({t: mean[t].cpu() for t in TARGETS}, p))
    print(f"{path}: {len(one)} windows, sha256 {sha256(path)}", flush=True)


def errors_of(backbone, predictors, constant, target, index, cfg, device, folder):
    """{name: (windows, 1, 1 + regions)}, mean over the later tubelets; the finished parts stay in the folder."""
    from frozen_scores import PART, in_parts
    from tad.twins import measure
    if PART % BATCH:
        raise ValueError("the batches would not be those of the training")
    return in_parts(folder, "errors", len(index), PART, lambda first, last: {
        k: e.mean(1, keepdims=True) for k, e in measure(backbone, predictors, target.frames, index[first:last], cfg["n_ctx"], BATCH, device,
                                                        constant=constant, controls=True).items()})


def scores_of(methods, target, cfg, errors_for):
    """{file name: {clip: scores}}. errors_for: windows -> errors. A clip shorter than the window has only NaN."""
    long = target.lengths > (cfg["length"] - 1) * cfg["step"]
    data = errors_for(window_index(target.lengths[long], target.offset[long], cfg["length"], cfg["step"]))
    # the same windows, counted without the short clips
    lengths = target.lengths[long]
    offset = np.r_[0, np.cumsum(lengths)[:-1]]
    index, every, out = window_index(lengths, offset, cfg["length"], cfg["step"]), {}, {}
    for name, m in methods.items():
        if m["key"] not in every:
            every[m["key"]] = score_variants(data[m["key"]], index, lengths, offset)
        out[name] = {c.name: np.full(c.num_frames, np.nan) for c in target.clips}
        out[name] |= {c.name: s for c, s in zip([c for c, k in zip(target.clips, long) if k], every[m["key"]][m["score"]], strict=True)}
    return out


def run_group(encoder, methods, clips, fit, paths, a):
    import torch
    from tad.data.color import ColorBank
    from tad.models.frozen import load_frozen
    from tad.twins import make_predictor
    from train import pick_device
    from train_twins import check_causal
    c, device = read("final_twins"), pick_device()
    cfg = load_config(c["encoders"][encoder]["config"])
    backbone = load_frozen({"power": 1, **cfg}).to(device)
    path = Path(c["controls"]["constant"][encoder]["file"])
    if not path.exists():
        if a.split != "dev":
            raise SystemExit(f"{path} is missing")
        make_constant(path, backbone, cfg, fit, paths, device, a.workers)
    constant = {k: z.to(device) for k, z in torch.load(path, map_location="cpu", weights_only=True).items()}
    predictors = {}
    for m in methods.values():
        if "weights" in m and m["key"] not in predictors:
            at = {"size": cfg["size"], "predictors": {f"{m['target']}_low": m["step"]}}
            predictors[m["key"]] = load_twin(m["weights"], m["target"], at, device)
        elif m["method"].endswith("untrained"):
            predictors[m["key"]] = make_predictor(m["target"], cfg["size"], m["seed"]).to(device).eval()
    target = ColorBank(clips, paths["frames"], cfg["size"], normal_only=False, device=device, workers=a.workers)
    if a.split == "dev":
        check_causal(backbone, predictors, target, cfg, device)
    folder = Path(a.runs) / a.split / encoder
    return scores_of(methods, target, cfg, lambda index: errors_of(backbone, predictors, constant, target, index, cfg, device, folder))


def saved_scores(m, clips):
    """Scores from the errors that the training saved on the development split."""
    lengths = np.array([c.num_frames for c in clips])
    offset = np.r_[0, np.cumsum(lengths)[:-1]]
    cfg = load_config(m["config"])
    with np.load(m["saved"][0]) as f:
        return score_variants(f[m["saved"][1]], window_index(lengths, offset, cfg["length"], cfg["step"]), lengths, offset)[m["score"]]


def write_list(methods, out):
    c = read("final_twins")
    text = ("# Twins of the single run on the test split\n\nFrom configs/final_twins.yaml. All with the lower learning rate and 2 frames between the "
            "frames of a window. The earlier methods (`final_methods.md`) are not run again.\n\n"
            "| scores | role | training step | score | seed | weights | sha256 |\n|---|---|---:|---|---:|---|---|\n")
    for n, m in methods.items():
        source = ((c["controls"]["constant"][m["group"]]["file"], c["controls"]["constant"][m["group"]]["sha256"]) if m["key"].endswith("constant")
                  else (m.get("weights", "random" if "untrained" in m["key"] else "none"), m.get("sha256", "")))
        text += (f"| {n} | {m['role']} | {m.get('step', '')} | {m['score']} | {'' if m['seed'] is None else m['seed']} | {source[0]} | {source[1]} |\n")
    text += "\n| frozen encoder | weights | sha256 |\n|---|---|---|\n"
    text += "".join(f"| {e['title']} | {e['weights']} | {e['sha256']} |\n" for e in c["encoders"].values())
    Path(out).write_text(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(read("final_twins")["encoders"]), default=[])
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--test-run", action="store_true", help="the single run on the test split")
    p.add_argument("--after-failure", action="store_true", help="start again a test run that stopped before writing any score")
    p.add_argument("--check", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--runs", default="runs/final_twins", help="folder of the constants and of the finished parts")
    a = p.parse_args()
    methods = twin_methods()
    if a.list:
        write_list(methods, "results/dota/final_twins_methods.md")
        return
    if a.split == "test" and a.check:
        p.error("--check is for the development split")
    paths = yaml.safe_load(Path("configs/paths.yaml").read_text())
    out = Path(paths["scores"]) / f"final_{a.split}_twins"
    groups = {g: {n: m for n, m in methods.items() if m["group"] == g} for g in a.only}
    files = {g: listed_files(g, m) for g, m in groups.items()}
    if a.split == "test":
        allow_test([n for g in groups.values() for n in g], a.only, out, a.test_run, a.after_failure, GIT_HASH)
        if any(f["sha256"] == PENDING for g in files.values() for f in g.values()):
            raise SystemExit("the list is not complete: a sha256 is pending")
    fit, dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])
    if a.check:
        asked = {n: m for g in groups.values() for n, m in g.items()} or methods
        sys.exit(0 if write_check(asked, dev, out, "results/dota/" + "_".join(["final_twins_check", *a.only]) + ".md",
                                  lambda m: saved_scores(m, dev)) else 1)
    if not a.only:
        p.error("--only, --check or --list")
    clips = load_split(paths["annotations"], "val") if a.split == "test" else dev
    verify_frames(clips, paths["frames"])
    for g in files.values():
        verify_weights({n: f for n, f in g.items() if f["sha256"] != PENDING})
    for g in a.only:
        out.mkdir(parents=True, exist_ok=True)
        if a.split == "test":
            (out / f"{g}.started").write_text(json.dumps({"git": GIT_HASH, "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
        start = time.time()
        scores = run_group(g, groups[g], clips, fit, paths, a)
        if scores.keys() != groups[g].keys():
            raise ValueError(f"{g}: {sorted(groups[g].keys() - scores.keys())} not computed")
        # written only when the whole group is ready
        for n, s in scores.items():
            m = groups[g][n]
            save_scores(out / f"{n}.npz", s, {k: m[k] for k in ("method", "config", "weights", "sha256", "seed", "step", "score") if k in m}
                        | {"split": a.split})
        print(f"{g}: {len(scores)} score files in {(time.time() - start) / 60:.1f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
