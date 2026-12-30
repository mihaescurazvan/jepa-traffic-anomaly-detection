"""Usage: python final_scores.py --only convae future_frame vjepa2 videomae motion descriptors literature [--split dev]
       python final_scores.py --check [--only convae]     compares scores/final_dev with the scores the methods were chosen on
       python final_scores.py --list      writes the table of the methods

Scores of all final methods with fixed weights, one file per method and seed in scores/final_<split>. The test split is
run once: it needs --test-run, committed code and the weights of the lists, and refuses a method that already has scores."""
import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

from tad.config import load_config
from tad.data.dota import is_consistent, load_split, sample_clips, split_dev
from tad.data.frames import clip_folder, image_files
from tad.eval.metrics import Evaluator, fill_missing
from tad.scores import GIT_HASH, load_scores, save_scores

GROUPS = {"motion": ("flow_prediction", "color_chi2"), "descriptors": ("hof_gmm_regions", "hog_hof_mbh_knn"),
          "literature": ("bayesian_surprise", "sparse_combinations")}
# fixed before the comparison: the same frames without a score, at most 1% of the standard deviation of the saved scores
# on any frame, at most 0.05 points in any of the five AUCs
LARGEST, AUC_LIMIT = 0.01, 0.05


def read(name, root="configs"):
    return yaml.safe_load(Path(root, f"{name}.yaml").read_text())


def final_methods(root="configs"):
    """{file name: how the score is made and `dev`, the scores it must reproduce}."""
    out, final = {}, read("final_test", root)
    classic = read("final_classic", root)
    for group, names in GROUPS.items():
        for n in names:
            m = classic["methods"].get(n) or classic["appendix"][n]
            out[n] = {"group": group, "method": n, "title": m["title"], "role": "main" if n in classic["methods"] else "appendix",
                      "config": "configs/final_classic.yaml", "command": m["command"], "seed": classic["seed"],
                      "dev": m["scores"].format(split="dev"), "file": Path(m["scores"]).name}

    def trained(name, cfg, title):
        for step, role in ((cfg["step"], "main"), (cfg["also_report"]["step"], "secondary")):
            for seed, run in cfg["seeds"].items():
                stem = Path(run["config"]).stem
                sha = cfg["sha256"][seed] if role == "main" else final["also_report_sha256"][name][seed]
                key = name if role == "main" else f"{name}_step{step}"
                out[f"{key}_seed{seed}"] = {
                    "group": name, "method": key, "title": title + (f", step {step:,}" if role != "main" else ""), "role": role,
                    "config": run["config"], "weights": f"runs/{stem}/step{step:06d}.pt", "sha256": sha, "seed": seed,
                    "score": cfg["score"], "dev": f"scores/{stem}/step{step:06d}_{cfg['score']}.npz"}
    trained("convae", read("final_convae", root), "ConvAE")
    prediction = read("final_anopred", root)
    trained("future_frame", prediction, "Future frame prediction")
    check = prediction["literature_check"]
    stem = Path(check["config"]).stem
    out["anopred_full"] = {
        "group": "future_frame", "method": "anopred_full", "title": "AnoPred with all losses, -PSNR", "role": "literature check",
        "config": check["config"], "weights": check["weights"], "sha256": check["sha256"], "seed": check["seed"],
        "score": check["score"], "dev": f"scores/{stem}/step{check['step']:06d}_{check['score']}.npz"}
    frozen = read("final_frozen", root)
    for n, m in frozen["methods"].items():
        model = frozen["models"][m["model"]]
        for seed in m.get("seeds", [None]):
            method = m["method"] + ("" if seed is None else str(seed))
            folder = "scores/frozen_dev" + ("" if method in ("surprise", "knn") else "_controls")
            out[n + ("" if seed is None else f"_seed{seed}")] = {
                "group": m["model"], "method": n, "title": f"{model['title']}, {m['method']}, step {m['step']}", "role": m["role"],
                "config": model["config"], "weights": model["weights"], "sha256": model["sha256"], "seed": seed,
                "kind": method, "step": m["step"], "setting": m["setting"], "score": m["score"],
                "dev": f"{folder}/{m['model']}_step{m['step']}_{method}_{m['setting']}_{m['score']}.npz"}
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def verify_weights(methods):
    """The weights must be the listed ones, on every split."""
    for path, wanted in {m["weights"]: m["sha256"] for m in methods.values() if "weights" in m}.items():
        if sha256(path) != wanted:
            raise ValueError(f"{path} is not the listed file")


def allow_test(names, groups, out, test_run, after_failure, git):
    """Stops a run on the test split that was not asked for, that would be the second one, or whose code is unknown."""
    if not test_run:
        raise SystemExit("the test split is run once, for all methods: it needs --test-run")
    if "dirty" in git or git == "unknown":
        raise SystemExit(f"the code of the test run must be committed, not {git}")
    done = [n for n in names if (out / f"{n}.npz").exists()]
    if done:
        raise SystemExit(f"the test split was already scored: {', '.join(done)}")
    started = [g for g in groups if (out / f"{g}.started").exists()]
    if started and not after_failure:
        raise SystemExit(f"a run on the test split stopped before its end: {', '.join(started)}; --after-failure starts it again")


def verify_frames(clips, root):
    """All images are there before anything is marked as started."""
    short = [c.name for c in clips if not clip_folder(root, c.name).is_dir()
             or len(image_files(clip_folder(root, c.name))) < c.num_frames]
    if short:
        raise SystemExit(f"{len(short)} of {len(clips)} clips have missing images, e.g. {short[0]}")


def convae(methods, clips, paths, device, a):
    from tad.data.windows import FrameBank, sliding_index
    from tad.models.convae import ConvAE, squared_error
    from tad.reconstruction import causal_errors, clip_scores, window_errors
    cfg = load_config(next(iter(methods.values()))["config"])
    bank = FrameBank(clips, paths["frames"], cfg["size"], normal_only=False, device=device, workers=a.workers)
    index, _ = sliding_index(bank, cfg["frames"])
    model = ConvAE(cfg["frames"]).to(device)
    for name, m in methods.items():
        load(model, m["weights"], device)
        yield name, clip_scores(bank, causal_errors(index, window_errors(model, bank, index, squared_error)), m["score"])


def future_frame(methods, clips, paths, device, a):
    from tad.data.color import ColorBank
    from tad.data.windows import sliding_index
    from tad.models.anopred import Generator, squared_error
    from tad.reconstruction import MAIN, causal_errors, clip_scores, window_errors
    cfg = load_config(next(iter(methods.values()))["config"])
    bank = ColorBank(clips, paths["frames"], cfg["size"], normal_only=False, device=device, workers=a.workers)
    index, _ = sliding_index(bank, cfg["frames"])
    model = Generator(cfg["frames"]).to(device)
    for name, m in methods.items():
        load(model, m["weights"], device)
        errors = causal_errors(index, window_errors(model, bank, index, squared_error))
        if m["score"] == "psnr":  # -PSNR, as in train_prediction.py
            yield name, {k: 10 * np.log10(np.maximum(s, 1e-10)) for k, s in clip_scores(bank, errors, MAIN).items()}
        else:
            yield name, clip_scores(bank, errors, m["score"])


def load(model, path, device):
    import torch
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])


def load_bank(name, root="configs"):
    """Vectors of the training clips, with the sha256 of the list."""
    b = read("final_frozen", root)["banks"][name]
    parts = []
    for p in sorted(Path().glob(b["files"])):
        with np.load(p) as f:
            parts.append(f["vectors"])
    vectors = np.concatenate(parts)
    if len(vectors) != b["vectors"] or hashlib.sha256(vectors.tobytes()).hexdigest() != b["sha256"]:
        raise ValueError(f"{b['files']} is not the listed bank")
    return vectors


def frozen(methods, clips, paths, device, a):
    import torch
    from tad.data.color import ColorBank
    from tad.models.frozen import load_frozen
    name = next(iter(methods.values()))["group"]
    cfg = load_config(next(iter(methods.values()))["config"])
    target = ColorBank(clips, paths["frames"], cfg["size"], normal_only=False, device=device, workers=a.workers)
    model = load_frozen(cfg).to(device)
    bank = torch.from_numpy(load_bank(name)).to(device) if any(m["kind"] == "knn" for m in methods.values()) else None
    yield from score_frozen(model, target, bank, methods, cfg, device, a.batch, Path(a.runs) / f"final_{a.split}" / name)


def score_frozen(model, target, bank, methods, cfg, device, batch, folder):
    """Scores of the listed configurations; a clip shorter than the window has none."""
    from frozen_scores import PART, in_parts, measure, variants
    from tad.future import window_index
    seeds = sorted({m["seed"] for m in methods.values() if m["seed"] is not None})
    if seeds != list(range(len(seeds))):
        raise ValueError("the untrained predictors are numbered from 0")
    for step in sorted({m["step"] for m in methods.values()}):
        wanted = {(m["kind"], m["setting"], *m["score"].split("_")): n for n, m in methods.items() if m["step"] == step}
        # only what the step needs is computed
        if any(k[0].startswith("untrained") for k in wanted):
            model.add_untrained(seeds)
            model.to(device)
        elif "untrained" in model._modules:
            del model.untrained
        long = target.lengths > (cfg["length"] - 1) * step
        index = window_index(target.lengths[long], target.offset[long], cfg["length"], step)
        vectors = bank if any(k[0] == "knn" for k in wanted) else None
        data = in_parts(folder, f"step{step}", len(index), PART, lambda first, last: measure(
            model, target.frames, index[first:last], vectors, cfg["n_ctx"], batch, device))
        # the same windows, counted without the short clips
        offset = np.r_[0, np.cumsum(target.lengths[long])[:-1]]
        for *key, scores in variants(data, window_index(target.lengths[long], offset, cfg["length"], step), target.lengths[long], offset):
            if tuple(key) in wanted:
                out = {c.name: np.full(c.num_frames, np.nan) for c in target.clips}
                out |= {c.name: s for c, s in zip([c for c, k in zip(target.clips, long) if k], scores, strict=True)}
                yield wanted.pop(tuple(key)), out
        if wanted:
            raise ValueError(f"no scores for {sorted(wanted.values())}")


def classic(methods, clips, paths, device, a):
    """Runs the commands of final_classic.yaml in a temporary folder and keeps only the listed scores."""
    with tempfile.TemporaryDirectory(prefix="final_", dir=a.tmp) as tmp:
        for name, m in methods.items():
            out = Path(tmp) / name
            command = shlex.split(m["command"].format(split=a.split)) + ["--out", str(out), "--workers", str(a.workers)]
            command += [] if m["group"] == "motion" else ["--cache", f"{tmp}/cache"]
            command += ["--test-run"] if a.split == "test" else []
            start = time.time()
            subprocess.run([sys.executable, *command[1:]], check=True)
            print(f"{name}: {time.time() - start:.0f} s", flush=True)
            yield name, dict(zip([c.name for c in clips], load_scores(out / m["file"], clips)))


RUN = {"convae": convae, "future_frame": future_frame, "vjepa2": frozen, "videomae": frozen, **{g: classic for g in GROUPS}}


def compare(new, saved, labels):
    """Differences between two sets of scores of the same clips."""
    empty = all(np.array_equal(np.isnan(x), np.isnan(y)) for x, y in zip(new, saved, strict=True))
    x, y = np.concatenate(new), np.concatenate(saved)
    ok = np.isfinite(x) & np.isfinite(y)
    largest = np.abs(x[ok] - y[ok]).max() / y[ok].std()
    a, b = (Evaluator(fill_missing(s), labels)() for s in (new, saved))
    auc = max(abs(a[k] - b[k]) for k in a)
    return {"largest": largest, "auc": auc, "onset": a["auc_onset"], "saved_onset": b["auc_onset"],
            "same": bool(empty and largest <= LARGEST and auc <= AUC_LIMIT)}


def info(path):
    with np.load(path) as f:
        return json.loads(str(f["__info__"]))


def write_check(methods, dev, folder, out, saved=None):
    """saved: method -> the scores to reproduce; by default those of the file in `dev`."""
    saved = saved or (lambda m: load_scores(m["dev"], dev))
    labels, rows = [c.labels for c in dev], []
    for n, m in methods.items():
        path = folder / f"{n}.npz"
        if path.exists():
            rows.append((n, info(path)["git"], compare(load_scores(path, dev), saved(m), labels)))
        else:
            rows.append((n, "", None))
    done = [r for r in rows if r[2]]
    text = (f"# Final scores against the saved ones, development split\n\n{len(dev)} clips. {sum(r[2]['same'] for r in done)} of {len(rows)} "
            f"score files reproduced; {len(rows) - len(done)} not computed. Limits fixed before the comparison: the same frames without a "
            f"score, at most {LARGEST:.0%} of the standard deviation of the saved scores on any frame, at most {AUC_LIMIT} points in "
            "any of the five AUCs.\n\n"
            "| scores | commit | largest difference (std) | largest AUC difference | auc_onset | saved | reproduced |\n|---|---|---:|---:|---:|---:|---|\n")
    for n, git, r in rows:
        text += f"| {n} | {git} | " + (f"{r['largest']:.1e} | {r['auc']:.3f} | {r['onset']:.2f} | {r['saved_onset']:.2f} | {'yes' if r['same'] else 'NO'} |\n"
                                      if r else "| | | | not computed |\n")
    Path(out).write_text(text)
    print(text)
    return len(done) == len(rows) and all(r[2]["same"] for r in done)


def write_list(methods, out):
    text = ("# Methods of the single run on the test split\n\nFrom the lists in configs/final_test.yaml. Commit: that of the saved development "
            "scores. The four position baselines (random, frame_index, middle, anomaly_frequency) are computed by the evaluation.\n\n"
            "| scores | method | role | configuration | seed | weights | sha256 | commit |\n|---|---|---|---|---:|---|---|---|\n")
    for n, m in methods.items():
        text += (f"| {n} | {m['title']} | {m['role']} | {m['config']} | {'' if m['seed'] is None else m['seed']} | {m.get('weights', 'fitted on fit')} | "
                 f"{m.get('sha256', '')[:12]} | {info(m['dev'])['git']} |\n")
    Path(out).write_text(text)
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(RUN), default=[], help="groups of methods that share their data")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--test-run", action="store_true", help="the single run on the test split")
    p.add_argument("--after-failure", action="store_true", help="start again a test run that stopped before writing any score")
    p.add_argument("--check", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--clips", type=int, help="only a fixed random sample of the development clips, for a trial")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--runs", default="runs", help="folder of the finished parts of the frozen models")
    p.add_argument("--tmp", default=None, help="folder of the temporary features of the hand-crafted methods")
    a = p.parse_args()
    methods = final_methods()
    if a.list:
        write_list(methods, "results/dota/final_methods.md")
        return
    paths = yaml.safe_load(Path("configs/paths.yaml").read_text())
    if a.split == "test" and (a.clips or a.check):
        p.error("--clips and --check are for the development split")
    out = Path(paths["scores"]) / f"final_{a.split}{'_trial' * bool(a.clips)}"
    methods_of = {g: {n: m for n, m in methods.items() if m["group"] == g} for g in a.only}
    if a.split == "test":
        allow_test([n for g in methods_of.values() for n in g], a.only, out, a.test_run, a.after_failure, GIT_HASH)
        clips = load_split(paths["annotations"], "val")
    else:
        clips = sample_clips(split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])[1], a.clips)
    if a.check:
        # an error if a score file of the groups is missing or not reproduced: the test jobs depend on it
        asked = {n: m for g in methods_of.values() for n, m in g.items()} or methods
        name = "_".join(["final_check", *a.only])
        sys.exit(0 if write_check(asked, clips, out, f"results/dota/{name}.md") else 1)
    if not a.only:
        p.error("--only, --check or --list")
    if a.clips and set(a.only) & set(GROUPS):
        p.error("--clips is not for the hand-crafted methods")
    verify_frames(clips, paths["frames"])
    for g in a.only:
        verify_weights(methods_of[g])
    from train import pick_device
    for g in a.only:
        out.mkdir(parents=True, exist_ok=True)
        if a.split == "test":
            (out / f"{g}.started").write_text(json.dumps({"git": GIT_HASH, "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
        start = time.time()
        scores = dict(RUN[g](methods_of[g], clips, paths, pick_device(), a))
        if scores.keys() != methods_of[g].keys():
            raise ValueError(f"{g}: {sorted(methods_of[g].keys() - scores.keys())} not computed")
        # written only when the whole group is ready
        for n, s in scores.items():
            m = methods_of[g][n]
            save_scores(out / f"{n}.npz", s, {k: m[k] for k in ("method", "config", "weights", "sha256", "seed") if k in m} | {"split": a.split})
        print(f"{g}: {len(scores)} score files in {(time.time() - start) / 60:.1f} min", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
