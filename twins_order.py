"""Usage: python twins_order.py [--encoders vjepa2 videomae] [--out results/dota/twins_order]

Diagnostic on the development split: does the score need the order of the context frames? The frames of the context are
reversed or permuted before the encoder; the later frames and their targets stay those of the original window. Applied to
the twins, to the average of the context and to the original predictor of V-JEPA 2. It chooses nothing. The errors are kept
in runs/twins_order; with them, only the table is written again."""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from tad.config import load_config
from tad.data.dota import is_consistent, load_split, split_dev
from tad.eval.metrics import interval
from tad.future import normalise, window_index
from tad.models.videomae import pixel_cubes
from tad.reconstruction import region_means
from tad.scores import GIT_HASH
from tad.twins import TARGETS, clip_means, encode, half, predict, references, score_variants
from twins_choice import COMMON, cell, onset
from twins_seeds import CHOSEN, SEEDS, STEP, mean_of, ratio, run_of

ORIGINAL = "original"
LIMIT = 1e-4    # largest difference to the errors saved during the training


def fixed_permutation(n, seed=0):
    """The first draw without a frame at its own place that is not the reversal."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all() and (p != np.arange(n)[::-1]).any():
            return p


def orders(n):
    return {ORIGINAL: np.arange(n), "reversed": np.arange(n)[::-1].copy(), "permuted": fixed_permutation(n)}


@torch.no_grad()
def measure_orders(backbone, twins, frames, index, n_ctx, batch, device, original=False):
    """{order: {name: (windows, 1, 1 + regions)}}, mean absolute errors over the later tubelets.

    twins: {(target, seed): predictor}. original: also the predictor of the encoder, which must predict its own tokens."""
    parts = {k: [] for k in orders(n_ctx)}
    for i in range(0, len(index), batch):
        clip = normalise(frames[torch.as_tensor(index[i:i + batch], device=frames.device)].to(device))
        ids, side = backbone.split(clip, n_ctx), clip.shape[-1] // backbone.patch
        for name, order in orders(n_ctx).items():
            with half(device):
                if name == ORIGINAL:
                    context, future, known = encode(backbone, clip, n_ctx)
                else:
                    changed = clip.clone()
                    changed[:, :, :n_ctx] = clip[:, :, torch.as_tensor(order, device=clip.device)]
                    context = backbone.encode_context(changed, n_ctx).float()
                    known = {"latent": F.layer_norm(context, context.shape[-1:]), "pixel": pixel_cubes(changed)[:, :ids[0].shape[1]]}
                guess = {f"{t}_seed{s}": predict(m, context, ids) for (t, s), m in twins.items()}
                if original:
                    guess["latent_original"] = backbone.predict(context, clip, n_ctx).float()
            guess |= {f"{t}_average": references(known[t], future[t], side ** 2)["average"] for t in TARGETS}
            parts[name].append({k: region_means((g - future[k.split("_")[0]]).abs().mean(-1).unflatten(1, (-1, side, side)))
                                .mean(1, keepdim=True).float().cpu().numpy() for k, g in guess.items()})
    return {o: {k: np.concatenate([p[k] for p in rows]) for k in rows[0]} for o, rows in parts.items()}


def check_saved(errors, encoder, steps):
    """With the original order, the errors must be those saved during the training."""
    worst = 0
    for name, e in errors.items():
        t, kind = name.split("_")
        if kind == "original":
            continue
        run, file, key = (run_of(encoder, 0), "errors_controls.npz", name) if kind == "average" else (
            run_of(encoder, int(kind[4:])), f"errors_step{steps[t]:06d}.npz", f"{t}_low")
        with np.load(run / file) as f:
            worst = max(worst, np.abs(f[key].mean(1) - e[:, 0]).max())
    print(f"{encoder}: largest difference to the saved errors {worst:.2g}", flush=True)
    if worst > LIMIT:
        sys.exit("FAILED: the original order does not give the saved errors")


def compute(encoder, clips, paths, a):
    from tad.data.color import ColorBank
    from tad.models.frozen import load_frozen
    from train import pick_device
    from twins_motion import load_twin, weights
    cfg, device = load_config(f"configs/{run_of(encoder, 1).name}.yaml"), pick_device()
    bank = ColorBank(clips, paths["frames"], cfg["size"], normal_only=False, device=device, workers=a.workers)
    index = window_index(bank.lengths, bank.offset, cfg["length"], cfg["step"])
    backbone = load_frozen({"power": 1, **cfg}).to(device)
    twins = {k: load_twin(f, k[0], cfg, device) for k, f in weights(encoder, cfg).items()}
    errors = measure_orders(backbone, twins, bank.frames, index, cfg["n_ctx"], 32, device, original=encoder == "vjepa2")
    check_saved(errors[ORIGINAL], encoder, {k.split("_")[0]: at for k, at in cfg["predictors"].items()})
    return {f"{o}|{k}": e for o, rows in errors.items() for k, e in rows.items()}


def reading(error, auc):
    """error, auc: (value, low, high) of the change. The table of the protocol; no visible change is not equality."""
    grows, falls = error[1] > 0, auc[2] < 0
    if grows:
        return "uses the order, and the detection loses without it" if falls else "uses the order; no loss of detection seen"
    return "unexpected: the detection falls, the error does not grow" if falls else "no use of the order seen"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoders", nargs="+", default=["vjepa2", "videomae"])
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--paths", default="configs/paths.yaml")
    p.add_argument("--runs", default="runs/twins_order")
    p.add_argument("--out", default="results/dota/twins_order")
    a = p.parse_args()
    paths = yaml.safe_load(Path(a.paths).read_text())
    clips = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])[1]
    labels, lengths = [c.labels for c in clips], np.array([c.num_frames for c in clips])
    offset = np.r_[0, np.cumsum(lengths)[:-1]]
    index = window_index(lengths, offset, step=STEP)
    clip = np.searchsorted(offset, index[:, 0], side="right") - 1
    normal = index[:, -1] - offset[clip] < np.array([c.start for c in clips])[clip]
    rng, n = np.random.default_rng(0), len(clips)
    samples = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(a.bootstrap)]

    error, scores = {}, {}
    for e in a.encoders:
        file = Path(a.runs) / f"{e}.npz"
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            data = compute(e, clips, paths, a)
            np.savez(file, **data)
        with np.load(file) as f:
            for key in f:
                order, name = key.split("|")
                t, kind = name.split("_")
                error[e, t, kind, order] = clip_means(f[key][normal], clip[normal])
                scores[e, t, kind, order] = score_variants(f[key], index, lengths, offset)[CHOSEN[e, t]]
    with Pool(a.workers) as pool:
        sets = [dict(zip(scores, pool.map(onset, [(s, labels, first, samples) for s in scores.values()], chunksize=2)))
                for first in (0, COMMON)]

    def model(e, t, kind, order):
        """Error per clip and auc_onset on both sets of frames; for the twins, the mean over the seeds."""
        kinds = [f"seed{s}" for s in SEEDS] if kind == "twin" else [kind]
        return np.mean([error[e, t, k, order] for k in kinds], 0), [mean_of([r[e, t, k, order] for k in kinds]) for r in sets]

    text = (f"Order of the 8 context frames, changed before the encoder, on the DoTA development split: {n} clips, commit {GIT_HASH}. The "
            f"later frames and their targets are those of the original window. Reversed: the last frame first. Permuted: frames "
            f"{', '.join(str(i + 1) for i in fixed_permutation(8))} in the places 1 to 8, the same for all windows. Error: mean absolute "
            f"error on normal frames ({normal.sum()} windows of {len(np.unique(clip[normal]))} clips). Twins: mean over 3 seeds. Changes are "
            f"paired, with 95% intervals over the clips. Common frames: from frame {COMMON} on. Diagnostic: it chooses nothing. A changed "
            "order is also an unnatural input, so a larger error does not prove by itself that the order was used.\n\n"
            "| encoder | target | model | order | error | change of the error, % | auc_onset | change, all frames | change, common frames | reading |\n"
            "|---|---|---|---|---:|---:|---:|---:|---:|---|\n")
    for e, t in ((e, t) for e in a.encoders for t in TARGETS):
        for kind, title in (("twin", "twin"), ("average", "average of the context"), ("original", "original predictor")):
            if (e, t, "seed0" if kind == "twin" else kind, ORIGINAL) not in error:
                continue
            base, base_auc = model(e, t, kind, ORIGINAL)
            text += f"| {e} | {t} | {title} | {ORIGINAL} | {base.mean():.4f} | | {base_auc[0][0]:.1f} | | | |\n"
            for order in ("reversed", "permuted"):
                now, auc = model(e, t, kind, order)
                r = [100 * (x - 1) for x in ratio(now, base)]
                d = [(x[0] - y[0], *interval(x[1] - y[1])) for x, y in zip(auc, base_auc)]
                text += (f"| {e} | {t} | {title} | {order} | {now.mean():.4f} | {cell(*r)} | {auc[0][0]:.1f} | {cell(*d[0])} | {cell(*d[1])} | "
                         f"{reading(r, d[0])} |\n")
    out = Path(a.out + ".md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
