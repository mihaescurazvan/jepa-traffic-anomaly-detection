"""Usage: python twins_motion.py [--encoders vjepa2 videomae] [--out results/dota/twins_motion]

Diagnostic on the normal frames of the development clips: does the prediction follow the change of the scene? Compares the
change between the first and the last predicted tubelet with the real one, for the twins and for the original predictor of
the encoder. It chooses nothing."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from future_checks import paired
from tad.config import load_config
from tad.data.color import ColorBank
from tad.data.dota import is_consistent, load_split, split_dev
from tad.future import normalise, window_index
from tad.models.frozen import load_frozen
from tad.scores import GIT_HASH
from tad.twins import TARGETS, encode, half, make_predictor, predict
from train import pick_device
from train_twins import OWN

MEASURES = ("size", "same", "other")


def change(tokens, per_t):
    """Last minus first tubelet. tokens: (windows, tubelets * places, values)."""
    return tokens[:, -per_t:] - tokens[:, :per_t]


def compare(guess, real, other):
    """Changes of the same windows -> {measure: one value per window}. other: real changes in windows of other clips.

    size: mean absolute change of the prediction / of the real tokens. same, other: cosine of the two changes, over all
    places and values together."""
    a, b, c = (x.flatten(1).float() for x in (guess, real, other))
    return {"size": a.abs().mean(1) / b.abs().mean(1), "same": F.cosine_similarity(a, b), "other": F.cosine_similarity(a, c)}


def partners(clip):
    """For every window, a window of the next clip at the same relative place among the normal windows."""
    rows = [np.flatnonzero(clip == c) for c in np.unique(clip)]
    out = np.empty(len(clip), int)
    for r, s in zip(rows, rows[1:] + rows[:1]):
        out[r] = s[np.arange(len(r)) * len(s) // len(r)]
    return out


def weights(encoder, cfg):
    """{(target, seed): file} of the chosen twins; the first seed is that of the search."""
    run, out = f"twins_{encoder}_step2", {}
    for name in cfg["predictors"]:
        out[name.split("_")[0], 0] = f"runs/{run}/best_{name}.pt"
        for s in (1, 2):
            out[name.split("_")[0], s] = f"runs/{run}_seed{s}/chosen_{name}.pt"
    return out


def load_twin(path, target, cfg, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    at = next(v for k, v in cfg["predictors"].items() if k.startswith(target))
    if state["step"] != at:
        raise ValueError(f"{path} is from step {state['step']}, not {at}")
    model = make_predictor(target, cfg["size"], 0)
    model.load_state_dict(state["model"])
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def measure_change(backbone, twins, own, frames, index, other, n_ctx, batch, device):
    """{(model, target): {measure: one value per window}}; own: target of the original predictor of the encoder."""
    parts = []
    for i in range(0, len(index), batch):
        clip, far = (normalise(frames[torch.as_tensor(x[i:i + batch], device=frames.device)].to(device)) for x in (index, other))
        ids, per_t = backbone.split(clip, n_ctx), (clip.shape[-1] // backbone.patch) ** 2
        with half(device):
            context, future, _ = encode(backbone, clip, n_ctx)
            far = encode(backbone, far, n_ctx)[1]
            guess = {k: predict(m, context, ids) for k, m in twins.items()}
            if backbone.predicts:
                guess["original", own] = backbone.predict(context, clip, n_ctx).float()
        real, far = ({t: change(z[t], per_t) for t in TARGETS} for z in (future, far))
        parts.append({k: {m: v.cpu().numpy() for m, v in compare(change(g, per_t), real[k[1]], far[k[1]]).items()}
                      for k, g in guess.items()})
    return {k: {m: np.concatenate([p[k][m] for p in parts]) for m in MEASURES} for k in parts[0]}


def table(results):
    """results: {encoder: {(model, target): {measure: per window}, ...}, clip numbers}."""
    text = "| encoder | target | model | size of the change | cosine, same clip | cosine, another clip | same minus another |\n"
    text += "|---|---|---|---:|---:|---:|---:|\n"
    for encoder, (rows, clip) in results.items():
        for (model, target), r in rows.items():
            zero = np.zeros(len(clip))
            cells = [paired(x, y, clip)[:3] for x, y in ((r["size"], zero), (r["same"], zero), (r["other"], zero), (r["same"], r["other"]))]
            text += f"| {encoder} | {target} | {model} | " + " | ".join(f"{v:.2f} [{a:.2f}, {b:.2f}]" for v, a, b in cells) + " |\n"
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoders", nargs="+", default=["vjepa2", "videomae"], choices=list(OWN))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--paths", default="configs/paths.yaml")
    p.add_argument("--out", default="results/dota/twins_motion")
    a = p.parse_args()
    paths, device, results = yaml.safe_load(Path(a.paths).read_text()), pick_device(), {}
    dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])[1]
    for encoder in a.encoders:
        cfg = load_config(f"configs/twins_{encoder}_step2_seed1.yaml")
        clips = [c for c in dev if c.start > (cfg["length"] - 1) * cfg["step"]]
        bank = ColorBank(clips, paths["frames"], cfg["size"], normal_only=True, device=device, workers=a.workers)
        index = window_index([c.start for c in clips], bank.offset, cfg["length"], cfg["step"])
        clip = bank.clip_of(index)
        backbone = load_frozen({"power": 1, **cfg}).to(device)
        twins = {(f"twin, seed {s}", t): load_twin(f, t, cfg, device) for (t, s), f in weights(encoder, cfg).items()}
        rows = measure_change(backbone, twins, OWN[encoder], bank.frames, index, index[partners(clip)], cfg["n_ctx"], a.batch, device)
        # the three seeds are averaged per window, so that the interval is over the clips only
        for t in TARGETS:
            seeds = [r for (m, u), r in rows.items() if u == t and m.startswith("twin")]
            rows["twin, mean of 3 seeds", t] = {m: np.mean([r[m] for r in seeds], 0) for m in MEASURES}
        results[encoder] = rows, clip
        print(f"{encoder}: {len(index)} normal windows of {len(clips)} clips", flush=True)
        del backbone, twins, bank
    text = (f"Change between the first and the last predicted tubelet, on the normal frames of the DoTA development set; commit "
            f"{GIT_HASH}. Size: mean absolute change of the prediction, as a share of the real one (0: the prediction stands still). "
            f"Cosine: direction of the predicted change against the real one of the same window and, as a control, against that of "
            f"a window from another clip. Mean per clip, then over the clips, with 95% intervals from a bootstrap over the clips. "
            f"Diagnostic: it chooses nothing.\n\n" + table(results))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text)
    out.with_suffix(".json").write_text(json.dumps({e: {"clip": clip.tolist(), "rows": {f"{m}|{t}": {k: v.round(5).tolist() for k, v in r.items()}
                                                                                   for (m, t), r in rows.items()}} for e, (rows, clip) in results.items()}))
    print(text)


if __name__ == "__main__":
    main()
