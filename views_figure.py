"""Usage: python views_figure.py [--split dev] [--clips 1 2] [--out results/dota/views]

What every final method expected and where it was wrong, on clips chosen by a fixed rule: a .gif per clip, a .png
with three moments and one with the decoded prediction of V-JEPA 2. The images come from seed 0, the curves are the saved scores. Chooses nothing.

On the test split the weights, scales, thresholds and usual errors are those of the development split, and no metric is
computed again: the images illustrate the single test run, whose scores are read from scores/final_test."""
import argparse
import pickle
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import yaml
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from normality_scores import R, prepare
from score_profile import CLASSIC, MAIN, load_methods, load_test, scale
from tad.classic.descriptors import REGIONS, hof
from tad.classic.motion import optical_flow
from tad.classic.normality import GMM
from tad.config import load_config
from tad.data.dota import is_consistent, load_split, split_dev
from tad.data.frames import clip_folder, load_frames
from tad.eval.metrics import Evaluator, alarm_threshold, fill_missing, normal_level
from tad.future import MEAN, STD, normalise
from tad.models.anopred import Generator
from tad.models.convae import ConvAE
from tad.models.decoder import FeatureDecoder
from tad.models.frozen import load_frozen
from train import pick_device

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIRST = 30                      # from here on every method has its own score
BLUE, RED, ORANGE, INK, MUTED = "#257de0", "#c1121f", "#f47230", "#191919", "#666666"
CELL, GAP = (196, 110), 5       # size of a small image


def resized(frames, size, gray=False):
    out = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if gray else f[..., ::-1], (size, size), interpolation=cv2.INTER_AREA)
           for f in frames]
    x = torch.from_numpy(np.stack(out))
    return x if gray else x.permute(0, 3, 1, 2)


def blocks(error, n=16):
    """(H, W) error of the pixels -> (n, n)."""
    return torch.nn.functional.adaptive_avg_pool2d(error[None, None].cpu(), n)[0, 0].numpy()


def picture(x):
    """(3, H, W) in [0, 1] -> uint8 image."""
    return (x.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()


class HOF:
    name, row = "HOF + GMM", "optical flow (no prediction)"

    def __init__(self, device, cache=Path("runs/views/hof_gmm.pkl")):
        if not cache.exists():  # the models of normality_scores.py --zones, which are not kept there
            x, _ = prepare("runs/descriptors/fit_10_0.npz", "hof", "none")
            flat = x.reshape(-1, x.shape[-1])
            region, ok = np.tile(np.arange(R), len(x)), np.isfinite(flat).all(1)
            flat, region = flat[ok], region[ok]
            mean, std = flat.mean(0, dtype=float).astype(np.float32), flat.std(0, dtype=float).astype(np.float32) + 1e-6
            models = [GMM(5).fit((flat[region == r] - mean) / std) for r in range(R)]
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps((mean, std, models)))
        self.mean, self.std, self.models = pickle.loads(cache.read_bytes())

    def view(self, frames, t):
        a, b = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames[t - 1:t + 1])
        flow = optical_flow(a, b)
        x = (hof(flow).astype(np.float32) - self.mean) / self.std
        error = np.array([m.score(v[None])[0] for m, v in zip(self.models, x)])
        size, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
        hsv = np.stack([angle / 2, np.full_like(angle, 255), np.clip(size / 12, 0, 1) * 255], -1).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), error.reshape(REGIONS), error.mean()


class Autoencoder:
    name, row = "ConvAE", "reconstructed"

    def __init__(self, device):
        self.net, self.device = ConvAE(10).to(device).eval(), device
        self.net.load_state_dict(torch.load("runs/convae/step014000.pt", map_location=device, weights_only=True)["model"])

    def view(self, frames, t):
        x = resized(frames[t - 9:t + 1], 227, gray=True)[None].to(self.device).float() / 255
        y = self.net(x).clamp(0, 1)[0, -1]
        error = (y - x[0, -1]) ** 2
        return picture(y.expand(3, -1, -1)), blocks(error), error.mean().item()


class FutureFrame:
    name, row = "Future frame", "predicted"

    def __init__(self, device):
        self.net, self.device = Generator(5).to(device).eval(), device
        self.net.load_state_dict(torch.load("runs/anopred_int/step108000.pt", map_location=device, weights_only=True)["model"])

    def view(self, frames, t):
        x = resized(frames[t - 4:t + 1], 256)[None].to(self.device).float() / 127.5 - 1
        y = self.net(x[:, :-1])[0]
        error = (((y - x[0, -1]) / 2) ** 2).mean(0)
        return picture((y + 1) / 2), blocks(error), error.mean().item()


class Frozen:
    """The window ends at frame t, or at the frame before it, as in the scores."""

    def __init__(self, device, config, step):
        cfg = load_config(config)
        self.net, self.device, self.step, self.size = load_frozen(cfg).to(device), device, step, cfg["size"]

    def errors(self, frames, t):
        t -= (t - 15 * self.step) % 2
        x = normalise(resized(frames[t - 15 * self.step:t + 1:self.step], self.size)[None].to(self.device))
        context = self.net.encode_context(x, 8)
        guess, target = self.net.predict(context, x, 8)[0], self.net.encode_target(x)[0]
        guess = guess.view(4, -1, guess.shape[-1])
        side = round(guess.shape[1] ** 0.5)
        error = (guess - target[-guess.shape[0] * guess.shape[1]:].view_as(guess)).abs().mean(-1).view(4, side, side)
        return x, guess[-1].view(side, side, -1), error.cpu().numpy()


class VideoMAE(Frozen):
    name, row = "VideoMAE", "predicted"

    def __init__(self, device):
        super().__init__(device, "configs/videomae.yaml", 1)

    def view(self, frames, t):
        x, guess, error = self.errors(frames, t)
        # the prediction has no colour level: it is taken from the last cube seen, not from the real future
        mean, std = (torch.tensor(v, device=x.device).view(3, 1, 1, 1) for v in (MEAN, STD))
        seen = (x[0, :, 6:8] * std + mean).unfold(2, 16, 16).unfold(3, 16, 16)  # 3, 2, h, w, 16, 16
        level, spread = seen.mean((1, 4, 5)), seen.var((1, 4, 5)).sqrt()
        cubes = guess.view(14, 14, 2, 16, 16, 3)[:, :, 1] * spread.permute(1, 2, 0)[:, :, None, None] + level.permute(1, 2, 0)[:, :, None, None]
        return picture(cubes.permute(4, 0, 2, 1, 3).reshape(3, 224, 224)), error[-1], error.mean()


class VJEPA2(Frozen):
    name, row = "V-JEPA 2", "predicted features, decoded"

    def __init__(self, device, decoder="runs/views/decoder.pt"):
        super().__init__(device, "configs/vjepa2.yaml", 2)
        self.decoder = FeatureDecoder().to(device).eval()
        self.decoder.load_state_dict(torch.load(decoder, map_location=device, weights_only=True))

    def view(self, frames, t):
        _, guess, error = self.errors(frames, t)
        return picture(self.decoder(guess[None])[0]), error[-1], error.mean()


    def strip(self, frames, t, path, title):
        """The window that ends at t: seen, happened, decoded from the real, the predicted and the averaged features."""
        x = normalise(resized(frames[t - 30:t + 1:2], 256)[None].to(self.device))
        context, target = self.net.encode_context(x, 8), self.net.encode_target(x)[0].view(8, 16, 16, -1)
        guess = self.net.predict(context, x, 8)[0].view(4, 16, 16, -1)
        average = self.net.context_targets(context, x, 8)[0].view(4, 16, 16, -1).mean(0, keepdim=True).expand(4, -1, -1, -1)
        shots = [f[..., ::-1] for f in frames[t - 30:t + 1:2]][1::2]
        rows = [("seen", shots[:4]), ("what happened", shots[4:])]
        rows += [(text, [picture(v) for v in self.decoder(z)]) for text, z in (
            ("what happened,\ndecoded from its features", target[4:]), ("predicted,\ndecoded", guess), ("average of the seen\nfeatures, decoded", average))]
        fig, axes = plt.subplots(len(rows), 4, figsize=(10.4, 1.36 * len(rows) + 0.3))
        for ax, (text, images) in zip(axes, rows):
            for cell, image in zip(ax, images):
                cell.imshow(cv2.resize(image, (455, 256), interpolation=cv2.INTER_AREA))
                cell.axis("off")
            ax[0].text(-0.04, 0.5, text, transform=ax[0].transAxes, ha="right", va="center", fontsize=9, color=INK)
        for j, cell in enumerate(axes[1]):
            cell.set_title(f"+{0.4 * (j + 1):.1f} s", fontsize=8, color=MUTED, pad=2)
        fig.suptitle(title, fontsize=9, color=MUTED)
        fig.subplots_adjust(left=0.18, right=0.995, top=0.93, bottom=0.005, hspace=0.12, wspace=0.03)
        fig.savefig(path, dpi=130)
        plt.close(fig)


VIEWS = {CLASSIC: HOF, "ConvAE": Autoencoder, "Future frame": FutureFrame, "VideoMAE surprise": VideoMAE, MAIN: VJEPA2}


def choose(scores, limits, clips, levels, skip=()):
    """{why: clip}: for each group the 90th, 50th and 10th percentile of the AUC per clip of the V-JEPA 2 surprise, then the
    clip with the largest share of false alarms (in a tie, the most frames), and the one where HOF + GMM leads by most.
    skip: names that the last two leave out, for example a clip with a readable licence plate."""
    auc = {k: Evaluator(fill_missing(scores[k], levels[k]), [c.labels for c in clips]).per_clip for k in (MAIN, CLASSIC)}
    usable = [i for i, c in enumerate(clips) if c.start >= FIRST + 10 and np.isfinite(auc[MAIN][i])]
    out = {}
    for group, ego in (("ego", True), ("non-ego", False)):
        order = sorted((i for i in usable if clips[i].ego == ego), key=lambda i: auc[MAIN][i])
        for q in (90, 50, 10):
            out[f"{group}, {q}th percentile"] = order[int(q * (len(order) - 1) / 100)]

    def first(value):
        return max((i for i in usable if i not in out.values() and clips[i].name not in skip), key=value)

    def false_alarms(i):
        alarm = scores[MAIN][i][FIRST:clips[i].start] > limits[MAIN]
        return alarm.mean(), alarm.sum()
    out["most false alarms"] = first(false_alarms)
    out["HOF + GMM better"] = first(lambda i: auc[CLASSIC][i] - auc[MAIN][i])
    return out, auc[MAIN]


def moments(clip):
    """Half a second before the anomaly, then a quarter and three quarters of it."""
    n = clip.end - clip.start
    return clip.start - 5, clip.start + n // 4, clip.start + 3 * n // 4


def usual(view, clips, root, n=60, seed=0):
    """Mean and standard deviation of the error at every place, on one normal frame of n clips."""
    rng = np.random.default_rng(seed)
    pool = [c for c in clips if c.start > FIRST]
    maps = []
    for i in rng.permutation(len(pool))[:n]:
        t = int(rng.integers(FIRST, pool[i].start))
        maps.append(view.view(load_frames(clip_folder(root, pool[i].name), pool[i].num_frames)[:t + 1], t)[1])
    return np.mean(maps, 0), np.std(maps, 0)


def overlay(frame, error, level):
    """The frame, coloured where the error is more than 1 (transparent) to 5 (full) standard deviations above usual."""
    z = (error - level[0]) / level[1]
    m = np.clip((cv2.resize(z.astype(np.float32), CELL, interpolation=cv2.INTER_LINEAR) - 1) / 4, 0, 1)
    color = cv2.applyColorMap((255 * m).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    share = 0.75 * np.sqrt(m)[..., None]
    return (cv2.resize(frame, CELL, interpolation=cv2.INTER_AREA) * (1 - share) + color * share).astype(np.uint8)


def curves(scores, limits, i, clip, width, height):
    """Image of the saved scores, and the positions of the first and last frame."""
    fig, axes = plt.subplots(len(VIEWS), 1, figsize=(width / 100, height / 100), dpi=100, sharex=True)
    for ax, k in zip(axes, VIEWS):
        s = scores[k][i]
        ax.axvspan(clip.start, clip.end, color=ORANGE, alpha=0.2, lw=0)
        ax.axhline(limits[k], color=MUTED, lw=0.7, ls="--")
        ax.plot(s, color=BLUE, lw=1.2)
        ax.plot(np.where(s > limits[k], s, np.nan), color=RED, lw=1.6, marker="o", ms=1.4)
        ax.set_xlim(0, clip.num_frames - 1)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=7, colors=MUTED)
        ax.set_ylabel(VIEWS[k].name, rotation=0, ha="right", va="center", fontsize=7.5, color=INK)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[-1].set_xticks(range(0, clip.num_frames, 20), [f"{t // 10} s" for t in range(0, clip.num_frames, 20)])
    fig.subplots_adjust(left=0.16, right=0.985, top=0.98, bottom=0.09, hspace=0.25)
    fig.canvas.draw()
    image, box = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(), axes[0].get_position()
    plt.close(fig)
    return image, box.x0 * width, box.x1 * width


FONT = {(b, n): ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=b)), n)
        for b in ("normal", "bold") for n in (10, 12)}


def compose(frame, t, clip, title, views, plot, alarms):
    w, h = CELL
    width = len(views) * (w + GAP) - GAP
    big = (width - plot[0].shape[1] - GAP, plot[0].shape[0])
    im = Image.new("RGB", (width, 22 + big[1] + 24 + 2 * (h + 15)), "white")
    draw, rgb = ImageDraw.Draw(im), frame[..., ::-1]
    anomaly = clip.start <= t < clip.end
    draw.text((2, 4), title, fill=MUTED, font=FONT["normal", 12])
    im.paste(Image.fromarray(cv2.resize(rgb, big, interpolation=cv2.INTER_AREA)), (0, 22))
    label = f" {t / 10:4.1f} s   label: {'ANOMALY' if anomaly else 'after the anomaly' if t >= clip.end else 'normal'} "
    draw.rectangle((0, 22, draw.textlength(label, FONT["bold", 12]), 39), fill=ORANGE if anomaly else INK)
    draw.text((0, 23), label, fill="white", font=FONT["bold", 12])
    im.paste(Image.fromarray(plot[0]), (big[0] + GAP, 22))
    x = big[0] + GAP + plot[1] + (plot[2] - plot[1]) * t / (clip.num_frames - 1)
    draw.line((x, 22, x, 22 + big[1] - 14), fill=INK, width=2)
    y = 22 + big[1] + 5
    for j, (k, (seen, error)) in enumerate(views.items()):
        x = j * (w + GAP)
        state, color = ("no score yet", MUTED) if alarms[k] is None else ("ALARM", RED) if alarms[k] else ("no alarm", MUTED)
        draw.text((x, y), VIEWS[k].name, fill=INK, font=FONT["bold", 12])
        draw.text((x + w - draw.textlength(state, FONT["bold", 12]), y), state, fill=color, font=FONT["bold", 12])
        for row, (image, text) in enumerate(((seen, VIEWS[k].row), (error, "error above usual"))):
            at = y + 18 + row * (h + 15)
            im.paste(Image.fromarray(image), (x, at))
            draw.text((x, at + h), text, fill=MUTED, font=FONT["normal", 10])
    return im


def stem(out, why):
    return out / why.replace(", ", "_").replace(" + ", "_").replace(" ", "_").lower()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--clips", type=int, nargs="+", help="only these numbers in the list of chosen clips, from 0")
    p.add_argument("--skip", nargs="+", default=(), help="clips not suitable for publication, left out of the last two choices")
    p.add_argument("--every", type=int, default=2, help="frames between two images of the .gif")
    p.add_argument("--out", help="default: results/dota/views, or results/dota/views_test")
    a = p.parse_args()
    paths, device = yaml.safe_load(Path("configs/paths.yaml").read_text()), pick_device()
    dev = split_dev([c for c in load_split(paths["annotations"], "train") if is_consistent(c)])[1]
    clips = dev if a.split == "dev" else load_split(paths["annotations"], "val")
    on_dev = load_methods(dev)
    saved, scores, limits, levels = on_dev if a.split == "dev" else load_test(clips), {}, {}, {}
    for k in VIEWS:
        scales = [scale(s, dev) for s in on_dev[k]]

        def standard(methods):
            return [np.mean([(s - m) / d for s, (m, d) in zip(seeds, scales, strict=True)], 0) for seeds in zip(*methods[k], strict=True)]
        on_scale = standard(on_dev)
        # as in the table of the alarms: only frames with a score of their own
        own = [(s[FIRST:], replace(c, start=c.start - FIRST)) for s, c in zip(on_scale, dev, strict=True) if c.start > FIRST]
        scores[k], limits[k], levels[k] = standard(saved), alarm_threshold(*zip(*own)), normal_level(fill_missing(on_scale), dev)
    chosen, auc = choose(scores, limits, clips, levels, a.skip)
    chosen = [x for n, x in enumerate(chosen.items()) if a.clips is None or n in a.clips]
    out = Path(a.out or "results/dota/views" + "_test" * (a.split == "test"))
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        shown = {i: {} for _, i in chosen}
        frames = {i: load_frames(clip_folder(paths["frames"], clips[i].name), clips[i].num_frames) for i in shown}
        for k, make in VIEWS.items():  # one model in memory at a time
            view = make(device)
            level = usual(view, dev, paths["frames"])
            for i in shown:
                c, worst = clips[i], 0
                for t in sorted({*range(FIRST, c.num_frames, a.every), *moments(c)}):
                    seen, error, score = view.view(frames[i], t)
                    shown[i][k, t] = cv2.resize(seen, CELL, interpolation=cv2.INTER_AREA), overlay(frames[i][t][..., ::-1], error, level)
                    if k != "VideoMAE surprise":  # its score is the mean of three regions
                        worst = max(worst, abs(score - saved[k][0][i][t]) / scale(on_dev[k][0], dev)[1])
                print(f"{k}, {c.name}: largest difference to the saved score {worst:.2g} std", flush=True)
                if k == MAIN:
                    why = next(w for w, n in chosen if n == i)
                    view.strip(frames[i], min(c.start + 10, c.end - 1), f"{stem(out, why)}_vjepa2.png",
                               f"{c.name}, {'ego' if c.ego else 'non-ego'}, {c.category}; the window ends {(min(c.start + 10, c.end - 1) - c.start) / 10:.1f} s after the start of the anomaly")
            del view
    for why, i in chosen:
        c = clips[i]
        title = f"{c.name}   {'ego' if c.ego else 'non-ego'}, {c.category}   ({why}; clip AUC of V-JEPA 2: {auc[i]:.0f})"
        plot = curves(scores, limits, i, c, 640, 206)

        def at(t):
            alarms = {k: bool(scores[k][i][t] > limits[k]) if np.isfinite(scores[k][i][t]) else None for k in VIEWS}
            return compose(frames[i][t], t, c, title, {k: shown[i][k, t] for k in VIEWS}, plot, alarms)
        images = [at(t) for t in range(FIRST, c.num_frames, a.every)]
        name = stem(out, why)
        palette = Image.fromarray(np.vstack([np.asarray(m) for m in images[::max(1, len(images) // 6)]])).quantize(128)
        small = [m.quantize(palette=palette, dither=Image.Dither.NONE) for m in images]
        small[0].save(f"{name}.gif", save_all=True, append_images=small[1:], duration=100 * a.every, loop=0, optimize=True)
        Image.fromarray(np.vstack([np.asarray(at(t)) for t in moments(c)])).save(f"{name}.png")
        print(f"{name}.gif: {len(images)} images, {Path(f'{name}.gif').stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
