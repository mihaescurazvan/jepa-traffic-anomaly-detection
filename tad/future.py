"""From the errors of a predicted future to one causal score per frame, the same for every frozen model."""
import numpy as np
import torch
from torch import nn

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # pre-training of V-JEPA 2 and of VideoMAE
LENGTH, CONTEXT, STRIDE = 16, 8, 2         # frames of a window, frames seen by the model, distance between windows
TUBELETS = ("last", "mean")                # which predicted tubelets give the score of the window


def normalise(frames):
    """(B, T, 3, H, W) uint8 -> (B, 3, T, H, W) with the statistics of the pre-training."""
    mean, std = (torch.tensor(v, device=frames.device).view(3, 1, 1) for v in (MEAN, STD))
    return ((frames.float() / 255 - mean) / std).transpose(1, 2)


class FutureModel(nn.Module):
    """A frozen model that predicts the tokens of the later frames from those of the first ones.

    A model gives encode_context (the later frames are removed before the attention), encode_late (removed after it,
    only to show the leak), encode_whole (tokens of the whole window), encode_target, context_targets (the targets of
    the context, without the future), predict and fresh_predictor (the same network with random weights)."""
    patch = 16
    power = 1                   # of the error: 1 or 2
    targets_see_future = False  # the target of a frame also depends on the later frames of the window
    predicts = True             # has a predictor of its own targets; without one there are only copy and average

    def add_untrained(self, seeds):
        """Predictors with random weights, a control for the trained one."""
        if not self.predicts:
            return
        self.untrained = nn.ModuleList(self.fresh_predictor(s) for s in seeds).eval().requires_grad_(False)

    def split(self, clip, n_ctx):
        """Positions of the context tokens and of the future tokens."""
        b, _, t, h, w = clip.shape
        if h != w:
            raise ValueError("the models place the tokens on a square grid")
        if n_ctx % 2 or t % 2 or not 0 < n_ctx < t:
            raise ValueError("a token covers two frames")
        per_t = (h // self.patch) * (w // self.patch)
        ids = torch.arange(per_t * t // 2, device=clip.device).expand(b, -1)
        return ids[:, :per_t * n_ctx // 2], ids[:, per_t * n_ctx // 2:]

    @torch.no_grad()
    def errors(self, clip, n_ctx, whole=None):
        """clip: (B, 3, T, H, W), normalised. {name: (B, future tubelets, h, w)}, mean error of each token.

        surprise: the predictor. copy: the target of the last context tubelet, repeated. average: the mean of the
        context tubelets at the same position. The _seen variants take them from targets that have seen the future.
        untrained0, ...: predictors with random weights. whole: encode_whole(clip), if it is already known."""
        b, side = len(clip), clip.shape[-1] // self.patch
        context, target = self.encode_context(clip, n_ctx), self.encode_target(clip, whole)
        k = self.split(clip, n_ctx)[0].shape[1]
        future = target[:, k:]

        def repeat(tubelet):
            return tubelet.repeat(1, future.shape[1] // side ** 2, 1)
        guess = {"surprise": self.predict(context, clip, n_ctx)} if self.predicts else {}
        guess |= {f"untrained{i}": self.predict(context, clip, n_ctx, p) for i, p in enumerate(self._modules.get("untrained", ()))}
        known = {"": self.context_targets(context, clip, n_ctx)}
        if self.targets_see_future:
            known["_seen"] = target[:, :k]
        for name, z in known.items():
            guess["copy" + name] = repeat(z[:, -side ** 2:])
            guess["average" + name] = repeat(z.view(b, -1, side ** 2, z.shape[-1]).mean(1))
        return {n: ((g - future).abs() ** self.power).mean(-1).view(b, -1, side, side) for n, g in guess.items()}


def window_index(lengths, offset, length=LENGTH, step=1, stride=STRIDE):
    """(windows, length) positions in the bank; the windows of a clip end at frames (length - 1) * step, + stride, ..."""
    span = (length - 1) * step
    if min(lengths) <= span:
        raise ValueError(f"a clip is shorter than {span + 1} frames")
    back = step * np.arange(length)[::-1]
    return np.concatenate([(at + np.arange(span, n, stride))[:, None] - back for n, at in zip(lengths, offset)])


def window_scores(errors, tubelets):
    """(windows, future tubelets, h, w) -> (windows,): mean error of the last tubelet or of all."""
    return (errors[:, -1:] if tubelets == "last" else errors).reshape(len(errors), -1).mean(1)


def frame_scores(index, scores, lengths, offset):
    """One array per clip. The score of a window goes to its last frame, because the targets have seen the whole window.

    A frame where no window ends takes the score of the frame before it; the first frames stay NaN."""
    out = np.full(sum(lengths), np.nan)
    out[index[:, -1]] = scores
    clips = []
    for n, at in zip(lengths, offset):
        s, t = out[at:at + n], np.arange(n)
        last = np.maximum.accumulate(np.where(np.isnan(s), -1, t))
        clips.append(np.where(last < 0, np.nan, s[last]))
    return clips


def window_errors(model, frames, index, n_ctx=CONTEXT, batch=8, device="cpu"):
    """{name: (windows, future tubelets, h, w)}. frames: (N, 3, H, W), uint8."""
    parts = []
    for i in range(0, len(index), batch):
        x = frames[torch.as_tensor(index[i:i + batch], device=frames.device)].to(device)
        parts.append({k: v.float().cpu().numpy() for k, v in model.errors(normalise(x), n_ctx).items()})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
