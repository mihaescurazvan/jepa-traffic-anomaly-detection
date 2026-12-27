"""From the errors of a predicted future to one causal score per frame, the same for every frozen model."""
import numpy as np
import torch

LENGTH, CONTEXT, STRIDE = 16, 8, 2         # frames of a window, frames seen by the model, distance between windows
TUBELETS = ("last", "mean")                # which predicted tubelets give the score of the window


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


def window_errors(model, frames, index, prepare, n_ctx=CONTEXT, batch=8, device="cpu"):
    """{name: (windows, future tubelets, h, w)}. frames: (N, 3, H, W), uint8; prepare: the input of the model."""
    parts = []
    for i in range(0, len(index), batch):
        x = frames[torch.as_tensor(index[i:i + batch], device=frames.device)].to(device)
        parts.append({k: v.float().cpu().numpy() for k, v in model.errors(prepare(x), n_ctx).items()})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
