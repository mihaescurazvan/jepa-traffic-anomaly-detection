"""Frame-level metrics. Scores and labels are lists with one array per clip; NaN means that a frame has no score."""
import numpy as np

BINS = 20  # intervals of relative position for the stratified AUC


def fill_missing(scores, empty=None):
    """Replace NaN with the last valid score, and with the first valid one at the start of the clip.

    empty: the value of a clip without any score, which is an error by default."""
    filled = []
    for s in scores:
        s = np.asarray(s, float)
        ok = np.flatnonzero(~np.isnan(s))
        if len(ok) == 0 and empty is not None:
            filled.append(np.full(len(s), float(empty)))
            continue
        if len(ok) == 0:
            raise ValueError("a clip has no valid score")
        last = np.maximum.accumulate(np.where(np.isnan(s), -1, np.arange(len(s))))
        filled.append(s[np.where(last < 0, ok[0], last)])
    return filled


def minmax(scores):
    """Per-clip min-max normalisation of the official DoTA code; it uses the whole clip."""
    return [(s - np.nanmin(s)) / (np.nanmax(s) - np.nanmin(s) + 1e-7) for s in scores]


class WeightedAUC:
    """AUC (%) of a fixed set of frames for any weights; ties count as one half."""

    def __init__(self, s, y):
        self.order = np.argsort(s, kind="stable")
        ranked = s[self.order]
        self.starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
        self.y = y[self.order].astype(float)

    def __call__(self, w):
        w = w[self.order]
        pos = np.add.reduceat(w * self.y, self.starts)
        neg = np.add.reduceat(w * (1 - self.y), self.starts)
        p, n = pos.sum(), neg.sum()
        if p == 0 or n == 0:
            return np.nan, 0.0
        return 100 * (pos * (np.cumsum(neg) - neg / 2)).sum() / (p * n), p * n


class Evaluator:
    """All AUC variants of one method. `weights` holds how many times each clip is counted."""

    def __init__(self, scores, labels):
        for s, y in zip(scores, labels, strict=True):
            if len(s) != len(y):
                raise ValueError("scores and labels of a clip differ in length")
        keep = [~np.isnan(np.asarray(s, float)) for s in scores]
        s = np.concatenate([np.asarray(x, float)[k] for x, k in zip(scores, keep)])
        m = np.concatenate([np.asarray(x, float)[k] for x, k in zip(minmax(scores), keep)])
        y = np.concatenate([np.asarray(x)[k] for x, k in zip(labels, keep)])
        rel = np.concatenate([(np.arange(len(k)) / len(k))[k] for k in keep])
        self.clip = np.concatenate([np.full(k.sum(), i) for i, k in enumerate(keep)])
        self.raw, self.norm = WeightedAUC(s, y), WeightedAUC(m, y)
        bins = np.minimum((rel * BINS).astype(int), BINS - 1)
        # vehicles often stand still after an accident, so any motion score is low there; the onset variant leaves
        # out the frames after the anomaly
        until = np.concatenate([(np.arange(len(z)) <= max(np.flatnonzero(z), default=len(z)))[k]
                                for z, k in zip(labels, keep)])
        self.strata, self.onset = ([(np.flatnonzero(use & (bins == b)), WeightedAUC(s[use & (bins == b)],
                                                                                    y[use & (bins == b)]))
                                    for b in range(BINS) if (use & (bins == b)).any()]
                                   for use in (np.ones(len(s), bool), until))
        self.per_clip = np.array([WeightedAUC(np.asarray(x, float)[k], np.asarray(z)[k])(np.ones(k.sum()))[0]
                                  if k.any() else np.nan for x, z, k in zip(scores, labels, keep)])

    def __call__(self, weights=None):
        weights = np.ones(len(self.per_clip)) if weights is None else weights
        w = weights[self.clip]
        ok = ~np.isnan(self.per_clip)
        return {
            "auc": self.raw(w)[0],
            "auc_minmax": self.norm(w)[0],
            "auc_clip": np.average(self.per_clip[ok], weights=weights[ok]),
            "auc_position": self.stratified(self.strata, w),
            "auc_onset": self.stratified(self.onset, w),
        }

    @staticmethod
    def stratified(strata, w):
        """Mean AUC of the intervals of relative position, weighted by the number of pairs."""
        parts = [auc(w[idx]) for idx, auc in strata]
        total = sum(n for _, n in parts)
        return sum(a * n for a, n in parts if n) / total if total else np.nan


def bootstrap(evaluators, groups, n=1000, seed=0):
    """Metrics under resampling of `groups` (one id per clip); all evaluators see the same samples.

    Returns one {metric: array of n values} per evaluator, so that differences are paired."""
    rng = np.random.default_rng(seed)
    _, group = np.unique(np.asarray(groups), return_inverse=True)
    k = group.max() + 1
    out = [[] for _ in evaluators]
    for _ in range(n):
        weights = np.bincount(rng.integers(0, k, k), minlength=k)[group].astype(float)
        for rows, ev in zip(out, evaluators):
            rows.append(ev(weights))
    return [{m: np.array([r[m] for r in rows]) for m in rows[0]} for rows in out]


def interval(values, level=95):
    return tuple(np.percentile(values, [(100 - level) / 2, (100 + level) / 2]))


class AveragePrecision:
    """Average precision (%) of a fixed set of frames for any weights; frames with equal scores enter together.

    A score without information gets the share of positive frames, not 50."""

    def __init__(self, s, y):
        self.order = np.argsort(-s, kind="stable")
        ranked = s[self.order]
        self.starts = np.flatnonzero(np.r_[True, ranked[1:] != ranked[:-1]])
        self.y = y[self.order].astype(float)

    def __call__(self, w):
        w = w[self.order]
        pos = np.add.reduceat(w * self.y, self.starts)
        alarms = np.cumsum(np.add.reduceat(w, self.starts))
        if pos.sum() == 0:
            return np.nan
        return 100 * (pos * np.cumsum(pos) / np.maximum(alarms, 1e-12)).sum() / pos.sum()


def normal_level(scores, clips):
    """Median score of the frames before the anomaly, for clips too short for a score. Always from the development split."""
    return np.median(np.concatenate([s[:c.start] for s, c in zip(scores, clips, strict=True)]))


def alarm_threshold(scores, clips, rate=10):
    """Score exceeded by `rate` % of the frames before the anomaly. Always computed on the development split."""
    return np.percentile(np.concatenate([s[:c.start] for s, c in zip(scores, clips, strict=True)]), 100 - rate)


class Alarms:
    """Metrics of the alarms, i.e. of the frames with a score above a fixed threshold. `weights` as in Evaluator."""

    def __init__(self, scores, clips, threshold):
        alarm = [np.asarray(s, float) > threshold for s in scores]
        self.before = np.array([[a[:c.start].sum(), c.start] for a, c in zip(alarm, clips, strict=True)], float)
        self.inside = np.array([[a[c.start:c.end].sum(), c.end - c.start] for a, c in zip(alarm, clips)], float)
        self.alarms = np.array([a.sum() for a in alarm], float)
        # frames from the start of the anomaly to the first alarm inside it
        self.delay = np.array([a[c.start:c.end].argmax() if a[c.start:c.end].any() else np.nan
                               for a, c in zip(alarm, clips)])

    def __call__(self, weights=None):
        w = np.ones(len(self.alarms)) if weights is None else weights
        found, (hits, positive), (false, normal) = ~np.isnan(self.delay), w @ self.inside, w @ self.before
        delays = np.repeat(self.delay[found], w[found].astype(int))
        return {
            "recall": 100 * hits / positive,
            "precision": 100 * hits / (w @ self.alarms) if w @ self.alarms else np.nan,
            "false_alarms": 100 * false / normal,
            "delay": float(np.median(delays)) if len(delays) else np.nan,
            "detected": 100 * w[found].sum() / w.sum(),
        }
