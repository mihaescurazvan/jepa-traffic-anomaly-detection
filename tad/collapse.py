"""Tests of collapse for the twins trained from scratch, on normal frames only. Every limit was fixed before the training.

Tokens are given as (clips, ...) arrays with one window per clip. H: before the projection; Z: after it, the space of the scores."""
import numpy as np
import torch
from torch import nn

LIMIT, CLEAR = .10, .05     # share of the variation between places; growth of the error of the regression on pixels
ALIVE = .05                 # share of the energy that differs between examples; limit of a collapsed model in SADL (2611.21596, p. 6)
FOLDS, PENALTY = 5, .01
DRAWS = 200


def draws(n, times=DRAWS):
    """Bootstrap over the clips: how often every clip is taken. The first row is the sample itself."""
    rng = np.random.default_rng(0)
    return np.stack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(times)])


def with_interval(values):
    """[value, low, high] from the value of the sample, followed by those of the bootstrap."""
    return [float(values[0]), *(float(x) for x in np.percentile(values[1:], (2.5, 97.5)))]


def ratio(a, b, times=2000):
    """Mean of a / mean of b, one value per clip in each, with a paired interval."""
    w = draws(len(a), times)
    return with_interval(w @ np.asarray(a, float) / (w @ np.asarray(b, float)))


def gain(a, b, times=2000):
    """Mean of a - b, one value per clip in each, with a paired interval."""
    w = draws(len(a), times)
    return with_interval(w @ (np.asarray(a, float) - np.asarray(b, float)) / w.sum(1))


def energy(x):
    """x: (clips, times, places, values). alive: share of the energy that is neither common to all tokens nor given by the place
    alone; time: share of this variation that changes inside a clip, close to 0 if only slow features are left."""
    x = x.double()
    total, place, clip = x.square().sum(-1).mean(), x.mean((0, 1)), x.mean(1)
    between = (clip - place).square().sum(-1).mean()
    inside = (x - clip[:, None]).square().sum(-1).mean()
    return {"alive": float((between + inside) / total), "time": float(inside / (between + inside))}


def effective_rank(x):
    """Exponential of the entropy of the eigenvalues of the covariance, after the mean of every place is removed.

    x: (clips, places, values)."""
    x = (x.double() - x.double().mean(0)).flatten(0, 1)
    p = torch.linalg.eigvalsh(x.T @ x / len(x)).clamp_min(0)
    p = p[p > 0] / p.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def shares(z):
    """z: (clips, places, values). Share of the variation that differs between the places of a frame, once the mean of every
    place over the clips is removed, for every bootstrap draw: raw and with standardised dimensions. 0: all tokens are the same.
    Also the number of dimensions with a deviation under 1% of the largest."""
    z = z.double() - z.double().mean((0, 1))
    places, square, clip = z.shape[1], z.square().sum(1), z.mean(1)
    out = []
    for w in torch.tensor(draws(len(z))):
        w = w / w.sum()
        place = torch.tensordot(w, z, 1)
        total = w @ square - place.square().sum(0)
        own = total - places * (w @ clip.square() - place.mean(0).square())
        var = w @ square / places - place.mean(0).square()
        used = var > 1e-12 * var.max()              # below this only the rounding of float32 is left
        out.append([own.sum() / total.sum(), (own / var)[used].sum() / (total / var)[used].sum()])
    deviation = z.square().mean((0, 1)).sqrt()
    return *torch.tensor(out).T.numpy(), int((deviation < .01 * deviation.max()).sum())


def folds(source):
    """Fold of every row; the rows of a source video stay together."""
    return torch.as_tensor(np.unique(np.asarray(source), return_inverse=True)[1] % FOLDS)


def ridge(x, y):
    """Weights of the regression from standardised x to y, both centred."""
    return torch.linalg.solve(x.T @ x / len(x) + PENALTY * torch.eye(x.shape[1], dtype=x.dtype, device=x.device), x.T @ y / len(x))


def standard(x, scale):
    return torch.where(scale > 1e-6 * scale.max(), x / scale.clamp_min(1e-300), 0.)


def pixel_growth(z, pixels, source):
    """By how much the error on the pixels of a patch grows when the tokens change places inside their frame, for every draw.

    Two regressions, one for the true and one for the shuffled tokens; the means of the places come from the training clips."""
    z, pixels = z.double(), pixels.double()
    order = torch.rand(z.shape[:2], generator=torch.Generator().manual_seed(0)).argsort(1)[..., None]
    fold, error = folds(source), torch.zeros(len(z), 2, dtype=torch.float64)
    for k in range(FOLDS):
        train = fold != k
        x, y = z - z[train].mean(0), pixels - pixels[train].mean(0)
        x = standard(x, x[train].square().mean((0, 1)).sqrt())
        for j, tokens in enumerate((x, x.gather(1, order.expand_as(x)))):
            w = ridge(tokens[train].flatten(0, 1), y[train].flatten(0, 1))
            error[~train, j] = (tokens[~train] @ w - y[~train]).square().mean((1, 2))
    true, shuffled = (draws(len(z)) @ error.numpy()).T
    return shuffled / true - 1


def space(z, pixels, source):
    """Do the tokens of a frame still differ between its places? The two shares, the regression and the verdict."""
    raw, standardised, small = shares(z)
    growth = pixel_growth(z, pixels, source)
    return {"raw": with_interval(raw), "standard": with_interval(standardised), "small": small, "growth": with_interval(growth),
            "verdict": space_verdict(raw[0], standardised[0], with_interval(growth))}


def space_verdict(raw, standardised, growth):
    """pass, mark or stop. If the two shares disagree, the regression decides; a pass with a weak regression is only marked."""
    if raw < LIMIT and standardised < LIMIT:
        return "stop"
    if raw >= LIMIT and standardised >= LIMIT:
        return "pass" if growth[0] >= CLEAR else "mark"
    return "pass" if growth[0] >= CLEAR and growth[1] > 0 else "stop"


def probe_errors(x, y, clip, source, device, steps=1000, batch=1024, hidden=256):
    """{linear, mlp}: squared error of the motion read from the tokens, one value per clip in the order of np.unique.

    x: (rows, values), y: (rows,), clip and source of every row. Same folds, seeds and steps for every encoder."""
    exact = "cpu" if str(device).startswith("mps") else device      # no float64 there
    fold, error = folds(source), {k: torch.zeros(len(x), dtype=torch.float64) for k in ("linear", "mlp")}
    for k in range(FOLDS):
        train = fold != k
        a = x.to(exact, torch.float64)
        a = standard(a - a[train].mean(0), a[train].std(0))
        middle, spread = y[train].double().mean(), y[train].double().std()
        b = ((y.double() - middle) / spread).to(exact)[:, None]
        error["linear"][~train] = ((a[~train] @ ridge(a[train], b[train]) - b[~train]) * spread.to(exact)).square()[:, 0].cpu()
        a, b, rows = a.float().to(device), b.float().to(device), torch.nonzero(train)[:, 0]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(k)
            model = nn.Sequential(nn.Linear(a.shape[1], hidden), nn.GELU(), nn.Linear(hidden, 1)).to(device)
            picks = rows[torch.randint(len(rows), (steps, batch))].to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        for i in range(steps):
            optimizer.zero_grad()
            (model(a[picks[i]]) - b[picks[i]]).square().mean().backward()
            optimizer.step()
        with torch.no_grad():
            rest = (~train).to(device)
            error["mlp"][~train] = ((model(a[rest]) - b[rest]) * float(spread)).square()[:, 0].cpu().double()
    clip = np.asarray(clip)
    return {k: np.array([e.numpy()[clip == c].mean() for c in np.unique(clip)]) for k, e in error.items()}


def verdict(row):
    """{stop: [...], mark: [...], note: [...]}: names of the tests that a model fails at one training step."""
    stop = [k for k, bad in (("copy", row["copy"][2] >= 1), ("alive", row["z"]["alive"] < ALIVE), ("space", row["space"]["verdict"] == "stop"),
                             ("reversed", row["damage"]["reversed"][1] <= 0), ("other", row["damage"]["other"][1] <= 0)) if bad]
    mark = ["space"] if row["space"]["verdict"] == "mark" else []
    mark += [f"probe {k}" for k in ("linear", "mlp") if row["probe"]["z"][k][1] <= 0]
    note = ["average"] if row["average"][2] >= 1 else []
    note += ["swapped"] if row["damage"]["swapped"][1] <= 0 else []
    return {"stop": stop, "mark": mark, "note": note}
