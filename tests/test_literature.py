import cv2
import numpy as np
import pytest

from tad.classic.combinations import Combinations, align, cube_counts, cube_gradients
from tad.classic.motion import camera_motion
from tad.classic.surprise import CELLS, CHANNELS, cell_source, channels, gamma_kl, surprise
from tests.test_classic import translation, with_object

N = CELLS[0] * CELLS[1]


def gray(frames):
    return [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]


def unions(rng, bases, n, noise=0.02):
    x = np.concatenate([rng.normal(size=(n, q.shape[1])) @ q.T for q in bases])
    x += noise * rng.normal(size=x.shape)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_combinations_recover_known_subspaces():
    rng = np.random.default_rng(0)
    bases = [np.linalg.qr(rng.normal(size=(60, 4)))[0] for _ in range(5)]
    x, clip = unions(rng, bases, 800), rng.integers(0, 100, 4000)
    m = Combinations(0.3, s=4).fit(x, clip)
    assert len(m.bases) <= 8 and m.covered >= 0.99
    outside = rng.normal(size=(200, 60))
    outside /= np.linalg.norm(outside, axis=1, keepdims=True)
    assert np.percentile(m.score(unions(rng, bases, 50)), 95) < 0.3 < m.score(outside).min()
    direct = np.min([((x[:50] - x[:50] @ q @ q.T) ** 2).sum(1) for q in m.bases], axis=0)
    assert np.allclose(m.score(x[:50]), direct)


def test_a_subspace_must_cover_several_clips():
    rng = np.random.default_rng(0)
    common, single = (np.linalg.qr(rng.normal(size=(60, 4)))[0] for _ in range(2))
    x = np.concatenate([unions(rng, [common], 2000), unions(rng, [single], 300)])
    clip = np.r_[rng.integers(0, 100, 2000), np.full(300, 100)]
    m = Combinations(0.1, s=4).fit(x, clip)
    assert np.median(m.score(x[2000:])) > 0.5 > np.median(m.score(x[:2000]))


def test_alignment_removes_the_temporal_gradient_of_the_camera():
    f = gray(translation(5, 6, 0))
    raw, motion = cube_gradients(f)
    assert [len(g) for g in raw] == cube_counts("wide") and raw[0].shape[1] == 1500
    assert sum(cube_counts("paper")) == 208 == sum(len(g) for g in cube_gradients(f, scales="paper")[0])
    aligned, _ = cube_gradients(*align(f, [camera_motion(a, b)[0] for a, b in zip(f, f[1:])]))
    assert cube_gradients(f, kind="temporal")[0][0].shape == (8, 500) and motion[2].min() > 1
    assert max(m.max() for m in cube_gradients([f[0]] * 5)[1]) == 0  # nothing moves
    time = slice(1000, 1500)
    ok = np.isfinite(aligned[2]).all(1)
    assert 0.6 < ok.mean() < 1  # the cubes at the side that the older frames do not cover have no value
    assert np.abs(aligned[2][ok, time]).mean() < 0.2 * np.abs(raw[2][ok, time]).mean()
    assert align(f, [None] * 4) == (None, None)


def test_gamma_kl_matches_numerical_integration():
    a1, b1, a0, b0 = 12.0, 4.0, 7.0, 3.0
    x = np.linspace(1e-6, 30, 400_001)
    p, q = (b ** a * x ** (a - 1) * np.exp(-b * x) / np.prod(np.arange(1, int(a))) for a, b in ((a1, b1), (a0, b0)))
    assert gamma_kl(a1, b1, a0, b0) == pytest.approx(np.trapezoid(p * np.log(p / q), x), rel=1e-4)
    assert gamma_kl(a0, b0, a0, b0) == 0


def test_surprise_peaks_at_a_change_and_gets_used_to_it():
    rate = np.full((N, 1), 10.0)
    jump, blink = np.full((40, N, 1), 10.0), np.full((40, N, 1), 10.0)
    jump[20:] = 30
    blink[20::2] = 30
    s = surprise(jump, rate, 0.7)["bayes"][:, 0]
    assert s.argmax() == 20 and s[20] > 20 * s[19] and s[26] < 0.1 * s[20]
    b = surprise(blink, rate, 0.7)["bayes"][:, 0]
    assert b[30:].max() < 0.5 * b[20]  # a blinking light surprises less and less
    assert surprise(jump, rate, 0.95)["bayes"][26, 0] > 0.2 * surprise(jump, rate, 0.95)["bayes"][20, 0]


def test_surprise_uses_only_the_past():
    x = np.random.default_rng(0).gamma(5, 2, (12, N, 3))
    y = x.copy()
    y[8:] += 20
    rate = np.full((N, 3), 10.0)
    assert np.array_equal(surprise(x, rate, 0.7)["bayes"][:8], surprise(y, rate, 0.7)["bayes"][:8])


def test_beliefs_that_move_with_the_scene_are_less_surprised_by_the_camera():
    frames = translation(8, 16, 0)  # one cell per frame
    pairs = [(a, b, camera_motion(*gray((a, b)))[0]) for a, b in zip(frames, frames[1:])]
    x = np.stack([channels(a, b) for a, b, _ in pairs])[:, :, :9]  # appearance only
    assert x.shape[1:] == (N, 9) and channels(*frames[:2]).shape[1] == len(CHANNELS) and (x >= 0).all()
    sources = np.stack([cell_source(h, frames[0].shape) for *_, h in pairs])
    assert np.allclose(sources[0].reshape(*CELLS, 2)[5, 5], [6, 5], atol=0.05)
    rate = np.broadcast_to(x.mean((0, 1)), x.shape[1:]).copy()
    inner = np.arange(N).reshape(CELLS)[2:-2, 2:18].ravel()
    still, moving = surprise(x, rate, 0.7)["bayes"][3:, inner], surprise(x, rate, 0.7, sources)["bayes"][3:, inner]
    assert moving.mean() < 0.5 * still.mean()


def test_moving_object_is_surprising_in_its_cells():
    f = with_object(8)
    pairs = [(a, b, camera_motion(*gray((a, b)))[0]) for a, b in zip(f, f[1:])]
    x = np.stack([channels(a, b, h) for a, b, h in pairs])
    s = np.nanmean(x[:, :, -4:].sum(-1), 0).reshape(CELLS)  # residual motion
    assert s[5:7, 16:19].mean() > 5 * np.nanmedian(s)


def test_a_scene_unlike_the_average_is_not_surprising_by_itself():
    x = np.random.default_rng(0).normal(40, 1, (30, N, 1))
    s = surprise(x, np.full((N, 1), 5.0), 0.95)["bayes"].mean(1)
    assert s[:5].mean() == pytest.approx(s[20:].mean(), rel=0.3)


def test_an_empty_channel_of_a_long_video_stays_silent():
    x = np.zeros((400, N, 2))
    x[..., 1] = 5
    s = surprise(x, np.tile([0.0, 5.0], (N, 1)), 0.7)["bayes"]  # colour channels of a gray video
    assert np.isfinite(s).all() and s[50:].max() < 0.1


def test_a_trace_of_an_absent_colour_is_a_small_surprise():
    x = np.zeros((60, N, 1))
    x[50:] = 0.01
    assert surprise(x, np.zeros((N, 1)), 0.7)["bayes"][50, 0] < 0.1
