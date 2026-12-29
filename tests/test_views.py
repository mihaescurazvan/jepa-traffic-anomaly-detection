import numpy as np
import torch

from score_profile import CLASSIC, MAIN
from tad.data.dota import Clip
from tad.models.decoder import FeatureDecoder
from views_figure import blocks, choose, overlay


def test_decoder_keeps_the_place():
    net, z = FeatureDecoder(dim=8).eval(), torch.randn(1, 16, 16, 8)
    with torch.no_grad():
        a = net(z)
    assert a.shape == (1, 3, 128, 128)


def test_blocks_and_overlay_follow_the_place():
    error = torch.zeros(256, 256)
    error[:16, -16:] = 1
    b = blocks(error)
    assert b.shape == (16, 16) and b[0, -1] == 1 and b.sum() == 1
    frame = np.zeros((256, 455, 3), np.uint8)
    out = overlay(frame, 10 * b, (np.zeros((16, 16)), np.ones((16, 16))))
    assert out[0, -1].sum() > 0 and out[-1].sum() == 0 and out[:, 0].sum() == 0


def test_clips_are_chosen_by_the_rule():
    rng = np.random.default_rng(0)
    clips = [Clip(f"c{i}", 100, 50, 80, "", i % 2 == 0, f"s{i}") for i in range(40)]
    scores = {k: [rng.normal(size=100) + g * i / 40 * c.labels for i, c in enumerate(clips)] for k, g in ((MAIN, 3), (CLASSIC, 0))}
    chosen, auc = choose(scores, {MAIN: 1.0}, clips, {MAIN: 0, CLASSIC: 0})
    assert len(set(chosen.values())) == 8
    for group, ego in (("ego", True), ("non-ego", False)):
        three = [chosen[f"{group}, {q}th percentile"] for q in (90, 50, 10)]
        assert all(clips[i].ego == ego for i in three)
        assert auc[three[0]] >= auc[three[1]] >= auc[three[2]]
    worst = clips[chosen["most false alarms"]].name
    skipped = choose(scores, {MAIN: 1.0}, clips, {MAIN: 0, CLASSIC: 0}, skip=(worst,))[0]
    assert clips[skipped["most false alarms"]].name != worst
    assert all(skipped[k] == v for k, v in chosen.items() if "percentile" in k)
