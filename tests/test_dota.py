import numpy as np

from tad.data.dota import Clip, is_consistent, load_split, normal_windows, split_dev


def test_official_counts(annotations):
    train, val = load_split(annotations, "train"), load_split(annotations, "val")
    assert (len(train), len(val)) == (3275, 1402)
    assert (sum(c.num_frames for c in train), sum(c.num_frames for c in val)) == (334_903, 142_747)
    assert (sum(c.start for c in train), sum(c.start for c in val)) == (126_029, 51_953)
    assert abs(np.concatenate([c.labels for c in val]).mean() - 0.331) < 5e-4
    assert [c.name for c in train + val if not is_consistent(c)] == ["gXezhrOijmQ_004598"]


def test_dev_shares_no_source_video(annotations):
    train = load_split(annotations, "train")
    fit, dev = split_dev(train)
    assert not {c.source for c in fit} & {c.source for c in dev}
    assert len(fit) + len(dev) == len(train)
    assert 0.08 < len(dev) / len(train) <= 0.1
    assert split_dev(train)[1] == dev


def test_normal_windows_stop_before_the_anomaly():
    clip = Clip("a_000001", 50, 20, 30, "turning", True, "a")
    for length, step in [(16, 1), (4, 5), (20, 1)]:
        starts = list(normal_windows(clip, length, step=step))
        assert starts and max(starts) + (length - 1) * step == clip.start - 1
    assert not list(normal_windows(clip, 21))
