import numpy as np
import pytest
import yaml

import final_table
from final_scores import final_methods
from final_table import analyse, compare_tables, comparisons, completed, load_all, prepare, verdict
from tad.data.dota import Clip
from tests.conftest import ROOT


def clips(n, source, frames=80):
    return [Clip(f"{source}{i}", frames, 40, 60, "x", i % 2 == 0, f"{source}{i // 2}") for i in range(n)]


def scores(clips, seed, first=30):
    rng = np.random.default_rng(seed)
    return [np.where(np.arange(c.num_frames) < first, np.nan, rng.normal(size=c.num_frames) + c.labels) for c in clips]


def test_every_method_has_a_title_and_the_main_comparisons_are_those_of_the_plan():
    assert {m["method"] for m in final_methods(ROOT / "configs").values()} == {*final_table.TITLES, final_table.CHECK}
    main, more, secondary = comparisons()
    assert main == [("vjepa2 surprise", b) for b in ("anomaly_frequency", "HOF + GMM", "future frame, 3 seeds", "vjepa2 average")]
    assert not set(main) & {*more, *secondary}


def test_no_table_of_the_test_split_before_all_scores_are_ready(tmp_path):
    with pytest.raises(SystemExit, match="38 of 38 score files of the test split are missing"):
        load_all("test", [], clips(2, "a"), clips(2, "b"), tmp_path)


def test_thresholds_and_the_value_of_a_short_clip_come_from_dev():
    dev, test = clips(6, "d"), [*clips(6, "t"), Clip("short", 26, 10, 20, "x", True, "s")]
    on_dev, mine = {"m": [scores(dev, 0)]}, {"m": [[*scores(test[:-1], 1), np.full(26, np.nan)]]}
    filled, dev_filled, used = prepare(mine, on_dev, test, dev, 0)
    level = np.median(np.concatenate([s[:c.start] for s, c in zip(dev_filled["m"][0], dev)]))
    assert len(used) == 7 and (filled["m"][0][-1] == level).all()
    assert len(prepare(mine, on_dev, test, dev, 30)[2]) == 6 and completed(mine, test) == {}
    # scores 10 higher on the test split: every frame is above the threshold of dev
    high = {"m": [[s + 10 for s in mine["m"][0]]]}
    for first in (0, 30):
        r = analyse((high, on_dev, test[:-1], dev, "all", first, [], 5, "name"))
        assert r["rows"]["m"]["recall"][0] == 100 == r["rows"]["m"]["false_alarms"][0]


def test_verdict_needs_the_whole_interval():
    assert [verdict(v) for v in ([3, 1, 5], [3, -1, 7], [-3, -5, -1])] == ["better", "cannot say", "worse"]


def test_differences_between_tables_are_found(tmp_path):
    table = "# T\n\n### {}\n\n| method | auc |\n|---|---:|\n| {} | {} [60.0, 62.0] |\n"
    (tmp_path / "old.md").write_text(table.format("All frames", "convae_3_seeds", 61.0))
    for value, title, same in ((61.1, "All frames", True), (61.3, "All frames", False)):
        (tmp_path / "new.md").write_text(table.format(title, "ConvAE, 3 seeds", value))
        assert compare_tables(tmp_path / "new.md", [tmp_path / "old.md"])[1] == same
    (tmp_path / "new.md").write_text(table.format("Common frames", "ConvAE, 3 seeds", 61.0))
    with pytest.raises(ValueError):
        compare_tables(tmp_path / "new.md", [tmp_path / "old.md"])


def test_the_rule_of_the_lists_is_the_metric_of_the_table():
    assert yaml.safe_load((ROOT / "configs" / "final_test.yaml").read_text())["main_comparisons"]["metric"] == final_table.MAIN
