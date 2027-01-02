"""Twins trained from scratch: small models with random weights and simulated collapses."""
import copy
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import scratch_checks
import scratch_choice
from copy_error import patches
from tad.collapse import ALIVE, effective_rank, energy, gain, probe_errors, ratio, space, space_verdict, verdict
from tad.config import load_config
from tad.data.dota import Clip
from tad.future import window_index
from tad.models.lewm import TARGETS, Head, PredictorBlock, Twin, one_of_each_region, patch_pixels, sigreg
from tad.scratch import calibrate, draw_batch, encode_windows, losses, make_optimizer, measure, pixels_in, rate, update
from tests.conftest import ROOT
from train_scratch import Checks, bdd100k_clips, check_causal, flow_targets, pretraining_steps, region_tokens

SHAPE = {"size": 112, "dim": 24, "depth": 2, "heads": 2, "predictor_depth": 2, "predictor_heads": 2, "head_dim": 12, "hidden": 32}
CFG = {"seed": 0, "lr": 1e-3, "weight": 0.09, "factor": 128, "warmup": 0.01, "weight_decay": 1e-3, "clip_grad": 1.0, "step": 2, "eval_batch": 8}
OFFICIAL = ROOT.parent / "third_party" / "le-wm" / "module.py"


def small(target="latent", seed=0, **more):
    return Twin(target, seed, **{**SHAPE, **more})


def frames(n, seed=0, size=112):
    """Smooth random images, uint8."""
    x = torch.rand(n, 3, 14, 14, generator=torch.Generator().manual_seed(seed))
    return (torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear") * 255).byte()


@pytest.fixture(scope="module")
def official():
    if not OFFICIAL.exists():
        pytest.skip("the code of LeWorldModel is not here")
    pytest.importorskip("einops")
    spec = importlib.util.spec_from_file_location("official_lewm", OFFICIAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def test_predictor_block_is_the_official_one(official):
    ours, theirs = PredictorBlock(24, 2, 12, 32, 0.1).eval(), official.ConditionalBlock(24, 2, 12, 32, 0.1).eval()
    names = {"inner1.weight": "attn.norm.weight", "inner1.bias": "attn.norm.bias", "qkv.weight": "attn.to_qkv.weight",
             "out.weight": "attn.to_out.0.weight", "out.bias": "attn.to_out.0.bias", "inner2.weight": "mlp.net.0.weight",
             "inner2.bias": "mlp.net.0.bias", "mlp.0.weight": "mlp.net.1.weight", "mlp.0.bias": "mlp.net.1.bias",
             "mlp.3.weight": "mlp.net.4.weight", "mlp.3.bias": "mlp.net.4.bias", "condition.1.weight": "adaLN_modulation.1.weight",
             "condition.1.bias": "adaLN_modulation.1.bias"}
    state = theirs.state_dict()
    assert set(names.values()) == set(state)
    for v in state.values():
        v.copy_(torch.randn_like(v))
    ours.load_state_dict({k: state[v] for k, v in names.items()})
    x, c = torch.randn(3, 4, 24), torch.randn(3, 4, 24)
    assert torch.allclose(ours(x, torch.ones(4, 4).tril().bool(), c), theirs(x, c), atol=1e-5)


@torch.no_grad()
def test_head_and_sigreg_are_the_official_ones(official):
    ours, theirs = Head(24, 32, 8), official.MLP(24, 32, 8, torch.nn.BatchNorm1d)
    ours.load_state_dict(theirs.state_dict())
    x = torch.randn(5, 7, 24)
    assert torch.allclose(ours(x), theirs(x.flatten(0, 1)).view(5, 7, 8), atol=1e-6)
    z = 0.5 * torch.randn(4, 100, 24) + 0.3
    torch.manual_seed(3)
    expected = official.SIGReg()(z)
    assert torch.allclose(sigreg(z, 100, torch.Generator().manual_seed(3)), expected, rtol=1e-4)
    assert torch.allclose(sigreg(z, 128, torch.Generator().manual_seed(3)), 1.28 * expected, rtol=1e-4)


def test_twins_differ_only_in_the_last_layer():
    a, b = (small(t).state_dict() for t in TARGETS)
    assert a.keys() == b.keys()
    assert {k for k in a if a[k].shape != b[k].shape or not torch.equal(a[k], b[k])} == {"output.net.3.weight", "output.net.3.bias"}
    assert not torch.equal(small(seed=1).place, small().place)


def test_number_of_parameters():
    n = [sum(p.numel() for p in Twin(t, 0).parameters()) for t in TARGETS]
    assert n == [17_927_232, 18_738_636]
    assert n[1] - n[0] == 2049 * (588 - 192)


@torch.no_grad()
def test_no_later_frame_is_seen():
    model = small().eval()
    x = torch.randn(2, 4, 3, 112, 112)
    h, z = model.encode(x)
    y = x.clone()
    y[:, 2] += 1
    z2 = model.encode(y)[1]
    assert torch.equal(z[:, [0, 1, 3]], z2[:, [0, 1, 3]]) and not torch.equal(z[:, 2], z2[:, 2])
    for block in model.predictor:                       # with the zero start the blocks would do nothing
        torch.nn.init.normal_(block.condition[1].weight, std=0.1)
    a, b = model.predict(z[:, :3]), model.predict(z2[:, :3])
    assert a.shape == (2, 3, 64, 24)
    assert torch.equal(a[:, :2], b[:, :2]) and not torch.allclose(a[:, 2], b[:, 2])
    assert torch.allclose(model.predict(z[:, :1]), a[:, :1], atol=1e-5)
    moved = z[:, :3].clone()
    moved[:, 0, 5] = 3 * torch.randn(2, 24)             # one place of an earlier frame reaches every place of the later predictions
    assert ((model.predict(moved)[:, 2] - a[:, 2]).abs().amax(-1) > 1e-5).all()


def test_patches_have_the_order_of_the_tokens():
    x = frames(2)
    ours = patch_pixels(x[None])[0]
    assert torch.allclose(ours, patches(x).flatten(-2), atol=1e-6)
    y = torch.zeros(1, 1, 3, 112, 112)
    y[..., 14:28, 42:56] = torch.rand(14, 14)           # second row, fourth column
    changed = patch_pixels(y * 255)[0, 0].abs().sum(-1)
    model = small()
    with torch.no_grad():
        seen = (model.embed(y[0]) - model.embed(0 * y[0])).flatten(2).abs().sum(1)[0]
    assert changed.nonzero().tolist() == seen.nonzero().tolist() == [[11]]


def test_one_token_of_each_region():
    z = torch.arange(256.).view(1, 1, 256, 1).expand(6, 4, -1, -1)
    out = one_of_each_region(z, torch.Generator().manual_seed(0))
    assert out.shape == (4, 6 * 32, 1) and torch.equal(out[0], out[3])
    place = out[0, :, 0].view(6, 32).long()
    region = place // 16 // 4 * 8 + place % 16 // 2
    assert torch.equal(region, torch.arange(32).expand(6, -1))
    assert len(place.unique(dim=0)) == 6


def test_learning_rate():
    r = [rate(s, 1000, 0.01) for s in range(1000)]
    assert r[0] == pytest.approx(0.1) and max(r) == 1 and r[9] == r[10] == 1
    assert all(a >= b for a, b in zip(r[10:], r[11:])) and r[-1] < 1e-4 and r[505] == pytest.approx(0.5)


def test_batches_come_from_different_clips():
    clip = np.repeat(np.arange(50), np.arange(1, 51))
    rows = draw_batch(clip, 3, 20, 0)
    assert len(np.unique(clip[rows])) == 20
    assert np.array_equal(rows, draw_batch(clip, 3, 20, 0)) and not np.array_equal(rows, draw_batch(clip, 4, 20, 0))
    count = np.bincount(clip[np.concatenate([draw_batch(clip, s, 5, 0) for s in range(4000)])])
    assert count[40:].mean() / count[8:12].mean() == pytest.approx(46.5 / 10.5, rel=0.15)


def test_losses():
    x = frames(16).view(4, 4, 3, 112, 112).float()
    for t in TARGETS:
        model = small(t).train()
        error, spread = losses(model, x, CFG, 0)
        with torch.no_grad():
            z = model.encode(pixels_in(x))[1]
        assert spread.requires_grad and error.requires_grad and torch.isfinite(error + spread) and z.shape == (4, 4, 64, 24)
        assert not losses(model, x, {**CFG, "weight": 0}, 0)[1].requires_grad
    # the target of the latent twin keeps its gradient
    model = small()
    z = model.encode(pixels_in(x))[1]
    z.retain_grad()
    (model.predict(z[:, :-1]) - z[:, 1:]).square().mean().backward()
    assert z.grad[:, -1].abs().sum() > 0


def test_checkpointing_changes_nothing():
    x, out = frames(16).view(4, 4, 3, 112, 112).float(), []
    for save_memory in (False, True):
        model = small(save_memory=save_memory).train()
        for block in model.predictor:
            torch.nn.init.constant_(block.condition[1].bias, 0.1)
        torch.manual_seed(0)
        error, spread = losses(model, x, CFG, 0)
        (error + spread).backward()
        out.append([p.grad for p in model.parameters()])
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*out))


@pytest.mark.parametrize("target", TARGETS)
def test_a_resumed_training_repeats_the_steps(target):
    x = frames(16).view(4, 4, 3, 112, 112).float()
    model = small(target)
    optimizer = make_optimizer(model, CFG)
    for step in range(2):
        update(model, optimizer, x, CFG, step, 10)
    second, state = small(target, seed=5), copy.deepcopy((model.state_dict(), optimizer.state_dict()))
    second.load_state_dict(state[0])
    other = make_optimizer(second, CFG)
    other.load_state_dict(state[1])
    for step in range(2, 4):
        assert torch.equal(torch.stack(update(model, optimizer, x, CFG, step, 10)), torch.stack(update(second, other, x, CFG, step, 10)))
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), second.state_dict().values()))


@pytest.mark.parametrize("target", TARGETS)
def test_measure(target):
    x = frames(12)
    model = calibrate(small(target), [x[:8].view(2, 4, 3, 112, 112)])
    index = window_index([12], [0], 4, 2, stride=1)
    assert index[0].tolist() == [0, 2, 4, 6] and len(index) == 6
    e = measure(model, x, index, 4, "cpu")
    assert e["model"].shape == (6, 1, 33) and set(e) == {"model", "copy", "average", "spread"}
    with torch.no_grad():
        z = model.encode(pixels_in(x[index[0]][None]))[1]
        real = z[0] if target == "latent" else patch_pixels(x[index[0]][None])[0]
        assert e["copy"][0, 0, 0] == pytest.approx(float((real[2] - real[3]).square().mean()), rel=1e-4)
        assert e["average"][0, 0, 0] == pytest.approx(float((real[:3].mean(0) - real[3]).square().mean()), rel=1e-4)
        guess = model.predict(z[:, :3])[0, 2]
        assert e["model"][0, 0, 0] == pytest.approx(float((guess - real[3]).square().mean()), rel=1e-4)
    damaged = measure(model, x, index, 4, "cpu", other=index[::-1].copy())
    assert set(damaged) == {"model", "copy", "average", "reversed", "swapped", "other"}
    assert np.allclose(damaged["model"], e["model"], rtol=1e-4)
    check_causal(model, x, CFG, "cpu")


def test_calibrated_batch_normalisation():
    x = [frames(8, s).view(2, 4, 3, 112, 112) for s in range(3)]
    model = calibrate(small(), x)
    assert not model.training and model.project.net[1].momentum == 0.1 and model.project.net[1].num_batches_tracked == 3
    with torch.no_grad():
        out = [model.project.net[0](model.encode(pixels_in(v))[0].flatten(0, 2)).mean(0) for v in x]
    assert torch.allclose(model.project.net[1].running_mean, torch.stack(out).mean(0), atol=1e-4)


CLIPS, PLACES, DIM = 120, 64, 48


@pytest.fixture(scope="module")
def parts():
    """What the tokens of a simulated model may depend on; the pixels have 100 values per patch, from 20 factors."""
    g = torch.Generator().manual_seed(0)
    clip, place, own = (torch.randn(*s, DIM, generator=g) for s in ((CLIPS, 1), (1, PLACES), (CLIPS, PLACES)))
    pixels = torch.randn(CLIPS, PLACES, 20, generator=g) @ torch.randn(20, 100, generator=g)
    content = pixels @ torch.randn(100, DIM, generator=g)
    return SimpleNamespace(same=clip.expand(-1, PLACES, -1), place=place, own=own, pixels=pixels, content=content / content.std())


def join(first, rest, k):
    return torch.cat([first[..., :k], rest[..., k:]], -1)


@pytest.mark.parametrize("name, tokens, raw, standard, expected", [
    ("same tokens", lambda p: p.same, 0, 0, "stop"),
    ("clip and place", lambda p: p.same + p.place, 0, 0, "stop"),
    ("correlation 0.95", lambda p: .95 ** .5 * p.same + .05 ** .5 * p.own + p.place, .05, .05, "stop"),
    ("correlation 0.8, noise", lambda p: .8 ** .5 * p.same + .2 ** .5 * p.own + p.place, .2, .2, "mark"),
    ("content", lambda p: p.content, 1, 1, "pass"),
    ("few dimensions, same tokens", lambda p: join(p.same + p.place, .001 * p.own, 6), 0, .93, "stop"),
    ("few dimensions, content", lambda p: join(p.content, .001 * p.own, 6), 1, 1, "pass"),
    ("large dimensions with noise", lambda p: join(100 * p.own, p.same + p.place, 1), .99, .04, "stop"),
    ("large dimensions, same tokens", lambda p: join(100 * (p.same + p.place), p.content, 1), 0, .97, "pass"),
], ids=lambda v: v if isinstance(v, str) else "")
def test_simulated_collapses_between_places(parts, name, tokens, raw, standard, expected):
    s = space(tokens(parts), parts.pixels, [f"v{i // 2}" for i in range(CLIPS)])
    assert s["raw"][0] == pytest.approx(raw, abs=.03) and s["standard"][0] == pytest.approx(standard, abs=.03)
    assert s["verdict"] == expected
    assert s["growth"][0] > .1 if "content" in name or name == "large dimensions, same tokens" else abs(s["growth"][0]) < .025


def test_rule_for_the_places():
    clear, weak = [.06, .01, .1], [.04, .01, .1]
    assert [space_verdict(a, b, g) for a, b, g in ((.1, .1, clear), (.1, .1, weak), (.09, .09, clear), (.09, .5, clear), (.5, .09, weak),
                                                   (.09, .5, [.06, -.01, .1]))] == ["pass", "mark", "stop", "pass", "stop", "stop"]


def test_energy_and_rank(parts):
    p, times = parts, torch.randn(CLIPS, 4, PLACES, DIM, generator=torch.Generator().manual_seed(1))
    slow = (p.same + p.own)[:, None].expand(-1, 4, -1, -1)
    assert energy(slow)["time"] == pytest.approx(0, abs=1e-9) and energy(slow)["alive"] > .9
    assert energy(times)["time"] == pytest.approx(.75, abs=.02)
    only_place = p.place[None].expand(CLIPS, 4, -1, -1) + 5 + .01 * times
    assert energy(only_place)["alive"] < ALIVE
    assert effective_rank(p.own) == pytest.approx(DIM, rel=.02)
    assert effective_rank(p.own @ torch.diag((torch.arange(DIM) < 3).float()) + p.place) == pytest.approx(3, rel=.02)


def test_ratio_and_gain():
    b = np.random.default_rng(0).uniform(1, 2, 200)
    assert ratio(.5 * b, b) == pytest.approx([.5] * 3)
    value, low, high = gain(b + .1, b)
    assert value == pytest.approx(.1) and low == pytest.approx(.1) and high == pytest.approx(.1)


def test_probes_read_the_motion():
    g = torch.Generator().manual_seed(0)
    x, clip = torch.randn(3000, 20, generator=g), np.repeat(np.arange(100), 30)
    source = [f"v{c // 2}" for c in clip]
    linear, curved = x[:, 0] + .1 * torch.randn(3000, generator=g), x[:, 0].abs()
    a, b = (probe_errors(x, y, clip, source, "cpu", steps=300) for y in (linear, curved))
    assert len(a["linear"]) == 100 and a["linear"].mean() < .05 and a["mlp"].mean() < .1
    variance = float(curved.var())
    assert b["linear"].mean() > .9 * variance and b["mlp"].mean() < .3 * variance


def test_motion_is_paired_with_the_tokens_of_its_region():
    side = 16
    place = torch.arange(side * side).view(1, 1, -1, 1).expand(2, 2, -1, 1).clone()
    out = region_tokens(place)
    assert out.shape == (2 * 32, 16)
    region = out // side // 4 * 8 + out % side // 2
    assert torch.equal(region, torch.arange(32).repeat(2)[:, None].expand(-1, 16))
    rng = np.random.default_rng(0)
    big = torch.from_numpy(np.repeat(np.repeat(rng.integers(0, 255, (56, 56), np.uint8), 4, 0), 4, 1)).expand(3, -1, -1)
    moved = big.clone()
    moved[:, :56, 28:56] = big.roll(3, -1)[:, :56, 28:56]       # only the first row of regions, second column
    flow = flow_targets(torch.stack([big, moved]), np.array([[0, 1]]))
    assert flow.shape == (1, 32) and flow[0].argmax() == 1 and flow[0, 16:].max() < .05


def test_checks_on_a_small_model():
    lengths = [14] * 10
    clips = [Clip(f"v{i}_0", 14, 11, 13, "", False, f"v{i}") for i in range(10)]
    offset = np.arange(10) * 14
    dev = SimpleNamespace(clips=clips, lengths=np.array(lengths), offset=offset, frames=frames(140),
                          clip_of=lambda index: np.searchsorted(offset, index[:, 0], side="right") - 1)
    checks = Checks(dev, {**CFG, "target": "latent"}, "cpu")
    assert len(checks.index) == 80 and checks.normal.sum() == 50        # frames 6 to 10 of every clip
    assert checks.one[:, -1].tolist() == (offset + 6).tolist()
    assert (dev.clip_of(checks.other) != checks.clip).all()
    batch = [dev.frames[checks.one]]
    untrained = checks.untrained(batch, **SHAPE)
    row = checks.row(calibrate(small(), batch), untrained)
    json.dumps([row, untrained])
    assert len(row["errors"]["model"]) == 10 and set(row["damage"]) == {"reversed", "other", "swapped"}
    assert row["verdict"] == verdict(row)
    assert len(encode_windows(small(), dev.frames, checks.one, 4, "cpu")) == 2


def good():
    fine = {"linear": [.1, .05, .2], "mlp": [.1, .05, .2]}
    return {"copy": [.5, .4, .6], "average": [.8, .7, .9], "z": {"alive": .9}, "space": {"verdict": "pass"},
            "damage": {k: [.1, .05, .2] for k in ("reversed", "other", "swapped")}, "probe": {"z": fine, "h": fine}}


@pytest.mark.parametrize("change, kind, name", [
    ({"copy": [.9, .8, 1.0]}, "stop", "copy"), ({"z": {"alive": .04}}, "stop", "alive"), ({"space": {"verdict": "stop"}}, "stop", "space"),
    ({"space": {"verdict": "mark"}}, "mark", "space"), ({"average": [1.1, .9, 1.2]}, "note", "average"),
    ({"probe": {"z": {"linear": [.1, .05, .2], "mlp": [.1, -.01, .2]}}}, "mark", "probe mlp")])
def test_verdict(change, kind, name):
    empty = {"stop": [], "mark": [], "note": []}
    assert verdict(good()) == empty and verdict(good() | change) == empty | {kind: [name]}


def test_damaged_context_in_the_verdict():
    for k, kind in (("reversed", "stop"), ("other", "stop"), ("swapped", "note")):
        row = good()
        row["damage"][k] = [.1, -.01, .2]
        assert verdict(row) == {"stop": [], "mark": [], "note": []} | {kind: [k]}


def log(stop=(), mark=(), spaces=("pass", "pass"), average=.8):
    points = [{"step": 10 * (i + 1), "space": {"verdict": s}, "average": [average], "verdict": {"stop": list(stop), "mark": list(mark)}}
              for i, s in enumerate(spaces)]
    return {"config": {"steps": 20}, "points": points}


def test_no_auc_before_the_checks():
    logs = {"a": log(), "b": log(mark=["probe mlp"]), "c": log(stop=["copy"], mark=["space"])}
    assert [scratch_checks.state(x) for x in logs.values()] == ["passed", "marked", "stopped"]
    assert scratch_choice.select(logs, []) == (["a"], ["b"]) and scratch_choice.select(logs, ["b"]) == (["a", "b"], [])
    with pytest.raises(ValueError):
        scratch_choice.select(logs, ["c"])
    assert scratch_checks.allowed_steps(log(spaces=("stop", "mark"))) == [20]
    assert scratch_checks.budget(log(average=.8), log(average=.76)) == pytest.approx(.05)
    text = (ROOT / "train_scratch.py").read_text() + (ROOT / "tad/scratch.py").read_text() + (ROOT / "scratch_checks.py").read_text()
    assert "Evaluator" not in text and "auc_onset" not in text


def test_choice_prefers_the_simplest_of_the_tied():
    a, b = ("scratch_latent_low_full", "mean_s1"), ("scratch_latent_high_small", "max_s5")
    noise = np.random.default_rng(0).normal(0, 1, 500)
    assert scratch_choice.choose_trial({a: (60, 60 + noise), b: (61, 61 - noise)}) == (a, b, 2)
    assert scratch_choice.choose_trial({a: (50, 50 + noise), b: (61, 61 - noise)}) == (b, b, 1)
    assert scratch_choice.rank(("scratch_pixel_low_small", "mean_s1")) < scratch_choice.rank(("scratch_pixel_low_full", "mean_s1"))
    assert scratch_choice.rank(("scratch_latent_low_full", "mean_s1")) < scratch_choice.rank(("scratch_latent_low_small", "mean_s1"))


def test_choice_from_saved_runs(tmp_path, monkeypatch, capsys):
    """Made-up clips and errors: the whole script, with a stopped training, a marked one and a stopped training step."""
    rng = np.random.default_rng(0)
    clips = [Clip(f"v{i}_0", 30, 8 + i, 20 + i // 2, "", True, f"v{i}") for i in range(12)]
    monkeypatch.setattr(scratch_choice, "load_split", lambda root, split: clips)
    monkeypatch.setattr(scratch_choice, "split_dev", lambda c: ([], c))
    anomalous = np.concatenate([c.labels[6:] for c in clips])
    strength = {"scratch_latent_high_small": 3, "scratch_latent_high_full": 9, "scratch_pixel_low_small": 1}
    for run in scratch_checks.RUNS:
        folder = tmp_path / "runs" / run
        folder.mkdir(parents=True)
        made = log(stop=["copy"] if run == "scratch_latent_high_full" else [], mark=["space"] if run == "scratch_pixel_high_full" else [],
                   spaces=("stop", "pass"))
        (folder / "log.json").write_text(json.dumps(made | {"config": {"steps": 20, "step": 2}}))
        for step in (10, 20):
            errors = {k: rng.random((len(anomalous), 1, 33)) for k in ("model", "average", "copy", "spread")}
            errors["model"] += strength.get(run, 0) * anomalous[:, None, None] * (1 if step == 20 else 5)
            np.savez(folder / f"errors_step{step:06d}.npz", **errors)
    (tmp_path / "paths.yaml").write_text("annotations: none\n")
    monkeypatch.chdir(tmp_path)
    arguments = ["scratch_choice.py", "--workers", "2", "--bootstrap", "50", "--paths", "paths.yaml", "--out", "out"]
    monkeypatch.setattr("sys.argv", arguments)
    with pytest.raises(SystemExit, match="scratch_pixel_high_full"):
        scratch_choice.main()
    assert not (tmp_path / "out.md").exists()
    monkeypatch.setattr("sys.argv", [*arguments, "--approved", "scratch_pixel_high_full"])
    scratch_choice.main()
    text = (tmp_path / "out.md").read_text()
    assert "| scratch_latent_high_full | stopped | – |" in text and "| scratch_latent_high_small | passed | 20 | 100.0 |" in text
    assert "| latent | scratch_latent_high_small, mean_s1 |" in text
    best = text.split("## Best trials, without a role in the verdict")[1]
    assert best.count("scratch_latent_high_small") == 1 and best.count("scratch_pixel_") == 1


def test_configurations():
    base = load_config(ROOT / "configs/scratch.yaml")
    grid = {r: load_config(ROOT / f"configs/{r}.yaml") for r in scratch_checks.RUNS}
    assert {t: {(c["lr"], c["weight"]) for c in grid.values() if c["target"] == t} for t in TARGETS} == {
        "latent": {(lr, w) for lr in (5e-5, 2.5e-4) for w in (.01, .09)}, "pixel": {(lr, w) for lr in (5e-5, 2.5e-4) for w in (0, .09)}}
    for run, c in grid.items():
        assert run.split("_")[1] == c["target"] and all(c[k] == v for k, v in base.items() if k not in ("target", "lr", "weight"))
        assert c["steps"] // c["eval_every"] == 10
    assert pretraining_steps(base) == 0 and pretraining_steps(base | {"pretrain": .75}) == 15000


def test_list_of_bdd100k():
    clips = bdd100k_clips(ROOT / "configs/bdd100k_final.csv")
    assert len(clips) == len({c.name for c in clips}) == 2400 and clips[0].start == 100
