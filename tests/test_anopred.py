from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

from tad.config import load_config
from tad.data.color import ColorBank
from tad.data.dota import Clip
from tad.data.windows import sliding_index, training_index
from tad.eval.metrics import Evaluator
from tad.models.anopred import (CopyLast, Discriminator, Flow, Generator, discriminator_loss, generator_losses,
                                gradient_loss, squared_error)
from tad.reconstruction import MAIN, VARIANTS, causal_errors, clip_scores, window_errors
from train_prediction import Trainer, clip_errors

CLIPS = [Clip("a_000001", 40, 25, 35, "turning", True, "a"), Clip("b_000001", 30, 4, 20, "turning", True, "b"),
         Clip("c_000001", 45, 0, 20, "turning", True, "c"), Clip("d_000001", 33, 12, 30, "turning", True, "d")]
WEIGHTS = "checkpoints/raft_large_C_T_V2-1bb1363a.pth"
CFG = {"seed": 0, "frames": 5, "lr": 1e-3, "lr_discriminator": 1e-4, "w_intensity": 1, "w_gradient": 1, "w_flow": 0,
       "w_adversarial": 0.05}


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    """Red is 60 * clip + frame number, so that every frame can be recognised; green is 7 and blue 200."""
    root = tmp_path_factory.mktemp("frames")
    for i, c in enumerate(CLIPS):
        (root / c.name / "images").mkdir(parents=True)
        for t in range(c.num_frames + 3):  # some clips have images after the last annotated frame
            bgr = np.full((32, 56, 3), (200, 7, 60 * i + t), np.uint8)
            cv2.imwrite(str(root / c.name / "images" / f"{t:06d}.png"), bgr)
    return root


@pytest.mark.parametrize("length", [5, 10])
def test_training_windows_hold_no_frame_from_the_anomaly_on(frames, length):
    bank = ColorBank(CLIPS, frames, 16, normal_only=True, workers=2)
    index = training_index(bank, length, [1])
    x = ((bank.batch(index) + 1) * 127.5).round().long()
    assert x.shape[1:] == (length, 3, 16, 16) and (x == x[..., :1, :1]).all()
    assert (x[:, :, 1] == 7).all() and (x[:, :, 2] == 200).all()              # RGB
    clip, t = x[:, :, 0, 0, 0] // 60, x[:, :, 0, 0, 0] % 60
    assert (clip == clip[:, :1]).all() and np.array_equal(clip[:, 0], bank.clip_of(index).astype(int)
                                                          + (bank.clip_of(index) >= 2))  # clip c has no normal frame
    assert (t < torch.tensor([c.start for c in CLIPS])[clip]).all()
    assert (t[:, 1:] - t[:, :-1] == 1).all()
    assert len(bank.frames) == sum(c.start for c in CLIPS)                    # the others are not even in memory
    assert len(x) == sum(max(c.start - length + 1, 0) for c in CLIPS)


def test_generator():
    for frames in (5, 10):
        model = Generator(frames)
        y = model(torch.rand(2, frames - 1, 3, 64, 64) * 2 - 1)
        assert y.shape == (2, 3, 64, 64) and y.abs().max() <= 1
    # 7.7M parameters in Xen (2025, Tab. 7)
    assert sum(p.numel() for p in Generator(5).parameters()) == 7_704_195


@pytest.mark.parametrize("length", [5, 10])
def test_a_later_frame_does_not_change_the_score(frames, length):
    torch.manual_seed(0)
    bank, t = ColorBank(CLIPS[:1], frames, 64, normal_only=False, workers=1), 20
    bank.frames = torch.randint(0, 256, bank.frames.shape, dtype=torch.uint8)
    index, _ = sliding_index(bank, length)
    for model in (Generator(length), CopyLast()):
        def scores():
            e = causal_errors(index, window_errors(model, bank, index, squared_error))
            return {v: clip_scores(bank, e, v)[CLIPS[0].name] for v in VARIANTS}
        before, original = scores(), bank.frames[t + 1].clone()
        bank.frames[t + 1] = 255 - original
        after = scores()
        bank.frames[t + 1] = original
        for v in VARIANTS:
            assert np.isnan(before[v][:length - 1]).all() and np.isfinite(before[v][length - 1:]).all()
            assert np.array_equal(before[v][:t + 1], after[v][:t + 1], equal_nan=True)
            assert not np.isclose(before[v][t + 1], after[v][t + 1], rtol=1e-4)


def test_the_predicted_frame_is_not_an_input():
    x = torch.rand(1, 5, 3, 32, 32) * 2 - 1
    seen = []

    def model(inputs):
        seen.append(inputs)
        return inputs[:, -1]
    squared_error(model, x)
    assert torch.equal(seen[0], x[:, :4])


def test_error_of_the_copied_frame(frames):
    bank = ColorBank(CLIPS, frames, 16, normal_only=False, workers=2)
    index, normal = sliding_index(bank, 5)
    e = window_errors(CopyLast(), bank, index, squared_error)
    # red grows by 1 of 255 levels per frame, the other two colours do not change
    assert np.allclose(e, (1 / 255) ** 2 / 3, rtol=1e-3)
    assert len(clip_errors(bank, index[normal], e[normal])) == 2              # clips with 5 normal frames


def test_psnr_only_changes_the_scale():
    s = [np.random.default_rng(i).random(50) for i in range(4)]
    y = [(np.arange(50) >= 10 + 5 * i) & (np.arange(50) < 35) for i in range(4)]
    a, b = Evaluator(s, y)(), Evaluator([10 * np.log10(x) for x in s], y)()
    assert a["auc"] == b["auc"] and a["auc_onset"] == b["auc_onset"] and a["auc_minmax"] != b["auc_minmax"]


def test_losses():
    torch.manual_seed(0)
    x = torch.rand(2, 5, 3, 64, 64) * 2 - 1
    terms = generator_losses(x[:, -1], x, CFG, disc=Discriminator())
    assert set(terms) == {"intensity", "gradient", "adversarial"}
    assert terms["intensity"] == 0 and terms["gradient"] == 0 and 0 < terms["adversarial"] < 0.5
    assert gradient_loss(x[:, 0] + 0.1, x[:, 0]) < 1e-6                       # only the edges matter
    a, b = torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 4, 4)
    b[..., 2:] = 1                                                            # one vertical edge
    assert torch.isclose(gradient_loss(a, b), torch.tensor(1 / 3))
    disc, output = Discriminator(), x[:, 0].clone().requires_grad_()
    discriminator_loss(disc, output, x[:, -1]).backward()
    assert output.grad is None                                                # does not train the generator


@pytest.mark.skipif(not Path(WEIGHTS).exists(), reason="the RAFT weights are not available")
def test_flow():
    torch.manual_seed(0)
    image = torch.nn.functional.interpolate(torch.rand(1, 3, 20, 20), size=(256, 256), mode="bicubic").clamp(0, 1) * 2 - 1
    moved = image.roll((3, 4), (2, 3))                                        # 3 pixels down, 4 to the right
    flow = Flow(WEIGHTS)
    with torch.no_grad():
        f = flow(image, moved)[0, :, 64:-64, 64:-64].median(-1)[0].median(-1)[0]
    assert torch.allclose(f, torch.tensor([4 * 512 / 256, 3 * 384 / 256]), atol=0.3)
    # the loss must reach the prediction, but not the flow network
    x = torch.stack([image[0]] * 4 + [moved[0]])[None]
    output = image.clone().requires_grad_()
    generator_losses(output, x, CFG | {"w_flow": 2, "w_adversarial": 0}, flow)["flow"].backward()
    assert output.grad.abs().sum() > 0 and all(p.grad is None for p in flow.parameters())


def test_an_interrupted_training_gives_the_same_weights(tmp_path):
    rng = torch.Generator().manual_seed(0)
    batches = [torch.rand(2, 5, 3, 32, 32, generator=rng) * 2 - 1 for _ in range(6)]
    whole, first = Trainer(CFG, "cpu"), Trainer(CFG, "cpu")
    for x in batches:
        whole.step(x)
    for x in batches[:3]:
        first.step(x)
    torch.save(first.state(), tmp_path / "last.pt")
    second = Trainer(CFG | {"seed": 1}, "cpu")
    second.load(torch.load(tmp_path / "last.pt", weights_only=True))
    for x in batches[3:]:
        second.step(x)
    for a, b in ((whole.model, second.model), (whole.disc, second.disc)):
        assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_configurations():
    base, convae = load_config("configs/anopred.yaml"), load_config("configs/convae.yaml")
    assert base["steps"] * base["batch"] == convae["steps"] * convae["batch"]
    assert base["steps"] // base["eval_every"] == convae["steps"] // convae["eval_every"]
    for name, changed in {"pilot": {"steps", "eval_every"}, "int": {"w_gradient", "w_flow"}, "full": {"w_adversarial"},
                          "t10": {"frames"}}.items():
        cfg = load_config(f"configs/anopred_{name}.yaml")
        assert cfg["w_flow"] == (0 if name == "int" else 0.01)
        assert {k for k in base if base[k] != cfg[k]} == changed
    assert load_config("configs/anopred_t10.yaml")["frames"] == convae["frames"]


def test_the_final_model_differs_between_seeds_only_by_the_seed():
    final = yaml.safe_load(Path("configs/final_anopred.yaml").read_text())
    base, check = load_config(final["config"]), final["literature_check"]
    assert final["score"] == MAIN and final["frames_without_score"] == base["frames"] - 1
    assert base["w_gradient"] == base["w_flow"] == base["w_adversarial"] == 0  # the reason for its name
    for step in (final["step"], final["also_report"]["step"], check["step"]):
        assert step % base["eval_every"] == 0 and step <= base["steps"]
    for seed, run in final["seeds"].items():
        assert load_config(run["config"]) == base | {"seed": seed}
        assert run["weights"] == f"runs/{Path(run['config']).stem}/step{final['step']:06d}.pt"
    assert load_config(check["config"])["seed"] == check["seed"] and load_config(check["config"])["w_adversarial"] > 0
