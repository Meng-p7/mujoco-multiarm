import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium.spaces import Box

from mujoco_multiarm.runners.act import ACTPolicy, TemporalEnsembler
from mujoco_multiarm.runners.policies import load_policy


class _FakeChunk:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class _FakeACTPolicy:
    def __init__(self, chunks: list[np.ndarray], n_action_steps: int) -> None:
        self.chunks = iter(chunks)
        self.config = SimpleNamespace(
            n_action_steps=n_action_steps,
            chunk_size=len(chunks[0]),
            output_features={"action": SimpleNamespace(shape=chunks[0].shape[1:])},
        )
        self.calls = 0

    def reset(self):
        pass

    def predict_action_chunk(self, batch):
        self.calls += 1
        return _FakeChunk(next(self.chunks)[None, ...])


def test_temporal_ensembler_averages_overlapping_chunks() -> None:
    ensembler = TemporalEnsembler(chunk_size=3, action_dim=1, coeff=0.5)
    first = np.array([[0.0], [10.0], [20.0]], dtype=np.float32)
    second = np.array([[2.0], [12.0], [22.0]], dtype=np.float32)

    np.testing.assert_allclose(ensembler.update(first), [0.0])
    weights = np.exp(-0.5 * np.arange(2))
    expected = (weights[0] * 10.0 + weights[1] * 2.0) / weights.sum()
    np.testing.assert_allclose(ensembler.update(second), [expected])


@pytest.mark.parametrize("direction", ["oldest", "newest"])
@pytest.mark.parametrize("window", [None, 15, 1])
def test_temporal_ensembler_50_step_warmup_and_rollover(direction, window) -> None:
    size = 50
    chunks = np.random.default_rng(7).normal(size=(65, size, 7)).astype(np.float32)
    ensembler = TemporalEnsembler(
        size, 7, 0.05, direction=direction, window_size=window
    )
    for t, chunk in enumerate(chunks):
        origins = np.arange(max(0, t - (window or size) + 1), t + 1)
        anchor = origins[0] if direction == "oldest" else t
        expected = np.average(
            chunks[origins, t - origins],
            axis=0,
            weights=np.exp(-0.05 * np.abs(origins - anchor)),
        )
        np.testing.assert_allclose(ensembler.update(chunk), expected, atol=3e-7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_size": 0},
        {"window_size": 4},
        {"direction": "unknown"},
        {"coeff": np.nan},
    ],
)
def test_temporal_ensembler_rejects_invalid_settings(kwargs) -> None:
    with pytest.raises(ValueError):
        TemporalEnsembler(3, 1, **kwargs)


def test_temporal_ensembler_reset_clears_history() -> None:
    ensembler = TemporalEnsembler(chunk_size=2, action_dim=2)
    ensembler.update(np.ones((2, 2), dtype=np.float32))
    ensembler.reset()
    chunk = np.array([[3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    np.testing.assert_allclose(ensembler.update(chunk), [3.0, 4.0])


def test_temporal_ensembler_rejects_invalid_chunk() -> None:
    ensembler = TemporalEnsembler(chunk_size=2, action_dim=3)
    with pytest.raises(ValueError, match="expected chunk shape"):
        ensembler.update(np.zeros((2, 4), dtype=np.float32))


def test_core_runner_import_does_not_import_act_backend() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, mujoco_multiarm.runners; "
            "assert 'torch' not in sys.modules and 'lerobot' not in sys.modules",
        ],
        check=True,
    )


@pytest.fixture
def act_without_weights(monkeypatch):
    monkeypatch.setattr(ACTPolicy, "_load_checkpoint", lambda self: None)
    return ACTPolicy


def test_load_policy_act_checkpoint(tmp_path, act_without_weights) -> None:
    policy = load_policy(f"act:{tmp_path / 'model'}", object())
    assert isinstance(policy, ACTPolicy)
    assert policy.checkpoint == tmp_path / "model"


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], [(False, None), (True, None)]),
        (["--n-action-steps", "15"], [(False, 15), (True, None)]),
        (["--queue-only", "--n-action-steps", "10"], [(False, 10)]),
        (
            "--te-only --ensemble-direction newest --ensemble-window 15 "
            "--ensemble-coeff 0.1".split(),
            [(True, None)],
        ),
    ],
)
def test_compare_act_execution_modes(
    monkeypatch, tmp_path, act_without_weights, flags, expected
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import compare_act

    calls = []

    def evaluate(env_factory, policy_factory, *, episodes, seed_start):
        assert (episodes, seed_start) == (2, 80)
        policy = policy_factory(None)
        calls.append((policy.temporal_ensemble, policy.n_action_steps))
        return {"results": [{} for _ in range(episodes)]}

    output = tmp_path / "report.json"
    monkeypatch.setattr(compare_act, "evaluate", evaluate)
    argv = ["compare_act.py", "--checkpoint", "unused", "--observation-mode", "vision"]
    argv += ["--episodes", "2", "--seed", "80", "--output", str(output), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    compare_act.main()
    report = json.loads(output.read_text())
    assert calls == expected
    assert ("open_loop" in report) == any(not te for te, _ in expected)
    assert ("temporal_ensemble" in report) == any(te for te, _ in expected)
    if "open_loop" in report:
        assert report["open_loop"].get("n_action_steps") == expected[0][1]
    if "--te-only" in flags:
        assert report["ensemble_coeff"] == 0.1
        assert report["temporal_ensemble"]["ensemble_direction"] == "newest"
        assert report["temporal_ensemble"]["ensemble_window"] == 15
    for ensemble, _ in expected:
        mode = "temporal_ensemble" if ensemble else "open_loop"
        assert [r["seed"] for r in report[mode]["results"]] == [80, 81]


@pytest.mark.parametrize(("size", "steps"), [(2, 2), (50, 50), (50, 10)])
def test_act_policy_open_loop_reuses_action_chunk(
    act_without_weights, size, steps
) -> None:
    chunk = np.linspace(0.1, 0.9, size * 7, dtype=np.float32).reshape(size, 7)
    policy = act_without_weights("unused", temporal_ensemble=False)
    policy.policy = _FakeACTPolicy([chunk, -chunk], n_action_steps=steps)
    policy.preprocessor = lambda batch: batch
    policy.postprocessor = lambda action: action
    policy.torch = type("Torch", (), {"inference_mode": staticmethod(nullcontext)})()
    policy.action_space = Box(-1.0, 1.0, (7,))
    policy._model_batch = lambda observation: observation
    policy._postprocess_action = lambda action: action

    for expected in chunk[:steps]:
        np.testing.assert_allclose(policy.act({}), expected)
    assert policy.policy.calls == 1
    np.testing.assert_allclose(policy.act({}), -chunk[0])
    assert policy.policy.calls == 2


def test_act_policy_temporal_ensemble_queries_every_step(act_without_weights) -> None:
    first = np.array([[0.0, 1.0], [10.0, 11.0], [20.0, 21.0]], dtype=np.float32)
    second, third = first + 2, first + 4
    policy = act_without_weights(
        "unused", ensemble_coeff=0.5, ensemble_direction="newest", ensemble_window=2
    )
    policy.policy = _FakeACTPolicy([first, second, third, first], n_action_steps=3)
    policy.preprocessor = lambda batch: batch
    policy.postprocessor = lambda action: action
    policy.torch = type("Torch", (), {"inference_mode": staticmethod(nullcontext)})()
    policy._model_batch = lambda observation: observation
    policy._postprocess_action = lambda action: action
    action_space = Box(-100.0, 100.0, (2,))
    policy.reset(None, action_space)

    np.testing.assert_allclose(policy.act({}), first[0])
    for previous, current in ((first, second), (second, third)):
        expected = np.average(
            [previous[1], current[0]], axis=0, weights=[np.exp(-0.5), 1.0]
        )
        np.testing.assert_allclose(policy.act({}), expected)
    assert policy.policy.calls == 3
    policy.reset(None, action_space)
    np.testing.assert_allclose(policy.act({}), first[0])


def test_temporal_ensembler_rejects_negative_coeff() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        TemporalEnsembler(chunk_size=2, action_dim=3, coeff=-0.1)
