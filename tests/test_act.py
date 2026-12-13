import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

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
        self.n_action_steps = n_action_steps
        self.config = type("Config", (), {"n_action_steps": n_action_steps})()
        self.calls = 0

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


def test_temporal_ensembler_50_step_warmup_and_rollover() -> None:
    size = 50
    chunks = np.random.default_rng(7).normal(size=(65, size, 7)).astype(np.float32)
    ensembler = TemporalEnsembler(size, 7, coeff=0.01)
    for t, chunk in enumerate(chunks):
        origins = np.arange(max(0, t - size + 1), t + 1)
        expected = np.average(
            chunks[origins, t - origins],
            axis=0,
            weights=np.exp(-0.01 * np.arange(len(origins))),
        )
        np.testing.assert_allclose(ensembler.update(chunk), expected, atol=2e-7)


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
    assert report["open_loop"].get("n_action_steps") == expected[0][1]
    assert ("temporal_ensemble" in report) == (len(expected) == 2)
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
    first = np.array([[0.0, 1.0], [10.0, 11.0]], dtype=np.float32)
    second = np.array([[2.0, 3.0], [12.0, 13.0]], dtype=np.float32)
    policy = act_without_weights("unused", temporal_ensemble=True, ensemble_coeff=0.5)
    policy.policy = _FakeACTPolicy([first, second], n_action_steps=2)
    policy.preprocessor = lambda batch: batch
    policy.postprocessor = lambda action: action
    policy.torch = type("Torch", (), {"inference_mode": staticmethod(nullcontext)})()
    policy.action_space = Box(-100.0, 100.0, (2,))
    policy._model_batch = lambda observation: observation
    policy._postprocess_action = lambda action: action
    policy._ensembler = TemporalEnsembler(2, 2, coeff=0.5)

    np.testing.assert_allclose(policy.act({}), first[0])
    weights = np.exp(-0.5 * np.arange(2))
    expected = (weights[0] * first[1] + weights[1] * second[0]) / weights.sum()
    np.testing.assert_allclose(policy.act({}), expected)
    assert policy.policy.calls == 2


def test_temporal_ensembler_rejects_negative_coeff() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        TemporalEnsembler(chunk_size=2, action_dim=3, coeff=-0.1)
