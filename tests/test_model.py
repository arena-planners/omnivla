from __future__ import annotations

import pathlib
import time

import numpy as np
import pytest
import torch
import yaml
from arena_planners.sdk import Step
from PIL import Image

import planner

_DIR = pathlib.Path(planner.__file__).parent
_DATA = pathlib.Path(__file__).parent / "data"
_INSTRUCTION = "move toward blue trash bin"
_UPSTREAM_IMAGE_GOAL = np.array(
    [[1.4, 0.0], [2.55, 0.1], [3.75, 0.3], [4.95, 0.6], [6.05, 0.85], [7.05, 1.25], [8.0, 1.6], [8.6, 2.15]]
)


def _missing_weights() -> list[str]:
    with open(_DIR / "weights.yaml") as fh:
        dests = [entry["dest"] for entry in yaml.safe_load(fh)["files"]]
    return [dest for dest in dests if not (_DIR / dest).is_file()]


def _camera() -> np.ndarray:
    return np.asarray(Image.open(_DATA / "current_img.jpg").convert("RGB"))


@pytest.fixture(scope="module")
def omnivla() -> planner.OmniVla:
    missing = _missing_weights()
    if missing:
        pytest.skip(f"weights {missing[:2]}... missing, run `arena feature planners add omnivla`")
    if not torch.cuda.is_available():
        pytest.skip("the 7.5B model needs a CUDA device")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    planner.on_init({"device": "cuda"})
    print(
        f"\nomnivla load {time.perf_counter() - start:.1f} s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB allocated"
    )
    assert planner._planner is not None
    return planner._planner


def _timed_step(features: dict) -> Step:
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = planner.step(features)
    torch.cuda.synchronize()
    print(f"step {1000 * (time.perf_counter() - start):.0f} ms")
    return result


def _chunk(result: Step) -> np.ndarray:
    assert isinstance(result, Step)
    assert not result.action and not result.command and not result.signal
    chunk = np.asarray(result.chunk)
    assert chunk.shape == (8, 2)
    assert np.isfinite(chunk).all()
    return chunk


def _plausible(chunk: np.ndarray) -> None:
    steps = np.linalg.norm(np.diff(np.vstack([np.zeros(2), chunk]), axis=0), axis=1)
    assert chunk[-1, 0] > 0.2
    assert steps.max() < 0.5


def test_instruction_and_pose_goal_on_upstream_sample(omnivla: planner.OmniVla):
    planner.on_reset("ep0", {"instruction": _INSTRUCTION, "goal_pose": {"x": 5.0, "y": 3.0, "theta": 0.0}})
    assert omnivla.goal.modality_id() == 8
    features = {"camera": _camera(), "robot_pose": np.zeros(3)}
    chunk = _chunk(_timed_step(features))
    np.set_printoptions(precision=3, suppress=True)
    print(f"language+pose chunk (m):\n{chunk}")
    _plausible(chunk)
    latencies = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        planner.step(features)
        torch.cuda.synchronize()
        latencies.append(1000 * (time.perf_counter() - start))
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"steady step {np.mean(latencies):.0f} ms (min {min(latencies):.0f}), peak {peak:.2f} GiB")


@pytest.mark.parametrize(("side", "goal_y"), [("left", 3.0), ("right", -3.0)])
def test_pose_goal_side_decides_turn(omnivla: planner.OmniVla, side: str, goal_y: float):
    planner.on_reset("ep1", {"goal_pose": {"x": 5.0, "y": goal_y, "theta": 0.0}})
    assert omnivla.goal.modality_id() == 4
    chunk = _chunk(_timed_step({"camera": _camera(), "robot_pose": np.zeros(3)}))
    print(f"pose {side} chunk (m):\n{chunk}")
    _plausible(chunk)
    assert np.sign(chunk[-1, 1]) == np.sign(goal_y)


def test_instruction_only_drives_without_robot_pose(omnivla: planner.OmniVla):
    planner.on_reset("ep2", {"instruction": _INSTRUCTION})
    assert omnivla.goal.modality_id() == 7
    chunk = _chunk(_timed_step({"camera": _camera(), "robot_pose": None}))
    print(f"language chunk (m):\n{chunk}")
    _plausible(chunk)


def test_same_observation_gives_same_chunk(omnivla: planner.OmniVla):
    planner.on_reset("ep3", {"instruction": _INSTRUCTION})
    features = {"camera": _camera(), "robot_pose": None}
    np.testing.assert_array_equal(_chunk(planner.step(features)), _chunk(planner.step(features)))


def test_no_goal_holds_still(omnivla: planner.OmniVla):
    planner.on_reset("ep4", None)
    assert planner.step({"camera": _camera(), "robot_pose": np.zeros(3)}) == Step()


def test_image_goal_reproduces_upstream_sample(omnivla: planner.OmniVla):
    current = Image.open(_DATA / "current_img.jpg").convert("RGB")
    goal_image = Image.open(_DATA / "goal_img.jpg").convert("RGB")
    batch = omnivla.encoder.batch(current, "", np.zeros(4, dtype=np.float32), goal_image)
    actions = omnivla.policy.predict(batch, 6)
    print(f"image-goal trajectory (waypoint units):\n{actions}")
    np.testing.assert_allclose(actions[:, :2], _UPSTREAM_IMAGE_GOAL, atol=0.6)
