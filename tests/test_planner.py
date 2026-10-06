from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest
import yaml
from arena_planners import goal, weights
from arena_planners.bridge.chunk import check_chunk, chunk_config_from_manifest

import planner

_PLANNER_DIR = pathlib.Path(planner.__file__).parent
_IMAGE = np.zeros((224, 224, 3), dtype=np.uint8)


def _manifest() -> dict:
    with open(_PLANNER_DIR / "planner.yaml") as fh:
        return yaml.safe_load(fh)


def test_goal_in_robot_frame_rotates_by_heading():
    robot = np.array([1.0, 1.0, math.pi / 2])
    encoded = planner.goal_in_robot_frame(robot, {"x": 1.0, "y": 3.0, "theta": math.pi / 2})
    np.testing.assert_allclose(encoded, [20.0, 0.0, 1.0, 0.0], atol=1e-5)


def test_goal_in_robot_frame_left_is_positive_y():
    encoded = planner.goal_in_robot_frame(np.zeros(3), {"x": 0.0, "y": 2.0, "theta": math.pi / 2})
    np.testing.assert_allclose(encoded, [0.0, 20.0, 0.0, 1.0], atol=1e-5)


def test_goal_in_robot_frame_clips_to_30m():
    encoded = planner.goal_in_robot_frame(np.zeros(3), {"x": 30.0, "y": 40.0, "theta": 0.0})
    np.testing.assert_allclose(encoded[:2], [180.0, 240.0], atol=1e-3)


def test_goal_yaw_is_relative_to_robot_heading():
    encoded = planner.goal_in_robot_frame(np.array([0.0, 0.0, math.pi / 2]), {"x": 0.0, "y": 0.0, "theta": math.pi})
    np.testing.assert_allclose(encoded, [0.0, 0.0, 0.0, 1.0], atol=1e-5)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  Go to the Red chair. ", "go to the red chair"),
        ("move toward blue trash bin", "move toward blue trash bin"),
        ("Where is the door?", "where is the door"),
        (" . ", ""),
        ("", ""),
    ],
)
def test_instruction_is_normalized_like_training_prompts(text: str, expected: str):
    assert planner.normalize_instruction(text) == expected


def test_prompt_with_instruction():
    text = planner.prompt("move toward blue trash bin", "ab")
    assert text == "In: What action should the robot take to move toward blue trash bin?\nOut: ab</s>"


def test_prompt_without_instruction():
    assert planner.prompt("", "ab") == "In: No language instruction\nOut: ab</s>"


def test_chunk_scales_waypoint_units_to_meters():
    actions = np.zeros((8, 4), dtype=np.float32)
    actions[:, 0] = np.arange(1, 9) * 1.5
    actions[:, 1] = -np.arange(1, 9) * 0.5
    actions[:, 2] = 1.0
    chunk = planner.to_chunk(actions)
    assert len(chunk) == 8
    assert all(len(point) == 2 for point in chunk)
    np.testing.assert_allclose(chunk[0], [0.15, -0.05])
    np.testing.assert_allclose(chunk[-1], [1.2, -0.4])
    assert check_chunk("waypoints", chunk) == chunk


@pytest.mark.parametrize(
    ("state", "modality_id"),
    [
        ({"goal_pose": {"x": 1.0, "y": 0.0, "theta": 0.0}}, 4),
        ({"goal_pose": {"x": 1.0, "y": 0.0, "theta": 0.0}, "instruction": "  "}, 4),
        ({"instruction": "go to the door"}, 7),
        ({"goal_pose": {"x": 1.0, "y": 0.0, "theta": 0.0}, "instruction": "go to the door"}, 8),
        ({"instruction": ""}, None),
        (None, None),
    ],
)
def test_modality_follows_revealed_inputs(state: dict | None, modality_id: int | None):
    episode_goal = planner.Goal()
    episode_goal.reset(state)
    assert episode_goal.modality_id() == modality_id


def test_query_holds_still_without_goal():
    episode_goal = planner.Goal()
    episode_goal.reset(None)
    assert episode_goal.query({"camera": _IMAGE, "robot_pose": np.zeros(3)}) is None


def test_query_holds_still_without_camera():
    episode_goal = planner.Goal()
    episode_goal.reset({"instruction": "go to the door"})
    assert episode_goal.query({"robot_pose": np.zeros(3)}) is None
    assert episode_goal.query({"camera": np.zeros((0,), dtype=np.uint8), "robot_pose": np.zeros(3)}) is None


def test_query_pose_goal_needs_robot_pose():
    episode_goal = planner.Goal()
    episode_goal.reset({"goal_pose": {"x": 1.0, "y": 0.0, "theta": 0.0}})
    assert episode_goal.query({"camera": _IMAGE, "robot_pose": None}) is None


def test_query_pose_goal_is_encoded_in_robot_frame():
    episode_goal = planner.Goal()
    target = {"x": 3.0, "y": 1.0, "theta": 0.5}
    robot = np.array([1.0, 2.0, 0.3])
    episode_goal.reset({"goal_pose": target, "instruction": "Go to the door."})
    query = episode_goal.query({"camera": _IMAGE, "robot_pose": robot})
    assert query is not None
    assert query.modality_id == 8
    assert query.instruction == "go to the door"
    np.testing.assert_allclose(query.goal_pose, planner.goal_in_robot_frame(robot, target))


def test_query_instruction_only_runs_without_robot_pose():
    episode_goal = planner.Goal()
    episode_goal.reset({"instruction": "go to the door"})
    query = episode_goal.query({"camera": _IMAGE, "robot_pose": None})
    assert query is not None
    assert query.modality_id == 7
    np.testing.assert_array_equal(query.goal_pose, np.zeros(4, dtype=np.float32))


def test_query_drops_alpha_channel():
    episode_goal = planner.Goal()
    episode_goal.reset({"instruction": "go to the door"})
    rgba = np.full((224, 224, 4), 7, dtype=np.uint8)
    query = episode_goal.query({"camera": rgba, "robot_pose": None})
    assert query is not None
    assert query.image.shape == (224, 224, 3)
    assert query.image.dtype == np.uint8


def test_manifest_is_a_chunked_vla():
    manifest = _manifest()
    assert manifest["action_type"] == "waypoints"
    assert goal.declared(manifest) == frozenset({"pose", "instruction"})
    config = chunk_config_from_manifest(manifest)
    assert config.execute_s == pytest.approx(1.0 / manifest["rate_hz"], abs=1e-3)
    assert manifest["observations"]["datasources"]["camera"]["params"]["output_size"] == [224, 224]


def test_weights_manifest_reproduces_upstream_layout():
    entries = weights.read(_PLANNER_DIR)
    names = {pathlib.PurePosixPath(entry.dest).name for entry in entries}
    assert {f"model-0000{i}-of-00004.safetensors" for i in range(1, 5)} <= names
    assert {"action_head--120000_checkpoint.pt", "proprio_projector--120000_checkpoint.pt", "config.json"} <= names
    assert all(
        pathlib.PurePosixPath(entry.dest).parent == pathlib.PurePosixPath("model/omnivla-original") for entry in entries
    )
    assert {entry.revision for entry in entries} == {"e36a84d4923c041149d441f93f3bdb7092bb5f07"}
