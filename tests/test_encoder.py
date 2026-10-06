from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch
from PIL import Image

import planner
from omnivla_model.constants import IGNORE_INDEX

_DATA = pathlib.Path(__file__).parent / "data"
_FILES = ("tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "preprocessor_config.json")
_ZERO_ACTION_ID = 32000 - 128


@pytest.fixture(scope="module")
def encoder() -> planner.Encoder:
    missing = [name for name in _FILES if not (planner.MODEL_DIR / name).is_file()]
    if missing:
        pytest.skip(
            f"tokenizer files {missing} missing in {planner.MODEL_DIR}, run `arena feature planners add omnivla`"
        )
    return planner.Encoder(*planner.load_processors(planner.MODEL_DIR))


@pytest.mark.parametrize("instruction", ["move toward blue trash bin", ""])
def test_prompt_ends_in_32_zero_action_tokens_and_eos(encoder: planner.Encoder, instruction: str):
    input_ids, labels = encoder.tokens(instruction)
    ids = input_ids[0].tolist()
    assert ids[0] == encoder.tokenizer.bos_token_id
    assert ids[-1] == encoder.tokenizer.eos_token_id
    assert ids[-33:-1] == [_ZERO_ACTION_ID] * 32
    kept = (labels[0] != IGNORE_INDEX).nonzero().flatten().tolist()
    assert kept == list(range(len(ids) - 33, len(ids)))
    assert int(planner.action_mask(labels).sum()) == 32


def test_prompt_text_reaches_the_tokenizer(encoder: planner.Encoder):
    input_ids, _ = encoder.tokens("move toward blue trash bin")
    text = encoder.tokenizer.decode(input_ids[0, 1:-33])
    assert text == "In: What action should the robot take to move toward blue trash bin?\nOut: "


def test_pixels_stack_dinov2_and_siglip_for_current_and_goal(encoder: planner.Encoder):
    image = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
    pixels = encoder.pixels(image)
    assert pixels.shape == (1, 12, 224, 224)
    value = 128 / 255
    np.testing.assert_allclose(pixels[0, 0].mean().item(), (value - 0.484375) / 0.228515625, atol=1e-4)
    np.testing.assert_allclose(pixels[0, 3].mean().item(), (value - 0.5) / 0.5, atol=1e-4)
    torch.testing.assert_close(pixels[:, :6], pixels[:, 6:])


def test_goal_image_fills_the_second_slot(encoder: planner.Encoder):
    current = Image.open(_DATA / "current_img.jpg").convert("RGB")
    goal_image = Image.open(_DATA / "goal_img.jpg").convert("RGB")
    pixels = encoder.pixels(current, goal_image)
    torch.testing.assert_close(pixels[:, :6], encoder.pixels(current)[:, :6])
    assert not torch.equal(pixels[:, 6:], pixels[:, :6])


def test_camera_frames_are_resized_to_224(encoder: planner.Encoder):
    image = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
    assert encoder.pixels(image).shape == (1, 12, 224, 224)


def test_batch_holds_one_unpadded_sample(encoder: planner.Encoder):
    image = Image.open(_DATA / "current_img.jpg").convert("RGB")
    goal_pose = np.array([50.0, 30.0, 1.0, 0.0], dtype=np.float32)
    batch = encoder.batch(image, "move toward blue trash bin", goal_pose)
    assert batch["attention_mask"].all()
    assert batch["input_ids"].shape == batch["labels"].shape
    assert batch["goal_pose"].shape == (1, 4)
    assert batch["goal_pose"].dtype == torch.float32
    torch.testing.assert_close(batch["goal_pose"][0], torch.from_numpy(goal_pose))
