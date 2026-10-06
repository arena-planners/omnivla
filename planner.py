"""OmniVLA wrapper for the arena_planners bridge."""

from __future__ import annotations

import dataclasses
import logging
import math
import pathlib

import numpy as np
import torch
from arena_planners.sdk import Step, load_manifest, main_loop
from PIL import Image
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from omnivla_model.action_heads import L1RegressionActionHead_idcat
from omnivla_model.action_tokenizer import ActionTokenizer
from omnivla_model.base_prompter import PurePromptBuilder
from omnivla_model.constants import ACTION_DIM, IGNORE_INDEX, NUM_ACTIONS_CHUNK, POSE_DIM
from omnivla_model.modeling_prismatic import OpenVLAForActionPrediction_MMNv1
from omnivla_model.processing_prismatic import PrismaticImageProcessor
from omnivla_model.projectors import ProprioProjector
from omnivla_model.train_utils import get_current_action_mask, get_next_actions_mask

_DIR = pathlib.Path(__file__).parent
MODEL_DIR = _DIR / "model" / "omnivla-original"
_CHECKPOINT_STEP = 120000
_FETCH_HINT = "run `arena feature planners add omnivla` (or `python -m arena_planners fetch omnivla`)"

_WAYPOINT_SPACING = 0.1
_GOAL_CLIP_M = 30.0
_NUM_IMAGES = 2
_NO_INSTRUCTION = "No language instruction"

MODALITY_IDS: dict[tuple[bool, bool], int] = {(True, False): 4, (False, True): 7, (True, True): 8}

_log = logging.getLogger("omnivla")


def goal_in_robot_frame(robot: np.ndarray, goal: dict) -> np.ndarray:
    """Model goal input `[fwd, left, cos dyaw, sin dyaw]`, positions in waypoint units, clipped to 30 m."""
    rx, ry, rtheta = (float(v) for v in robot[:3])
    dx, dy = goal["x"] - rx, goal["y"] - ry
    fwd = dx * math.cos(rtheta) + dy * math.sin(rtheta)
    left = -dx * math.sin(rtheta) + dy * math.cos(rtheta)
    radius = math.hypot(fwd, left)
    if radius > _GOAL_CLIP_M:
        fwd, left = fwd * _GOAL_CLIP_M / radius, left * _GOAL_CLIP_M / radius
    dyaw = goal["theta"] - rtheta
    scaled = (fwd / _WAYPOINT_SPACING, left / _WAYPOINT_SPACING, math.cos(dyaw), math.sin(dyaw))
    return np.array(scaled, dtype=np.float32)


def normalize_instruction(text: str) -> str:
    """Instruction phrased like upstream's training prompts: trimmed, lowercase, without closing punctuation."""
    return text.strip().rstrip(".!?").strip().lower()


def prompt(instruction: str, actions_text: str) -> str:
    """Upstream's PurePromptBuilder prompt, `actions_text` standing in for the response."""
    question = f"What action should the robot take to {instruction}?" if instruction else _NO_INSTRUCTION
    builder = PurePromptBuilder("openvla")
    builder.add_turn("human", question)
    builder.add_turn("gpt", actions_text)
    return builder.get_prompt()


def to_chunk(actions: np.ndarray) -> list[list[float]]:
    """Waypoints `[x, y]` in meters (x forward, y left) from the model's `(8, 4)` output in waypoint units."""
    return (np.asarray(actions, dtype=np.float64)[:, :2] * _WAYPOINT_SPACING).tolist()


def load_processors(model_dir: pathlib.Path) -> tuple[PreTrainedTokenizerBase, PrismaticImageProcessor]:
    if not (model_dir / "tokenizer_config.json").is_file():
        raise FileNotFoundError(f"omnivla tokenizer missing at {model_dir}, {_FETCH_HINT}")
    return AutoTokenizer.from_pretrained(model_dir), PrismaticImageProcessor.from_pretrained(model_dir)


@dataclasses.dataclass(frozen=True)
class Query:
    """One model call: goal-mask id, goal-pose input, normalized instruction and the RGB frame."""

    modality_id: int
    goal_pose: np.ndarray
    instruction: str
    image: np.ndarray


class Goal:
    """The goal inputs an episode revealed, turned into a `Query` per observation."""

    def __init__(self) -> None:
        self.reset(None)

    def reset(self, initial_state: dict | None) -> None:
        state = initial_state or {}
        self.pose: dict | None = state.get("goal_pose")
        self.instruction = normalize_instruction(str(state.get("instruction", "")))

    def modality_id(self) -> int | None:
        """Model goal-mask id for the revealed inputs, None when the episode revealed neither."""
        return MODALITY_IDS.get((self.pose is not None, bool(self.instruction)))

    def query(self, features: dict) -> Query | None:
        """Model inputs for `features`, None when the robot should hold still."""
        modality_id = self.modality_id()
        image = features.get("camera")
        robot_pose = features.get("robot_pose")
        if modality_id is None or image is None or np.asarray(image).ndim != 3:
            return None
        goal_pose = np.zeros(POSE_DIM, dtype=np.float32)
        if self.pose is not None:
            if robot_pose is None:
                return None
            goal_pose = goal_in_robot_frame(np.asarray(robot_pose), self.pose)
        rgb = np.ascontiguousarray(np.asarray(image)[..., :3], dtype=np.uint8)
        return Query(modality_id, goal_pose, self.instruction, rgb)


class Encoder:
    """Upstream's `transform_datatype` and `collator_custom` for a batch of one, fixed zero actions as placeholders."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, image_processor: PrismaticImageProcessor) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        action_tokenizer = ActionTokenizer(tokenizer)
        zeros = np.zeros((NUM_ACTIONS_CHUNK, ACTION_DIM))
        self.actions_text = action_tokenizer(zeros[0]) + "".join(action_tokenizer(zeros[1:]))
        self._tokens: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def tokens(self, instruction: str) -> tuple[torch.Tensor, torch.Tensor]:
        """`input_ids` and `labels` `(1, L)`, labels ignoring everything but the action tokens and `</s>`."""
        if instruction not in self._tokens:
            text = prompt(instruction, self.actions_text)
            input_ids = torch.tensor(self.tokenizer(text, add_special_tokens=True).input_ids).unsqueeze(0)
            labels = input_ids.clone()
            labels[:, : -(len(self.actions_text) + 1)] = IGNORE_INDEX
            found = int(action_mask(labels).sum())
            if found != NUM_ACTIONS_CHUNK * ACTION_DIM:
                raise ValueError(
                    f"omnivla: prompt holds {found} action tokens, expected {NUM_ACTIONS_CHUNK * ACTION_DIM}"
                )
            self._tokens[instruction] = (input_ids, labels)
        return self._tokens[instruction]

    def pixels(self, image: Image.Image, goal_image: Image.Image | None = None) -> torch.Tensor:
        """Current and goal frame, each DINOv2- and SigLIP-normalized, stacked to `(1, 12, 224, 224)`."""
        goal = image if goal_image is None else goal_image
        transform = self.image_processor.apply_transform
        return torch.cat((transform(image), transform(goal)), dim=0).unsqueeze(0)

    def batch(
        self, image: Image.Image, instruction: str, goal_pose: np.ndarray, goal_image: Image.Image | None = None
    ) -> dict[str, torch.Tensor]:
        input_ids, labels = self.tokens(instruction)
        return {
            "input_ids": input_ids,
            "attention_mask": input_ids.ne(self.tokenizer.pad_token_id),
            "labels": labels,
            "pixel_values": self.pixels(image, goal_image),
            "goal_pose": torch.from_numpy(np.asarray(goal_pose, dtype=np.float32)).unsqueeze(0),
        }


def action_mask(labels: torch.Tensor) -> torch.Tensor:
    """Action-token positions of `labels[:, 1:]`, the text part of the multimodal sequence."""
    shifted = labels[:, 1:]
    return get_current_action_mask(shifted) | get_next_actions_mask(shifted)


def _state_dict(path: pathlib.Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"omnivla checkpoint missing at {path}, {_FETCH_HINT}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {k.removeprefix("module."): v for k, v in state.items()}


class Policy:
    """OmniVLA's VLA backbone, goal-pose projector and L1 regression action head."""

    def __init__(self, model_dir: pathlib.Path, device: torch.device) -> None:
        if not (model_dir / "config.json").is_file():
            raise FileNotFoundError(f"omnivla weights missing at {model_dir}, {_FETCH_HINT}")
        self.device = device
        self.vla = OpenVLAForActionPrediction_MMNv1.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="sdpa"
        )
        self.vla.vision_backbone.set_num_images_in_input(_NUM_IMAGES)
        self.vla.to(dtype=torch.bfloat16, device=device).eval()
        llm_dim = self.vla.llm_dim

        self.pose_projector = ProprioProjector(llm_dim=llm_dim, proprio_dim=POSE_DIM)
        self.pose_projector.load_state_dict(
            _state_dict(model_dir / f"proprio_projector--{_CHECKPOINT_STEP}_checkpoint.pt")
        )
        self.pose_projector.to(device).eval()

        self.action_head = L1RegressionActionHead_idcat(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=ACTION_DIM)
        self.action_head.load_state_dict(_state_dict(model_dir / f"action_head--{_CHECKPOINT_STEP}_checkpoint.pt"))
        self.action_head.to(torch.bfloat16).to(device).eval()

        self.num_patches = self.vla.vision_backbone.get_num_patches() * _NUM_IMAGES + 1

    @torch.inference_mode()
    def predict(self, batch: dict[str, torch.Tensor], modality_id: int) -> np.ndarray:
        """Trajectory `(8, 4)` of cumulative `[x, y, cos, sin]` in waypoint units (x forward, y left)."""
        device = self.device
        modality = torch.tensor([modality_id], dtype=torch.bfloat16, device=device)
        labels = batch["labels"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            output = self.vla(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                pixel_values=batch["pixel_values"].to(device, torch.bfloat16),
                modality_id=modality,
                labels=labels,
                output_hidden_states=True,
                proprio=batch["goal_pose"].to(device, torch.bfloat16),
                proprio_projector=self.pose_projector,
                noisy_actions=None,
                noisy_action_projector=None,
                diffusion_timestep_embeddings=None,
                use_film=False,
            )
        text_hidden = output.hidden_states[-1][:, self.num_patches : -1]
        batch_size = labels.shape[0]
        actions_hidden = text_hidden[action_mask(labels)].reshape(batch_size, NUM_ACTIONS_CHUNK * ACTION_DIM, -1)
        actions = self.action_head.predict_action(actions_hidden.to(torch.bfloat16), modality)
        return actions[0].float().cpu().numpy()


class OmniVla:
    def __init__(self, policy: Policy, encoder: Encoder) -> None:
        self.policy = policy
        self.encoder = encoder
        self.goal = Goal()

    def reset(self, initial_state: dict | None) -> None:
        self.goal.reset(initial_state)

    def step(self, features: dict) -> Step:
        query = self.goal.query(features)
        if query is None:
            return Step()
        batch = self.encoder.batch(Image.fromarray(query.image), query.instruction, query.goal_pose)
        return Step(chunk=to_chunk(self.policy.predict(batch, query.modality_id)))


_planner: OmniVla | None = None


def on_init(config: dict) -> None:
    global _planner
    device = torch.device(str(config.get("device", "cuda")))
    _planner = OmniVla(Policy(MODEL_DIR, device), Encoder(*load_processors(MODEL_DIR)))
    _log.warning("omnivla: loaded on %s", device)


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    assert _planner is not None
    _planner.reset(initial_state)


def step(features: dict) -> Step:
    assert _planner is not None
    return _planner.step(features)


if __name__ == "__main__":
    logging.basicConfig()
    manifest = load_manifest(_DIR / "planner.yaml")
    main_loop(step, manifest=manifest, on_reset=on_reset, on_init=on_init)
