Model code adapted from NHirose/OmniVLA (commit 5182600, 2026-03-25).
Source: https://github.com/NHirose/OmniVLA

`omnivla_model/` holds these upstream files verbatim, except that the absolute `prismatic.` imports became relative:

- `prismatic/extern/hf/configuration_prismatic.py`, `modeling_prismatic.py`, `processing_prismatic.py`
- `prismatic/models/action_heads.py`, `prismatic/models/projectors.py`
- `prismatic/vla/constants.py`, `prismatic/vla/action_tokenizer.py`
- `prismatic/models/backbones/llm/prompting/base_prompter.py`
- `prismatic/training/train_utils.py`, cut to `get_current_action_mask` and `get_next_actions_mask`

`planner.py` ports `define_model`, `transform_datatype`, `collator_custom` and `run_forward_pass` of
`inference/run_omnivla.py`, with the device configurable instead of fixed to `cuda:0`, fixed zero actions instead of
random ones as the action-token placeholders (the model zeroes their embeddings), and instructions lowercased and
stripped of closing punctuation like the training datasets' prompts. The goal-pose encoding follows `run_omnivla`'s
local-frame transform. `tests/data/current_img.jpg` and `tests/data/goal_img.jpg` are upstream's `inference/` samples.

Weights: https://huggingface.co/NHirose/omnivla-original (revision e36a84d, model card MIT). The language backbone
derives from Llama 2 7B through OpenVLA, so the Llama 2 Community License applies to it as well.

Runtime dependency: transformers from https://github.com/moojink/transformers-openvla-oft (4.40.1 with the
OpenVLA-OFT bidirectional attention patch), as upstream requires.

See LICENSE for upstream terms (MIT).

Cite:

```bibtex
@misc{hirose2025omnivla,
  title={OmniVLA: An Omni-Modal Vision-Language-Action Model for Robot Navigation},
  author={Noriaki Hirose and Catherine Glossop and Dhruv Shah and Sergey Levine},
  year={2025},
  eprint={2509.19480},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2509.19480}
}
```
