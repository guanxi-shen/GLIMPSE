<div align="center">
  <h1>GLIMPSE</h1>
  <h3>Holistic Cross-Modal Explainability for<br>Large Vision–Language Models</h3>
  <p>
    <b>Guanxi Shen</b><br>
    Georgia Institute of Technology
  </p>
  <p><b>AAAI 2027</b></p>
  <p>
    <a href="https://arxiv.org/abs/2506.18985">Paper</a> &nbsp;|&nbsp;
    <a href="#citation">BibTeX</a>
  </p>
  <p>
    <a href="https://arxiv.org/abs/2506.18985"><img src="https://img.shields.io/badge/arXiv-2506.18985-b31b1b?style=flat-square" alt="arXiv"></a>
    <a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-1f6feb?style=flat-square" alt="AAAI 2027"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square" alt="MIT License"></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/pytorch-2.2%2B-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.2+"></a>
  </p>
</div>

<p align="center">
  <img src="assets/comparison.png" width="100%" alt="GLIMPSE compared with baseline explainers">
  <br>
  <sub>Response-level saliency of GLIMPSE and five baseline explainers on VQA-HAT (Qwen2.5-VL-32B), with human attention on the right.</sub>
</p>

## Overview

GLIMPSE explains the full free-form answer of a vision–language model, not one token at a time. With one forward pass and one backward pass per generated token, it returns

- a **visual saliency map** over the image for the whole response,
- a **prompt saliency** score for every question token, and
- a **token relevance** score for every generated token.

<p align="center">
  <img src="assets/glimpse_outputs.png" width="62%" alt="GLIMPSE outputs">
  <br>
  <sub>Question tokens are shaded by prompt saliency, answer tokens by token relevance.</sub>
</p>

## Analysis Examples

<p align="center">
  <img src="assets/token_grounding.png" width="60%" alt="Per-token attribution">
  <br>
  <sub><b>Per-token attribution.</b> Image regions recruited by individual answer tokens before aggregation, with each token's relevance, confidence and saliency. The hallucinated "noodles" receives low saliency, driven by low confidence.</sub>
</p>

<p align="center">
  <img src="assets/divergence.png" width="60%" alt="Divergence from human attention">
  <br>
  <sub><b>Divergence from human attention.</b> Both answers are correct, but the model relies on the court surface and the oars and splash rather than the player and the boat.</sub>
</p>

<p align="center">
  <img src="assets/hallucination.png" width="100%" alt="Hallucination diagnosis">
  <br>
  <sub><b>Error diagnosis.</b> (a) The model attends to the sinks rather than the urinal and answers "unisex". (b) It fixates on the ceiling fan and misses the sunlit window.</sub>
</p>

<p align="center">
  <img src="assets/cross_model.png" width="100%" alt="Cross-model comparison">
  <br>
  <sub><b>Cross-model comparison.</b> The same question to two backbones that answer differently. In the first two rows the two answers rest on different regions; in the other three they rest on a common region read differently.</sub>
</p>

<p align="center">
  <img src="assets/within_model.png" width="100%" alt="Cross-query comparison within a model">
  <br>
  <sub><b>Cross-query comparison within a model.</b> One backbone, one image, two object queries. The relevance concentrates on the same region for both, and the answers reuse the same evidence.</sub>
</p>

## Installation

```bash
git clone https://github.com/guanxi-shen/GLIMPSE.git
cd GLIMPSE
pip install -e .
```

Python 3.10+ and a CUDA GPU are required. `transformers` (4.57.6) and `accelerate` (1.12.0) are pinned.

## Quick Start

```python
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from glimpse import cap_image_size, explain, save_explanation

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id, dtype=torch.float16, attn_implementation="eager", device_map="cuda").eval()
processor = AutoProcessor.from_pretrained(model_id)

image = cap_image_size(Image.open("your_image.jpg").convert("RGB"), 400)
result = explain(model, processor, image, "What is the man holding?")

print(result.response)
save_explanation(image, result, "explanation.png")
```

The same from the command line:

```bash
python examples/demo.py --model Qwen/Qwen2.5-VL-7B-Instruct \
    --image your_image.jpg --question "What is the man holding?"
```

## Supported Models

| Family | Example checkpoint | Model class |
|---|---|---|
| Qwen2.5-VL | `Qwen/Qwen2.5-VL-7B-Instruct` | `Qwen2_5_VLForConditionalGeneration` |
| Qwen3-VL | `Qwen/Qwen3-VL-8B-Instruct` | `Qwen3VLForConditionalGeneration` |
| LLaVA-OneVision-1.5 | `lmms-lab/LLaVA-OneVision-1.5-8B-Instruct` | `AutoModelForCausalLM` (`trust_remote_code=True`) |

Load the model with `attn_implementation="eager"` on a single GPU and call `.eval()`. For LLaVA-OneVision-1.5, pass `trust_remote_code=True` to both the model and `AutoProcessor`. Other models need their own input handling in `glimpse/core.py`, which assumes a Qwen-style chat template.

<details>
<summary><b>Outputs</b></summary>
<br>

`explain` returns a `GlimpseResult`:

| Field | Description |
|---|---|
| `response` | Explained response text |
| `visual_saliency` | Response-level map over the image-token grid |
| `heatmap` | `visual_saliency` normalized to [0, 1] and resized to the image |
| `prompt_tokens`, `prompt_saliency` | Question tokens and their saliency |
| `generated_tokens`, `token_relevance` | Response tokens and their relevance γ<sub>t</sub> |
| `visual_token_weights`, `prompt_token_weights` | Token weights β<sub>t</sub> of the visual and prompt maps |
| `layer_weights` | Layer weights α<sub>ℓ</sub> of each explained token |
| `full_response` | Full generation, including the final token, which is not explained |

</details>

<details>
<summary><b>Settings</b></summary>
<br>

| Argument | Default | Meaning |
|---|---|---|
| `head_temperature` | `0.5` | Softmax temperature λ of the head weights |
| `layer_fraction` | `0.6` | Relevance is propagated over the final 60% of decoder layers |
| `max_new_tokens` | `50` | Length limit of greedy decoding |
| `system_msg` | `DEFAULT_SYSTEM_MSG` | System message used in the paper |

The defaults are those of the paper. Memory grows with the length of the prompt plus response; images were capped at 400 pixels on the longer side in the paper, which `cap_image_size` reproduces.

</details>

## Repository Structure

```
GLIMPSE
├── glimpse
│   ├── core.py          # explain() and the relevance computation
│   └── visualize.py     # overlays and figures
├── examples
│   └── demo.py          # command-line demo
└── tests
    └── test_core.py
```

## Citation

If you find GLIMPSE useful, please cite:

```bibtex
@inproceedings{shen2027glimpse,
  title     = {{GLIMPSE}: Holistic Cross-Modal Explainability for Large Vision--Language Models},
  author    = {Shen, Guanxi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The figures in `assets/` are taken from the paper and contain photographs from MS-COCO, VQA-HAT and POPE, which remain under their original terms.
