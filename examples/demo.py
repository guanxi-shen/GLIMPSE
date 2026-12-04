"""Explain one answer of a vision-language model with GLIMPSE.

    python examples/demo.py --image path/to/image.jpg --question "What is on the table?"
    python examples/demo.py --model Qwen/Qwen3-VL-8B-Instruct --image ... --question ...

The model id (or local path) must contain qwen2.5-vl, qwen3-vl or llava-onevision-1.5
so that the right model class is chosen.
"""
import argparse

import torch
from PIL import Image
from transformers import AutoProcessor

from glimpse import cap_image_size, explain, save_explanation
from glimpse.visualize import clean_token


def load(model_id):
    kwargs = dict(dtype=torch.float16, attn_implementation="eager", device_map="cuda")
    name = model_id.lower()
    if "qwen3-vl" in name:
        from transformers import Qwen3VLForConditionalGeneration as cls
    elif "qwen2.5-vl" in name:
        from transformers import Qwen2_5_VLForConditionalGeneration as cls
    elif "llava-onevision-1.5" in name:
        from transformers import AutoModelForCausalLM as cls
        kwargs["trust_remote_code"] = True
    else:
        raise ValueError(f"No loader for {model_id}; see the README for supported models.")
    model = cls.from_pretrained(model_id, **kwargs).eval()
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=kwargs.get("trust_remote_code", False))
    return model, processor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--max-side", type=int, default=400, help="0 keeps the original size")
    parser.add_argument("--out", default="glimpse_explanation.png")
    args = parser.parse_args()

    model, processor = load(args.model)
    image = Image.open(args.image).convert("RGB")
    if args.max_side:
        image = cap_image_size(image, args.max_side)

    result = explain(model, processor, image, args.question)
    print("Response:", result.response)
    for tok, g in zip(result.generated_tokens, result.token_relevance):
        print(f"  {clean_token(tok):>16} {g:.3f}")
    save_explanation(image, result, args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
