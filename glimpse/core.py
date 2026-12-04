from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

DEFAULT_SYSTEM_MSG = ("You are a visual QA assistant. First locate the relevant area "
                      "in the image, then answer the question in one sentence")


@dataclass
class GlimpseResult:
    response: str
    full_response: str           # includes the final, unexplained token
    generated_tokens: list       # the T explained tokens
    visual_saliency: np.ndarray  # (H, W) over the image-token grid
    heatmap: np.ndarray          # visual_saliency in [0, 1], resized to the image
    prompt_tokens: list
    prompt_saliency: np.ndarray  # (M,)
    token_relevance: np.ndarray  # (T,) gamma_t
    visual_token_weights: np.ndarray  # (T,) beta_t^(V)
    prompt_token_weights: np.ndarray  # (T,) beta_t^(P)
    layer_weights: np.ndarray    # (T, propagated layers) alpha_l


def cap_image_size(image, max_side=400):
    w, h = image.size
    if max(w, h) <= max_side:
        return image
    if w > h:
        size = (max_side, max(1, int(h * max_side / w)))
    else:
        size = (max(1, int(w * max_side / h)), max_side)
    return image.resize(size, Image.LANCZOS)


def _build_inputs(processor, image, prompt, system_msg):
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": [
            {"type": "image", "image": None},
            {"type": "text", "text": prompt},
        ]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=text, images=image, padding=True, return_tensors="pt")


def _fuse_heads(attn, grad, head_temperature):
    G = torch.relu(grad * attn)
    pos_grad = torch.relu(grad)
    # expected attention of each head under its positive-gradient distribution
    head_scores = G.view(G.size(0), -1).sum(dim=1) / (pos_grad.view(pos_grad.size(0), -1).sum(dim=1) + 1e-6)
    head_weights = torch.softmax(head_scores / head_temperature, dim=0)
    fused = (head_weights[:, None, None] * G).sum(dim=0)

    normed = torch.nan_to_num(fused / (fused.sum(-1, keepdim=True) + 1e-8),
                              nan=0.0, posinf=0.0, neginf=0.0)
    zero_rows = normed.sum(-1, keepdim=True) <= 1e-6
    normed = torch.where(zero_rows, torch.zeros_like(normed), normed)
    return normed, fused  # fused stays unnormalized for the layer mass e_l


def _residual_write_weights(hidden_states, n_layers, layer_indices, device):
    writes = []
    for idx in layer_indices:
        li = n_layers + idx
        writes.append(float((hidden_states[li + 1] - hidden_states[li]).float().norm()))
    t = torch.tensor(writes, device=device)
    return t / (t.sum() + 1e-8)


def _prompt_positions(tokens, n_generated):
    # the user's text follows the image in Qwen-style chat templates
    if "<|vision_end|>" not in tokens:
        raise ValueError("Only Qwen-style chat templates are supported (see README).")
    vision_end = tokens.index("<|vision_end|>")
    end = next((i for i, t in enumerate(tokens) if t == "<|im_end|>" and i > vision_end), len(tokens))
    positions = [p for p in range(vision_end + 1, end) if p < len(tokens) - n_generated]
    if not positions:
        positions = [len(tokens) - n_generated - 1]
    return positions


def _aggregate(tok_vis, tok_prompt_sal, tok_prompt_rel, conf):
    w_conf = conf / (conf.sum() + 1e-12)

    # the visual map weights tokens by prompt alignment, the prompt map by visual alignment
    a = np.array(tok_prompt_rel)
    beta_v = a / (a.sum() + 1e-8)
    beta_v = beta_v * w_conf
    beta_v = beta_v / (beta_v.sum() + 1e-8)

    v = np.array([np.sum(x) for x in tok_vis])
    beta_p = v / (v.sum() + 1e-8)
    beta_p = beta_p * w_conf
    beta_p = beta_p / (beta_p.sum() + 1e-8)

    visual = np.zeros_like(tok_vis[0])
    for i in range(len(tok_vis)):
        visual += tok_vis[i] * beta_v[i]
    prompt_sal = np.zeros_like(tok_prompt_sal[0])
    for i in range(len(tok_prompt_sal)):
        prompt_sal += tok_prompt_sal[i] * beta_p[i]
    gamma = np.sqrt(beta_p * beta_v)
    return visual, prompt_sal, beta_v, beta_p, gamma


def explain(model, processor, image, prompt, system_msg=DEFAULT_SYSTEM_MSG,
            max_new_tokens=50, layer_fraction=0.6, head_temperature=0.5):
    """Generate a response to `prompt` about `image` and explain it.

    The model has to be on one GPU, in eval mode, and loaded with
    attn_implementation="eager" so that attention weights carry gradients.
    """
    if getattr(model.config, "_attn_implementation", "eager") != "eager":
        raise ValueError('Load the model with attn_implementation="eager".')
    if len(set(getattr(model, "hf_device_map", {}).values())) > 1:
        raise ValueError("The model is split across devices; load it with device_map='cuda'.")
    with torch.enable_grad():
        return _explain(model, processor, image, prompt, system_msg, max_new_tokens,
                        layer_fraction, head_temperature)


def _explain(model, processor, image, prompt, system_msg, max_new_tokens,
             layer_fraction, head_temperature):
    inputs = _build_inputs(processor, image, prompt, system_msg)
    inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    input_ids = inputs["input_ids"][0]
    device = inputs["input_ids"].device
    n_input = len(input_ids)

    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             return_dict_in_generate=True)
    # The last token (end-of-turn, or a cut-off answer token) is not explained.
    generated_ids = gen.sequences[0, n_input:-1]
    if len(generated_ids) == 0:
        raise ValueError("The model generated no tokens to explain.")
    response = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)
    full_response = processor.tokenizer.decode(gen.sequences[0, n_input:], skip_special_tokens=True)

    grid_thw = inputs["image_grid_thw"][0].cpu().tolist()
    merge = model.config.vision_config.spatial_merge_size
    H, W = grid_thw[1] // merge, grid_thw[2] // merge
    image_token_id = model.config.image_token_id
    vis_pos = [i for i, t in enumerate(input_ids.tolist()) if t == image_token_id]
    vis_slice = slice(vis_pos[0], vis_pos[-1] + 1)

    full_ids = torch.cat([input_ids.unsqueeze(0), generated_ids.unsqueeze(0)], dim=1)
    full_inputs = dict(inputs)
    full_inputs["input_ids"] = full_ids
    full_inputs["attention_mask"] = torch.ones_like(full_ids)

    tokens = processor.tokenizer.convert_ids_to_tokens(full_ids[0])
    prompt_pos = _prompt_positions(tokens, len(generated_ids))

    outputs = model(**full_inputs, output_attentions=True, output_hidden_states=True,
                    use_cache=False, return_dict=True)

    total_layers = len(outputs.attentions)
    n_window = max(1, int(total_layers * layer_fraction))
    # The topmost layer is left out of the propagation; all reported results use this window.
    layer_indices = list(range(-n_window, -1))
    s = _residual_write_weights(outputs.hidden_states, total_layers, layer_indices, device)
    window_attn = [outputs.attentions[idx] for idx in layer_indices]

    seq_len = full_ids.shape[1]
    tok_vis, tok_prompt_sal, tok_prompt_rel, all_alpha = [], [], [], []

    for i, tok in enumerate(generated_ids):
        target = n_input + i
        logit = outputs.logits[0, target, tok.item()]
        torch.cuda.empty_cache()
        # autograd.grad rather than backward(), so no parameter gradients pile up
        grads = torch.autograd.grad(logit, window_attn, retain_graph=i < len(generated_ids) - 1)

        R = torch.eye(seq_len, device=device, dtype=torch.float16)
        fused_maps, masses = [], []
        for attn, grad in zip(window_attn, grads):
            normed, fused = _fuse_heads(attn[0].detach(), grad[0], head_temperature)
            fused_maps.append(normed)
            masses.append(torch.norm(fused, p=1))

        e = torch.tensor([float(m) for m in masses], device=device)
        e = e / (e.sum() + 1e-8)
        alpha = s * e
        alpha = alpha / alpha.sum()
        all_alpha.append(alpha.detach().cpu().numpy())

        for k, normed in enumerate(fused_maps):
            normed = normed.to(R.dtype)  # bf16/fp32 models would otherwise fail the fp16 matmul
            L_k = (normed + torch.eye(seq_len, device=device, dtype=R.dtype)) * alpha[k]
            R = R + L_k @ R

        tok_vis.append(R[target, vis_slice].detach().cpu().numpy())
        tok_prompt_sal.append(R[target, prompt_pos].detach().cpu().numpy())
        tok_prompt_rel.append(float(R[target, prompt_pos].mean().item()))
        del grads

    probs = torch.softmax(outputs.logits.float(), dim=-1)
    conf = np.array([probs[0, n_input + i, t].item() for i, t in enumerate(generated_ids)])
    del outputs, window_attn, probs

    visual, prompt_sal, beta_v, beta_p, gamma = _aggregate(tok_vis, tok_prompt_sal, tok_prompt_rel, conf)
    if not np.isfinite(visual).all():
        raise FloatingPointError("Relevance overflowed in float16.")

    value_range = np.ptp(visual)
    if value_range > 0:
        grid = (visual.reshape(H, W) - visual.min()) / (value_range + 1e-8)
    else:
        # a constant map; in float16 the 1e-8 above rounds to zero and gives 0/0
        grid = np.zeros((H, W), dtype=visual.dtype)
    img_w, img_h = image.size
    heatmap = cv2.resize(grid.astype(np.float32), (img_w, img_h), interpolation=cv2.INTER_LINEAR)
    torch.cuda.empty_cache()

    return GlimpseResult(
        response=response,
        full_response=full_response,
        generated_tokens=processor.tokenizer.convert_ids_to_tokens(generated_ids),
        visual_saliency=visual.reshape(H, W).astype(np.float32),
        heatmap=heatmap,
        prompt_tokens=[tokens[p] for p in prompt_pos],
        prompt_saliency=prompt_sal.astype(np.float32),
        token_relevance=gamma,
        visual_token_weights=beta_v,
        prompt_token_weights=beta_p,
        layer_weights=np.stack(all_alpha),
    )
