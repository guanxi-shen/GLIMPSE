import cv2
import matplotlib.pyplot as plt
import numpy as np


def overlay(image, heatmap, alpha=0.4, sigma_frac=0.08, clip=(1, 99)):
    img_w, img_h = image.size
    up = heatmap.astype(np.float32)
    if sigma_frac:
        sigma = max(img_w, img_h) * sigma_frac
        up = cv2.GaussianBlur(up, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    if clip:
        lo, hi = np.percentile(up, clip)
        up = np.clip(up, lo, hi)
        up = (up - up.min()) / (np.ptp(up) + 1e-8)
    heat = cv2.cvtColor(cv2.applyColorMap((up * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    out = np.asarray(image.convert("RGB")).astype(np.float32) * (1 - alpha) + heat.astype(np.float32) * alpha
    return out.astype(np.uint8)


def clean_token(token):
    # byte-level BPE markers; non-ASCII pieces stay encoded
    return token.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\\n").strip()


def _wrap(tokens, scores, width):
    scores = np.asarray(scores, dtype=float)
    span = scores.max() - scores.min()
    norm = (scores - scores.min()) / span if span > 0 else np.full_like(scores, 0.5)
    lines, line, used = [], [], 0
    for tok, s in zip(tokens, norm):
        word = clean_token(tok)
        if not word:
            continue
        if line and used + len(word) + 1 > width:
            lines.append(line)
            line, used = [], 0
        line.append((word, s))
        used += len(word) + 1
    if line:
        lines.append(line)
    return lines


def save_explanation(image, result, path, width=70):
    """Save the overlay with prompt tokens shaded by prompt saliency and
    response tokens by token relevance. The heatmap is smoothed and clipped
    for display only (see `overlay`)."""
    blocks = [("Prompt:", _wrap(result.prompt_tokens, result.prompt_saliency, width), (0.9, 0.1, 0.1)),
              ("Response:", _wrap(result.generated_tokens, result.token_relevance, width), (1.0, 0.55, 0.0))]
    n_lines = sum(len(b[1]) + 1 for b in blocks)
    line_h = 0.25  # inches
    img_h = 6.0
    fig = plt.figure(figsize=(8, img_h + n_lines * line_h + 0.3))
    total_h = fig.get_figheight()

    ax_img = fig.add_axes([0.05, (n_lines * line_h + 0.3) / total_h, 0.9, img_h / total_h])
    ax_img.imshow(overlay(image, result.heatmap))
    ax_img.axis("off")

    y = n_lines * line_h + 0.1
    for label, lines, rgb in blocks:
        fig.text(0.05, y / total_h, label, fontsize=10, fontweight="bold", va="top")
        y -= line_h
        for line in lines:
            x = 0.05
            for word, s in line:
                color = tuple(1 - s * (1 - c) for c in rgb)  # white at 0, full color at 1
                fig.text(x, y / total_h, word, fontsize=9, va="top", family="monospace", parse_math=False,
                         bbox=dict(facecolor=color, edgecolor="none", pad=0.5))
                x += 0.9 * (len(word) + 1) / width
            y -= line_h
    fig.savefig(path, dpi=150)
    plt.close(fig)
