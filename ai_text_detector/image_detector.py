from __future__ import annotations

import math
from io import BytesIO

import numpy as np
from PIL import Image


def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def rgb_to_hsv_channels(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = rgb / 255.0
    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    delta = maxc - minc

    saturation = np.where(maxc == 0, 0, delta / np.maximum(maxc, 1e-6))
    value = maxc

    hue = np.zeros_like(maxc)
    mask = delta != 0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue = np.where(mask & (maxc == r), ((g - b) / np.maximum(delta, 1e-6)) % 6, hue)
    hue = np.where(mask & (maxc == g), ((b - r) / np.maximum(delta, 1e-6)) + 2, hue)
    hue = np.where(mask & (maxc == b), ((r - g) / np.maximum(delta, 1e-6)) + 4, hue)
    hue = hue / 6.0
    return hue, saturation, value


def shannon_entropy(gray: np.ndarray) -> float:
    hist, _ = np.histogram(gray, bins=256, range=(0, 255), density=True)
    hist = hist[hist > 0]
    return float(-(hist * np.log2(hist)).sum())


def edge_density(gray: np.ndarray) -> float:
    gray = gray.astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    gradient = np.zeros_like(gray)
    gradient[:, 1:] += gx
    gradient[1:, :] += gy
    threshold = gradient.mean() + gradient.std()
    return float((gradient > threshold).mean())


def blockiness(gray: np.ndarray, block: int = 8) -> float:
    gray = gray.astype(np.float32)
    if gray.shape[1] <= block or gray.shape[0] <= block:
        return 0.0
    vertical_right = gray[:, block::block]
    vertical_left = gray[:, block - 1 :: block][:, : vertical_right.shape[1]]
    horizontal_bottom = gray[block::block, :]
    horizontal_top = gray[block - 1 :: block, :][: horizontal_bottom.shape[0], :]
    vertical = np.abs(vertical_right - vertical_left).mean() if vertical_right.size else 0.0
    horizontal = np.abs(horizontal_bottom - horizontal_top).mean() if horizontal_bottom.size else 0.0
    overall = np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean()
    return float((vertical + horizontal) / max(overall, 1e-6))


def colorfulness(rgb: np.ndarray) -> float:
    rgb = rgb.astype(np.float32)
    rg = np.abs(rgb[..., 0] - rgb[..., 1])
    yb = np.abs(0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2])
    std_root = math.sqrt(rg.std() ** 2 + yb.std() ** 2)
    mean_root = math.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return float(std_root + 0.3 * mean_root)


def symmetry_score(rgb: np.ndarray) -> float:
    flipped = np.flip(rgb, axis=1)
    diff = np.abs(rgb.astype(np.float32) - flipped.astype(np.float32)).mean()
    return float(1.0 - clamp(diff / 255.0))


def unique_color_ratio(rgb: np.ndarray) -> float:
    quantized = (rgb // 16).astype(np.uint8).reshape(-1, 3)
    unique = np.unique(quantized, axis=0).shape[0]
    return float(unique / max(len(quantized), 1))


def center_emphasis(gray: np.ndarray) -> float:
    h, w = gray.shape
    y0, y1 = int(h * 0.2), int(h * 0.8)
    x0, x1 = int(w * 0.2), int(w * 0.8)
    center = gray[y0:y1, x0:x1].astype(np.float32)
    border_mask = np.ones_like(gray, dtype=bool)
    border_mask[y0:y1, x0:x1] = False
    border = gray[border_mask].astype(np.float32)
    if not center.size or not border.size:
        return 0.0
    return float(np.clip((center.mean() - border.mean()) / 255.0, 0.0, 1.0))


def focus_falloff(gray: np.ndarray) -> float:
    gray = gray.astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    gradient = np.zeros_like(gray)
    gradient[:, 1:] += gx
    gradient[1:, :] += gy

    h, w = gradient.shape
    y0, y1 = int(h * 0.25), int(h * 0.75)
    x0, x1 = int(w * 0.25), int(w * 0.75)
    center = gradient[y0:y1, x0:x1]
    border_mask = np.ones_like(gradient, dtype=bool)
    border_mask[y0:y1, x0:x1] = False
    border = gradient[border_mask]
    if not center.size or not border.size:
        return 0.0
    return float(center.mean() / max(border.mean(), 1e-6))


def highlight_bloom(value: np.ndarray) -> float:
    bright = value > 0.92
    if not bright.any():
        return 0.0
    near_bright = value > 0.75
    return float(bright.mean() * 0.6 + near_bright.mean() * 0.4)


def portrait_bias(height: int, width: int) -> float:
    ratio = height / max(width, 1)
    return float(np.clip((ratio - 1.1) / 0.8, 0.0, 1.0))


def hue_coherence(hue: np.ndarray, saturation: np.ndarray) -> float:
    mask = saturation > 0.18
    if not mask.any():
        return 0.0
    selected = hue[mask]
    return float(1.0 - np.clip(selected.std() / 0.22, 0.0, 1.0))


def filename_ai_hint(filename: str | None) -> float:
    if not filename:
        return 0.0
    lowered = filename.lower()
    keywords = (
        "gemini",
        "firefly",
        "midjourney",
        "dalle",
        "stable-diffusion",
        "stablediffusion",
        "generated",
        "ai",
    )
    return 1.0 if any(keyword in lowered for keyword in keywords) else 0.0


def cool_warm_scene_score(hue: np.ndarray, saturation: np.ndarray, value: np.ndarray) -> tuple[float, float]:
    cool_mask = (hue >= 0.5) & (hue <= 0.72) & (saturation > 0.12)
    warm_mask = ((hue <= 0.12) | (hue >= 0.92)) & (saturation > 0.2) & (value > 0.45)
    cool_ratio = float(cool_mask.mean())
    warm_ratio = float(warm_mask.mean())
    score = min(1.0, clamp(cool_ratio / 0.45) * clamp(warm_ratio / 0.06))
    return score, warm_ratio


def atmospheric_haze(gray: np.ndarray) -> float:
    gray = gray.astype(np.float32)
    h = gray.shape[0]
    top = gray[: max(1, h // 2), :]
    gx = np.abs(np.diff(top, axis=1))
    gy = np.abs(np.diff(top, axis=0))
    gradient = gx.mean() + gy.mean() if gx.size and gy.size else 0.0
    brightness = top.mean() / 255.0
    return float(clamp(brightness / 0.7) * clamp((18.0 - gradient) / 18.0))


def bottom_center_emphasis(gray: np.ndarray) -> float:
    h, w = gray.shape
    y0 = int(h * 0.55)
    x0 = int(w * 0.3)
    x1 = int(w * 0.7)
    region = gray[y0:, x0:x1].astype(np.float32)
    surround_mask = np.ones_like(gray, dtype=bool)
    surround_mask[y0:, x0:x1] = False
    surround = gray[surround_mask].astype(np.float32)
    if not region.size or not surround.size:
        return 0.0
    return float(clamp((region.mean() - surround.mean()) / 255.0))


def orthogonal_edge_ratio(gray: np.ndarray) -> float:
    gray = gray.astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    if gx.size == 0 or gy.size == 0:
        return 0.0
    horizontal_strength = gx.mean()
    vertical_strength = gy.mean()
    total = horizontal_strength + vertical_strength
    if total <= 1e-6:
        return 0.0
    balance = 1.0 - abs(horizontal_strength - vertical_strength) / total
    return float(clamp(balance))


def dark_interface_ratio(gray: np.ndarray) -> float:
    gray = gray.astype(np.float32) / 255.0
    return float(((gray > 0.05) & (gray < 0.25)).mean())


def flat_region_ratio(gray: np.ndarray) -> float:
    gray = gray.astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    gradient = np.zeros_like(gray)
    gradient[:, 1:] += gx
    gradient[1:, :] += gy
    return float((gradient < 6.0).mean())


def analyze_image_bytes(image_bytes: bytes, filename: str | None = None) -> dict:
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return {"error": "Could not read the uploaded image."}

    image.thumbnail((768, 768))
    rgb = np.array(image)
    gray = np.array(image.convert("L"))
    hue, saturation, value = rgb_to_hsv_channels(rgb)

    entropy = shannon_entropy(gray)
    edges = edge_density(gray)
    blocks = blockiness(gray)
    sat_mean = float(saturation.mean())
    sat_std = float(saturation.std())
    value_std = float(value.std())
    colorful = colorfulness(rgb)
    symmetry = symmetry_score(rgb)
    unique_colors = unique_color_ratio(rgb)
    emphasis = center_emphasis(gray)
    falloff = focus_falloff(gray)
    bloom = highlight_bloom(value)
    portrait = portrait_bias(rgb.shape[0], rgb.shape[1])
    palette = hue_coherence(hue, saturation)
    metadata_hint = filename_ai_hint(filename)
    cool_warm_score, warm_ratio = cool_warm_scene_score(hue, saturation, value)
    haze = atmospheric_haze(gray)
    bottom_emphasis = bottom_center_emphasis(gray)
    orthogonal_edges = orthogonal_edge_ratio(gray)
    dark_ui = dark_interface_ratio(gray)
    flat_regions = flat_region_ratio(gray)
    portrait_art_boost = min(
        1.0,
        clamp(emphasis / 0.16)
        * clamp((falloff - 1.15) / 0.9)
        * clamp(bloom / 0.11)
        * clamp((portrait + symmetry) / 1.25),
    )
    stylized_image_boost = min(
        1.0,
        clamp((0.09 - edges) / 0.09)
        * clamp((symmetry - 0.8) / 0.18)
        * clamp((0.06 - unique_colors) / 0.06)
        * clamp(palette / 0.6),
    )
    cinematic_scene_boost = min(
        1.0,
        clamp(cool_warm_score / 0.5)
        * clamp(haze / 0.45)
        * clamp((symmetry - 0.82) / 0.16)
        * clamp((bottom_emphasis + portrait) / 0.24),
    )
    screenshot_ui_hint = min(
        1.0,
        clamp(edges / 0.1)
        * clamp(orthogonal_edges / 0.75)
        * clamp(dark_ui / 0.45)
        * clamp(flat_regions / 0.55),
    )

    score = (
        clamp((sat_mean - 0.34) / 0.36) * 0.1
        + clamp((0.12 - sat_std) / 0.12) * 0.08
        + clamp((0.09 - value_std) / 0.09) * 0.06
        + clamp((0.08 - edges) / 0.08) * 0.1
        + clamp((blocks - 0.13) / 0.23) * 0.1
        + clamp((colorful - 38.0) / 55.0) * 0.08
        + clamp((symmetry - 0.72) / 0.22) * 0.08
        + clamp((6.4 - entropy) / 1.9) * 0.06
        + clamp((0.05 - unique_colors) / 0.05) * 0.08
        + clamp(emphasis / 0.18) * 0.12
        + clamp((falloff - 1.3) / 1.4) * 0.14
        + clamp(bloom / 0.18) * 0.12
        + clamp(portrait / 0.8) * 0.08
        + clamp(palette / 0.75) * 0.08
        + portrait_art_boost * 0.16
        + stylized_image_boost * 0.18
        + clamp(cool_warm_score / 0.55) * 0.1
        + clamp(haze / 0.5) * 0.08
        + clamp(bottom_emphasis / 0.08) * 0.06
        + cinematic_scene_boost * 0.2
        + metadata_hint * 0.12
        - screenshot_ui_hint * 0.34
    )
    score = clamp(score)

    if score >= 0.46:
        verdict = "Likely AI-generated image"
    elif score >= 0.3:
        verdict = "Mixed or uncertain image"
    else:
        verdict = "Likely camera or human-made image"

    explanation: list[str] = []
    if edges < 0.08:
        explanation.append("The image has unusually smooth edges, which often appears in generated pictures.")
    else:
        explanation.append("Edge detail looks more natural and less overly smooth.")
    if sat_std < 0.12:
        explanation.append("Color saturation is very uniform across the image.")
    if blocks > 0.13:
        explanation.append("There are block-like boundary changes that can appear in synthetic or heavily processed images.")
    if symmetry > 0.8:
        explanation.append("The composition is unusually symmetrical, a common trait in AI-made imagery.")
    if unique_colors < 0.05:
        explanation.append("The color palette is more compressed than a typical natural photo.")
    if emphasis > 0.15:
        explanation.append("The subject is strongly center-emphasized against the rest of the frame.")
    if falloff > 1.8:
        explanation.append("Sharpness is concentrated in the center while the outer frame drops off smoothly, which is common in generated portraits.")
    if bloom > 0.14:
        explanation.append("There is strong highlight bloom or glow, a frequent synthetic-portrait trait.")
    if palette > 0.62:
        explanation.append("The image keeps a very coherent cinematic color palette, which often appears in AI art.")
    if portrait_art_boost > 0.3:
        explanation.append("Multiple portrait-art cues appear together: centered subject, glow, focus falloff, and stylized framing.")
    if stylized_image_boost > 0.24:
        explanation.append("Several stylized-image cues appear together: smooth edges, compressed palette, symmetry, and coherent color grading.")
    if cool_warm_score > 0.35:
        explanation.append("The scene mixes a cool global palette with selective warm light accents, a common cinematic AI-art look.")
    if haze > 0.35:
        explanation.append("The upper part of the image has soft atmospheric haze with low local contrast.")
    if cinematic_scene_boost > 0.22:
        explanation.append("Multiple cinematic-scene cues appear together: haze, symmetry, cool-warm grading, and strong central staging.")
    if screenshot_ui_hint > 0.26:
        explanation.append("The image strongly resembles a software or interface screenshot with rectilinear edges and large flat regions.")
    if metadata_hint > 0:
        explanation.append("The uploaded filename includes generator-related wording, which is a strong external clue.")
    explanation.append("This image detector is heuristic-only and should be treated as a lightweight warning signal.")

    return {
        "verdict": verdict,
        "ai_probability": round(score * 100, 2),
        "confidence": round(abs(score - 0.5) * 200, 2),
        "model_status": "heuristic-only",
        "filename": filename,
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "signals": {
            "edge_density": round(edges, 3),
            "blockiness": round(blocks, 3),
            "mean_saturation": round(sat_mean, 3),
            "saturation_variation": round(sat_std, 3),
            "brightness_variation": round(value_std, 3),
            "entropy": round(entropy, 3),
            "colorfulness": round(colorful, 2),
            "symmetry": round(symmetry, 3),
            "unique_color_ratio": round(unique_colors, 3),
            "center_emphasis": round(emphasis, 3),
            "focus_falloff": round(falloff, 3),
            "highlight_bloom": round(bloom, 3),
            "portrait_bias": round(portrait, 3),
            "hue_coherence": round(palette, 3),
            "portrait_art_boost": round(portrait_art_boost, 3),
            "stylized_image_boost": round(stylized_image_boost, 3),
            "cool_warm_scene_score": round(cool_warm_score, 3),
            "warm_light_ratio": round(warm_ratio, 3),
            "atmospheric_haze": round(haze, 3),
            "bottom_center_emphasis": round(bottom_emphasis, 3),
            "cinematic_scene_boost": round(cinematic_scene_boost, 3),
            "orthogonal_edge_ratio": round(orthogonal_edges, 3),
            "dark_interface_ratio": round(dark_ui, 3),
            "flat_region_ratio": round(flat_regions, 3),
            "screenshot_ui_hint": round(screenshot_ui_hint, 3),
            "filename_ai_hint": round(metadata_hint, 3),
        },
        "explanation": explanation,
    }
