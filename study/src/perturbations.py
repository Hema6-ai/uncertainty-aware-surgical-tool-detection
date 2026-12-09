"""7 perturbation types x 3 severities, written fresh for this study. Severity scales the
physical parameter of each perturbation (not just a vague "mild/medium/strong" label), so
the progression is reproducible and defensible.

These are explicitly disclosed (per PREREG) as first-order synthetic approximations, not a
substitute for real intraoperative conditions.
"""
import cv2
import numpy as np

SEVERITIES = [1, 2, 3]  # 1=mild, 2=moderate, 3=severe


def blur(img, severity):
    k = {1: 7, 2: 15, 3: 25}[severity]
    return cv2.GaussianBlur(img, (k, k), 0)


def noise(img, severity):
    sigma = {1: 10, 2: 25, 3: 45}[severity]
    n = np.random.normal(0, sigma, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + n, 0, 255).astype(np.uint8)


def occlusion(img, severity):
    frac = {1: 0.10, 2: 0.25, 3: 0.40}[severity]
    h, w = img.shape[:2]
    side = int((frac ** 0.5) * min(h, w))
    out = img.copy()
    y0, x0 = (h - side) // 2, (w - side) // 2
    out[y0:y0 + side, x0:x0 + side] = 0
    return out


def illumination(img, severity):
    alpha, beta = {1: (1.3, 20), 2: (1.8, 60), 3: (2.4, 100)}[severity]
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def smoke(img, severity):
    blend = {1: 0.20, 2: 0.40, 3: 0.60}[severity]
    white = np.ones_like(img) * 255
    return cv2.addWeighted(img, 1 - blend, white, blend, 0)


def motion_blur(img, severity):
    k = {1: 7, 2: 15, 3: 25}[severity]
    ker = np.zeros((k, k))
    ker[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, ker)


# Exactly the 6 types the pre-registered protocol names (blur, noise, occlusion,
# illumination, smoke, motion blur). "Original" (unperturbed) is reported alongside these
# as the reference condition in eval scripts, not included here since it isn't itself a
# perturbation -- this matches the 6-perturbations-plus-baseline structure, not a 7th
# synthetic perturbation type that wasn't asked for.
PERTURBATIONS = {
    "Blur": blur,
    "Noise": noise,
    "Occlusion": occlusion,
    "Illumination": illumination,
    "Smoke": smoke,
    "MotionBlur": motion_blur,
}
