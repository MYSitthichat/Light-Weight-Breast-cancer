from __future__ import annotations

import logging
import threading

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Fixed H&E-like target (locked a priori; not tuned on BACH)
_TARGET_HE = np.array([[0.5626, 0.7201, 0.4062], [0.2159, 0.8012, 0.5581]], dtype=np.float64)
_TARGET_MAX_C = np.array([1.9705, 1.0308], dtype=np.float64)
_DEFAULT_STAIN = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]], dtype=np.float64)

_stats_lock = threading.Lock()
_GLOBAL_STATS = {"ok": 0, "default_matrix": 0, "exception": 0}


def get_macenko_stats() -> dict[str, int]:
    with _stats_lock:
        return dict(_GLOBAL_STATS)


def reset_macenko_stats() -> None:
    with _stats_lock:
        for k in _GLOBAL_STATS:
            _GLOBAL_STATS[k] = 0


def _record(status: str) -> None:
    with _stats_lock:
        _GLOBAL_STATS[status] = _GLOBAL_STATS.get(status, 0) + 1
        total = sum(_GLOBAL_STATS.values())
        bad = _GLOBAL_STATS["default_matrix"] + _GLOBAL_STATS["exception"]
        # Warn periodically so silent M1N→M1 degeneration is visible in logs
        if status != "ok":
            milestones = {1, 10, 50, 100, 500, 1000, 5000}
            if bad in milestones or (bad > 0 and bad % 2000 == 0):
                logger.warning(
                    "Macenko fallback cumulative: ok=%d default_matrix=%d exception=%d (total=%d)",
                    _GLOBAL_STATS["ok"],
                    _GLOBAL_STATS["default_matrix"],
                    _GLOBAL_STATS["exception"],
                    total,
                )


def _rgb_od(img: np.ndarray, Io: float = 240.0) -> np.ndarray:
    img = img.astype(np.float64)
    img[img == 0] = 1.0
    return -np.log((img + 1.0) / Io)


def _macenko_matrix(
    od: np.ndarray, alpha: float = 1.0, beta: float = 0.15
) -> tuple[np.ndarray, str]:
    """Return (stain_matrix[2,3], status) where status is 'ok' or 'default_matrix'."""
    od_flat = od.reshape((-1, 3))
    od_hat = od_flat[~np.any(od_flat < beta, axis=1)]
    if od_hat.shape[0] < 10:
        return _DEFAULT_STAIN.copy(), "default_matrix"

    _, eigvecs = np.linalg.eigh(np.cov(od_hat.T))
    eigvecs = eigvecs[:, [2, 1]]
    if eigvecs[0, 0] < 0:
        eigvecs[:, 0] *= -1
    if eigvecs[0, 1] < 0:
        eigvecs[:, 1] *= -1

    that = od_hat @ eigvecs
    phi = np.arctan2(that[:, 1], that[:, 0])
    min_phi = np.percentile(phi, alpha)
    max_phi = np.percentile(phi, 100 - alpha)
    v1 = eigvecs @ np.array([np.cos(min_phi), np.sin(min_phi)])
    v2 = eigvecs @ np.array([np.cos(max_phi), np.sin(max_phi)])
    if v1[0] > v2[0]:
        stain = np.stack([v1, v2], axis=0)
    else:
        stain = np.stack([v2, v1], axis=0)
    return stain, "ok"


class MacenkoStainNormalizer:
    """Approximate Macenko stain normalization to a fixed H&E target."""

    def __init__(self, Io: float = 240.0, alpha: float = 1.0, beta: float = 0.15) -> None:
        self.Io = Io
        self.alpha = alpha
        self.beta = beta

    def __call__(self, image: Image.Image) -> Image.Image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
        h, w, _ = rgb.shape
        try:
            od = _rgb_od(rgb, self.Io)
            stain, status = _macenko_matrix(od, self.alpha, self.beta)
            dens = np.linalg.lstsq(stain.T, od.reshape((-1, 3)).T, rcond=None)[0]
            max_c = np.percentile(dens, 99, axis=1)
            max_c[max_c < 1e-6] = 1.0
            dens = dens / max_c[:, None] * _TARGET_MAX_C[:, None]
            od_norm = (_TARGET_HE.T @ dens).T
            out = self.Io * np.exp(-od_norm)
            out = np.clip(out, 0, 255).reshape((h, w, 3)).astype(np.uint8)
            _record(status)
            return Image.fromarray(out)
        except Exception as exc:
            _record("exception")
            logger.debug("Macenko exception (%s); returning unnormalized image", exc)
            return image.convert("RGB")
