"""
Core algorithms for Short-Video Provenance Kit (svpk).

Includes:
  1. 64-bit difference hash (dHash) with horizontal mirror-flip invariance.
  2. Active content bounding-box estimator against uniform wrapper/letterbox borders.
  3. Spatial OCR overlay triage (none / lower-band / top crop / fatal obstruction).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from PIL import Image


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a hex-encoded difference hash (default 64-bit for hash_size=8)."""
    if hash_size < 4 or hash_size > 16:
        raise ValueError("hash_size must be between 4 and 16")
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(val)
    hex_len = (hash_size * hash_size + 3) // 4
    return f"{bits:0{hex_len}x}"


def compute_dhash_pair(image: Image.Image, hash_size: int = 8) -> tuple[str, str]:
    """Return (dhash_original, dhash_horizontal_flip)."""
    raw = compute_dhash(image, hash_size=hash_size)
    flipped = compute_dhash(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), hash_size=hash_size)
    return raw, flipped


def hamming_hex(a: str, b: str) -> int:
    """Bitwise Hamming distance between two equal-length hex digests."""
    a_clean, b_clean = a.strip().lower(), b.strip().lower()
    if len(a_clean) != len(b_clean) or not a_clean:
        raise ValueError("Hashes must be non-empty strings of equal length")
    return (int(a_clean, 16) ^ int(b_clean, 16)).bit_count()


def compare_flip_invariant(
    image_a: Image.Image,
    image_b: Image.Image,
    threshold: int = 10,
    hash_size: int = 8,
) -> dict:
    """Compare two frames robustly against horizontal mirror-flip re-uploads."""
    ha_raw, ha_flip = compute_dhash_pair(image_a, hash_size=hash_size)
    hb_raw = compute_dhash(image_b, hash_size=hash_size)
    d_direct = hamming_hex(ha_raw, hb_raw)
    d_mirror = hamming_hex(ha_flip, hb_raw)
    min_dist = min(d_direct, d_mirror)
    if d_direct <= threshold:
        match = "direct_duplicate"
    elif d_mirror <= threshold:
        match = "mirror_flip_duplicate"
    else:
        match = "distinct"
    return {
        "dhash_a": ha_raw,
        "dhash_a_flip": ha_flip,
        "dhash_b": hb_raw,
        "distance_direct": d_direct,
        "distance_mirror": d_mirror,
        "distance_min": min_dist,
        "threshold": threshold,
        "verdict": match,
    }


def estimate_content_box(
    image: Image.Image,
    border_std_threshold: float = 16.0,
) -> dict:
    """Estimate active video frame box inside uniform wrappers or letterbox bars."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    row_std = arr.std(axis=(1, 2))
    col_std = arr.std(axis=(0, 2))
    active_rows = np.where(row_std > border_std_threshold)[0]
    active_cols = np.where(col_std > border_std_threshold)[0]
    if len(active_rows) == 0 or len(active_cols) == 0:
        x1, y1, x2, y2 = 0, 0, w, h
    else:
        y1, y2 = int(active_rows[0]), int(active_rows[-1]) + 1
        x1, x2 = int(active_cols[0]), int(active_cols[-1]) + 1
    cw, ch = x2 - x1, y2 - y1
    area_retained = round((cw * ch) / float(w * h), 4) if w * h else 1.0
    return {
        "width": w,
        "height": h,
        "box_xyxy": [x1, y1, x2, y2],
        "crop_size": [cw, ch],
        "area_retained_frac": area_retained,
        "wrapper_area_frac": round(1.0 - area_retained, 4),
        "ffmpeg_crop_filter": f"crop={cw}:{ch}:{x1}:{y1}",
    }


@dataclass(frozen=True)
class OverlayBox:
    """Normalized OCR/watermark detection box in [0, 1] vertical coordinates."""
    center_y: float
    area: float
    score: float = 1.0


def compute_ahash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a hex-encoded average hash (aHash)."""
    gray = image.convert("L").resize((hash_size, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    bits = 0
    for val in (arr >= arr.mean()).flatten():
        bits = (bits << 1) | int(val)
    hex_len = (hash_size * hash_size + 3) // 4
    return f"{bits:0{hex_len}x}"


def _dct_1d(x: np.ndarray) -> np.ndarray:
    n = x.shape[-1]
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    basis = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    basis[0, :] *= np.sqrt(1.0 / n)
    basis[1:, :] *= np.sqrt(2.0 / n)
    return x @ basis.T


def compute_phash(image: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Compute a dependency-free 64-bit DCT perceptual hash (pHash, numpy-only)."""
    img_size = hash_size * highfreq_factor
    gray = np.asarray(
        image.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    dct_2d = _dct_1d(_dct_1d(gray).T).T
    low = dct_2d[:hash_size, :hash_size].flatten()
    med = float(np.median(low[1:]))
    bits = 0
    for val in (low > med):
        bits = (bits << 1) | int(val)
    hex_len = (hash_size * hash_size + 3) // 4
    return f"{bits:0{hex_len}x}"


def audit_video_frames(video_path: str, offsets: tuple[float, ...] = (0.25, 0.50, 0.75)) -> dict:
    """
    Sample relative-offset frames from a local video via ffmpeg/ffprobe and return
    multi-offset (dHash, dHash_flip, pHash) fingerprints plus active content box estimates.
    """
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must be installed on PATH for audit_video_frames")
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video not found: {vp}")
    dur_raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(vp)],
        text=True,
    ).strip()
    duration = float(dur_raw)
    frames_out = []
    with tempfile.TemporaryDirectory() as tmp:
        for off in offsets:
            t_sec = max(0.0, min(duration - 0.05, duration * off))
            fp = Path(tmp) / f"f_{int(off * 100)}.png"
            subprocess.check_call(
                ["ffmpeg", "-y", "-ss", f"{t_sec:.3f}", "-i", str(vp), "-frames:v", "1", "-loglevel", "error", str(fp)]
            )
            with Image.open(fp) as im:
                d_raw, d_flip = compute_dhash_pair(im)
                p_raw = compute_phash(im)
                box = estimate_content_box(im)
                frames_out.append({
                    "offset": off,
                    "timestamp_sec": round(t_sec, 3),
                    "dhash": d_raw,
                    "dhash_flip": d_flip,
                    "phash": p_raw,
                    "area_retained_frac": box["area_retained_frac"],
                    "ffmpeg_crop_filter": box["ffmpeg_crop_filter"],
                })
    return {"video": vp.name, "duration_sec": round(duration, 3), "frames": frames_out}


def triage_overlays(
    boxes: Iterable[OverlayBox],
    *,
    min_score: float = 0.5,
    top_band: float = 0.22,
    bottom_band: float = 0.75,
    max_salvage_area: float = 0.15,
) -> dict:
    """
    Classify overlay spatial severity using thresholds aligned with ShortVideoMeta-58K:
      - none: no valid boxes
      - top_banner: removable via top crop
      - bottom_banner: maskable / lower-band remediation
      - center_fatal / multi_region_fatal / excessive_area_fatal: recommend discard
    """
    valid = [b for b in boxes if b.score >= min_score and b.area > 0]
    if not valid:
        return {"region": "none", "action": "keep", "box_count": 0, "total_area": 0.0}

    total_area = round(sum(b.area for b in valid), 5)
    if total_area > max_salvage_area:
        return {"region": "excessive_area_fatal", "action": "discard", "box_count": len(valid), "total_area": total_area}

    has_top = any(b.center_y <= top_band for b in valid)
    has_mid = any(top_band < b.center_y < bottom_band for b in valid)
    has_bot = any(b.center_y >= bottom_band for b in valid)

    regions_hit = int(has_top) + int(has_mid) + int(has_bot)
    if has_mid:
        return {"region": "center_fatal", "action": "discard", "box_count": len(valid), "total_area": total_area}
    if regions_hit >= 2:
        return {"region": "multi_region_fatal", "action": "discard", "box_count": len(valid), "total_area": total_area}
    if has_bot:
        return {"region": "bottom_banner", "action": "lower_band_mask", "box_count": len(valid), "total_area": total_area}
    return {"region": "top_banner", "action": "crop_top", "box_count": len(valid), "total_area": total_area}
