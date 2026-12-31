import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance

from svpk import (
    OverlayBox,
    compare_flip_invariant,
    compute_ahash,
    compute_dhash,
    compute_dhash_pair,
    compute_phash,
    estimate_content_box,
    hamming_hex,
    triage_overlays,
)
from svpk.cli import main as cli_main
from svpk.core import audit_video_frames


def _asymmetric_frame(w: int = 160, h: int = 240) -> Image.Image:
    rng = np.random.default_rng(42)
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    # Strong left-right asymmetric gradient + textured block so mirror flip differs sharply
    arr[:, :, 0] = np.linspace(0, 240, w, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(20, 200, h, dtype=np.uint8)[:, None]
    arr[20:100, 10:60, :] = rng.integers(0, 255, (80, 50, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_mirror_flip_detection() -> None:
    orig = _asymmetric_frame()
    mirrored = orig.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    h_raw, h_flip = compute_dhash_pair(orig)
    assert hamming_hex(h_raw, h_flip) > 15, "Asymmetric frame should break naive dHash under flip"
    res = compare_flip_invariant(orig, mirrored, threshold=10)
    assert res["verdict"] == "mirror_flip_duplicate"
    assert res["distance_mirror"] <= 2


def test_direct_duplicate_detection() -> None:
    orig = _asymmetric_frame()
    res = compare_flip_invariant(orig, orig.copy(), threshold=10)
    assert res["verdict"] == "direct_duplicate"
    assert res["distance_direct"] == 0


def test_estimate_content_box_wrapper() -> None:
    core = _asymmetric_frame(120, 120)
    canvas = Image.new("RGB", (200, 260), color=(245, 245, 245))
    canvas.paste(core, (40, 70))
    info = estimate_content_box(canvas)
    assert 0.25 <= info["area_retained_frac"] <= 0.35
    assert info["ffmpeg_crop_filter"].startswith("crop=")


def test_triage_overlays_rules() -> None:
    assert triage_overlays([])["region"] == "none"
    assert triage_overlays([OverlayBox(center_y=0.90, area=0.02, score=0.8)])["action"] == "lower_band_mask"
    assert triage_overlays([OverlayBox(center_y=0.10, area=0.02, score=0.8)])["action"] == "crop_top"
    assert triage_overlays([OverlayBox(center_y=0.50, area=0.02, score=0.8)])["action"] == "discard"
    assert triage_overlays([
        OverlayBox(center_y=0.10, area=0.02, score=0.8),
        OverlayBox(center_y=0.90, area=0.02, score=0.8),
    ])["region"] == "multi_region_fatal"
    assert triage_overlays([OverlayBox(center_y=0.90, area=0.25, score=0.8)])["region"] == "excessive_area_fatal"


def test_ahash_and_phash_stability() -> None:
    orig = _asymmetric_frame()
    bright = ImageEnhance.Brightness(orig).enhance(1.25)
    assert len(compute_ahash(orig)) == 16
    assert len(compute_phash(orig)) == 16
    assert hamming_hex(compute_phash(orig), compute_phash(bright)) <= 4
    mirrored = orig.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert hamming_hex(compute_phash(orig), compute_phash(mirrored)) > 10


def test_negative_and_boundary_inputs() -> None:
    img = _asymmetric_frame()
    with pytest.raises(ValueError, match="hash_size"):
        compute_dhash(img, hash_size=3)
    with pytest.raises(ValueError, match="hash_size"):
        compute_dhash(img, hash_size=17)
    with pytest.raises(ValueError, match="equal length"):
        hamming_hex("abcd", "ab")
    with pytest.raises(ValueError, match="equal length"):
        hamming_hex("", "")
    with pytest.raises(FileNotFoundError):
        audit_video_frames("nonexistent_video_file_12345.mp4")


def test_uniform_frame_and_low_confidence_overlays() -> None:
    solid = Image.new("RGB", (100, 100), color=(30, 30, 30))
    box = estimate_content_box(solid)
    assert box["box_xyxy"] == [0, 0, 100, 100]
    assert box["area_retained_frac"] == 1.0
    assert box["wrapper_area_frac"] == 0.0

    # Low-score or zero-area boxes should be filtered out cleanly
    res = triage_overlays([
        OverlayBox(center_y=0.50, area=0.05, score=0.2),
        OverlayBox(center_y=0.50, area=0.0, score=0.95),
    ])
    assert res == {"region": "none", "action": "keep", "box_count": 0, "total_area": 0.0}


def test_distinct_frames_verdict() -> None:
    a = _asymmetric_frame(160, 240)
    b = Image.fromarray(np.flipud(np.asarray(a)), mode="RGB")
    res = compare_flip_invariant(a, b, threshold=8)
    assert res["verdict"] == "distinct"
    assert res["distance_min"] > 8


def test_cli_compare_crop_and_triage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fa = tmp_path / "a.png"
    fb = tmp_path / "b.png"
    boxes_json = tmp_path / "boxes.json"

    img_a = _asymmetric_frame()
    img_a.save(fa)
    img_a.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(fb)
    boxes_json.write_text(json.dumps([{"center_y": 0.89, "area": 0.02, "score": 0.9}]), encoding="utf-8")

    assert cli_main(["compare", str(fa), str(fb), "--threshold", "10"]) == 0
    out_cmp = json.loads(capsys.readouterr().out)
    assert out_cmp["verdict"] == "mirror_flip_duplicate"

    assert cli_main(["crop", str(fa)]) == 0
    out_crop = json.loads(capsys.readouterr().out)
    assert out_crop["ffmpeg_crop_filter"].startswith("crop=")

    assert cli_main(["triage", str(boxes_json)]) == 0
    out_tri = json.loads(capsys.readouterr().out)
    assert out_tri["region"] == "bottom_banner"
    assert out_tri["action"] == "lower_band_mask"
