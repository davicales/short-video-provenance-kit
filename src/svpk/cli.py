"""Command-line interface for short-video-provenance-kit (svpk)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from .core import (
    OverlayBox,
    audit_video_frames,
    compare_flip_invariant,
    estimate_content_box,
    triage_overlays,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="svpk", description="Short-Video Provenance & Wrapper Audit CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare", help="Compare two frames with flip-invariant dHash")
    p_cmp.add_argument("frame_a", type=Path)
    p_cmp.add_argument("frame_b", type=Path)
    p_cmp.add_argument("--threshold", type=int, default=10)

    p_crop = sub.add_parser("crop", help="Estimate active content region inside wrapper/letterbox borders")
    p_crop.add_argument("frame", type=Path)
    p_crop.add_argument("--border-std", type=float, default=16.0)

    p_vid = sub.add_parser("audit-video", help="Extract multi-offset fingerprints & crop ratios from a video via ffmpeg")
    p_vid.add_argument("video", type=Path)

    p_tri = sub.add_parser("triage", help="Classify OCR overlay boxes JSON into salvage/discard action")
    p_tri.add_argument("boxes_json", type=Path, help='JSON list of {"center_y": float, "area": float, "score": float}')

    args = parser.parse_args(argv)
    if args.cmd == "compare":
        with Image.open(args.frame_a) as ia, Image.open(args.frame_b) as ib:
            out = compare_flip_invariant(ia, ib, threshold=args.threshold)
    elif args.cmd == "crop":
        with Image.open(args.frame) as img:
            out = estimate_content_box(img, border_std_threshold=args.border_std)
    elif args.cmd == "audit-video":
        out = audit_video_frames(str(args.video))
    else:
        raw = json.loads(args.boxes_json.read_text(encoding="utf-8"))
        boxes = [OverlayBox(center_y=float(x["center_y"]), area=float(x["area"]), score=float(x.get("score", 1.0))) for x in raw]
        out = triage_overlays(boxes)

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
