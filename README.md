# short-video-provenance-kit (`svpk`)

[![CI](https://github.com/davicales/short-video-provenance-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/davicales/short-video-provenance-kit/actions/workflows/ci.yml)

Minimal Python CLI and library (`numpy`, `pillow`) for short-form video deduplication under horizontal mirror flips, wrapper/letterbox crop estimation, and spatial OCR overlay triage.

Derived from [ShortVideoMeta-58K](https://github.com/davicales/shortvideometa-58k) by Hieu Nguyen ([ORCID: `0009-0002-1370-0658`](https://orcid.org/0009-0002-1370-0658)).

## Empirical Baselines
- Unflipped 64-bit `dHash` gives median Hamming distance **`30.0 / 64` bits** on horizontally mirrored re-uploads (random baseline: `32`).
- Reposted clips in the audited set keep a median **`57.9%` active content area** (~40% decorative wrapper borders).
- OCR overlays cluster near the bottom band (median `center_y = 0.8913`), so simple band-based triage filters out bottom-third captions without dropping clips that have clean upper frames.

## Install
```bash
pip install -e ".[dev]"
```

## CLI Usage
```bash
# Direct or horizontal mirror-flip comparison
svpk compare frame_a.jpg frame_b.jpg --threshold 10

# Active content box & FFmpeg crop filter
svpk crop wrapped_frame.jpg

# Classify normalized OCR boxes JSON into keep / mask / crop / discard
svpk triage boxes.json

# Sample 25%/50%/75% offsets via ffmpeg/ffprobe
svpk audit-video clip.mp4
```

## Python API
```python
from PIL import Image
from svpk import compare_flip_invariant, estimate_content_box, triage_overlays, OverlayBox

res = compare_flip_invariant(Image.open("a.jpg"), Image.open("b.jpg"))
crop = estimate_content_box(Image.open("wrapped.jpg"))
triage = triage_overlays([OverlayBox(center_y=0.90, area=0.019, score=0.85)])
```

## Tests
```bash
pytest -v
```

## License
MIT License. Copyright (c) 2026-2027 Hieu Nguyen (`0009-0002-1370-0658`).
