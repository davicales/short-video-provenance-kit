# short-video-provenance-kit (`svpk`)

Lightweight, dependency-minimal toolkit for **short-form video provenance**, **flip-resistant perceptual deduplication**, **wrapper/letterbox crop estimation**, and **OCR overlay spatial triage**.

Derived from empirical findings in **ShortVideoMeta-58K** and the **Cross-Platform Wrapper Taxonomy** study by Hieu Nguyen ([ORCID: `0009-0002-1370-0658`](https://orcid.org/0009-0002-1370-0658)).

## Why This Exists
- Unmirrored 64-bit `dHash` yields a median Hamming distance of **`30.0 / 64` bits** under trivial horizontal flip evasion (near random expectation `32`).
- Reposted short-form videos retain a median **`57.9%` active content area** (~40% decorative wrapper borders).
- OCR overlays cluster heavily near the bottom edge (median `center_y = 0.8913`), making most flagged clips salvageable without discard.

## Install
```bash
pip install -e .
```

## Quick Usage
```bash
# Detect direct or mirror-flip near-duplicates
svpk compare frame_a.jpg frame_b.jpg --threshold 10

# Estimate active frame box & generate FFmpeg crop filter
svpk crop wrapped_frame.jpg

# Classify normalized OCR boxes JSON into keep / mask / crop / discard
svpk triage boxes.json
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
MIT License — Copyright (c) 2026 Hieu Nguyen (`0009-0002-1370-0658`).
