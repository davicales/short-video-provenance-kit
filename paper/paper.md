---
title: 'short-video-provenance-kit: Flip-Resistant Perceptual Hashing, Wrapper Crop Estimation, and Overlay Triage for Short-Form Video'
tags:
  - Python
  - computer vision
  - video provenance
  - perceptual hashing
  - short-form video
authors:
  - name: Hieu Nguyen
    orcid: 0009-0002-1370-0658
    affiliation: 1
affiliations:
  - name: Independent Researcher, Vietnam
    index: 1
date: 27 December 2026
bibliography: paper.bib
---

# Summary

`short-video-provenance-kit` (`svpk`) is a lightweight, dependency-minimal Python library and command-line interface designed to audit, deduplicate, and triage short-form video frames and OCR overlay annotations. It implements:

1. **Dual-orientation 64-bit perceptual hashing** (`dHash`, `dHash_flip`, `aHash`, and numpy-only DCT `pHash`) to catch trivial horizontal mirror-flip re-uploads that evade unflipped hashing.
2. **Active content bounding-box estimation** (`estimate_content_box`) that detects uniform wrapper cards and letterbox borders, returning both retained content-area fractions and ready-to-use FFmpeg `crop=` filters.
3. **Rule-based spatial OCR overlay triage** (`triage_overlays`) grounded in the empirical findings of *ShortVideoMeta-58K* [@nguyen2026shortvideometa], classifying detected boxes into `none`, `top_banner` (crop), `bottom_banner` (lower-band remediation), or fatal discards (`center_fatal`, `multi_region_fatal`, `excessive_area_fatal`).
4. **Multi-offset video fingerprinting** (`audit-video`) sampling 25%, 50%, and 75% temporal positions via `ffmpeg`/`ffprobe`.

# Statement of Need

Researchers constructing short-form video benchmarks or moderation pipelines frequently encounter repackaged clips wrapped inside static social-media cards, cluttered with bottom-aligned subtitle bars, or horizontally mirrored to bypass naive duplicate checks. Heavy deep-learning video-embedding stacks are expensive for independent researchers and unnecessary for deterministic pre-filtering. `svpk` provides an interpretable, CPU-only, MIT-licensed baseline requiring only `numpy` and `pillow`.

# References
