# Sample Diagnosis: video_02.mp4

## Source Role

`video_02.mp4` is a long-form vertical talking-head ad. It already contains
Korean title text and subtitles. The main issue is not technical quality alone;
the source is too long for a polished short-form ad.

## Observed Structure

- `0-19s`: talking-head problem setup and credibility.
- `19-24s`: mechanism / body visual inserts.
- `24-45s`: explanation continues, mostly talking-head.
- `45-53s`: evidence / chart / result insert.
- `53-68s`: before-after visuals and proof.
- `68-71s`: ending / confirmation.

Detected scene-change anchors:

- `19.21s`
- `21.25s`
- `23.88s`
- `44.75s`
- `50.88s`
- `52.79s`
- `57.67s`
- `62.46s`
- `68.13s`

Detected audio pauses are short, roughly `0.36-0.52s`, so silence removal alone
is not enough to improve the edit.

## What A Better Version Needs

For this sample, a high-quality one-click enhancement should create a compressed
short-form ad rather than preserve the full 71 seconds.

Recommended structure:

| Beat | Source Range | Purpose |
| --- | ---: | --- |
| Hook | `0-4s` | Keep the big promise and speaker credibility. |
| Problem | `10-14s` | Keep one clear reason the viewer should care. |
| Mechanism | `19-24s` | Show the body/mechanism insert instead of more talking-head. |
| Proof | `44.7-53s` | Keep chart/result evidence. |
| Transformation | `57.6-68.5s` | Keep before-after visuals. |
| End | `68.5-71.4s` | Keep final confirmation/CTA if visually useful. |

Target duration:

- Aggressive short ad: `24-30s`
- Safer content-preserving cut: `32-38s`

## Automation Rule Implications

The second dry-run should add a `short_ad_compression` plan for long vertical
ad videos:

1. If duration is over `45s`, do not simply preserve duration.
2. Detect scene-change anchors.
3. Keep the first hook segment.
4. Preserve visual evidence segments after major scene changes.
5. Prefer non-talking-head inserts when available.
6. Keep before-after / result / CTA sections near the end.
7. Produce an edit blueprint before rendering.

## Not Yet Safe To Automate

- Inventing new captions or claims.
- Translating existing Korean text without a transcription/translation path.
- Adding music or sound effects without authorization.
- Removing middle talking-head sections solely from silence detection.

## Proposed Next Pipeline Feature

Add a second dry-run mode:

`--strategy short-ad`

This mode should still avoid rendering at first. It should output a per-video
edit blueprint with multiple source ranges instead of only one continuous
source-in/source-out range.
