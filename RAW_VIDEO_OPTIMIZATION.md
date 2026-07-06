# Raw Video Optimization Plan

## Fixed Goal

Build a repeatable one-click workflow that takes every video in:

`/Users/bytedance/Documents/trae_projects/Sound-Effect/videos_raw`

and produces a better, more polished derivative video for each source file.

The goal is not to showcase a specific skill. Skills, ffmpeg, DaVinci Resolve,
LLM review, subtitles, TTS, music, and sound design are tools. The stable goal
is always:

**每一个 raw 视频进去，每一个优化版视频出来，并且质量更好、可复用、可检查。**

## Non-Negotiable Principles

1. Source files are read-only.
2. Every output must map back to exactly one input video unless a later stage
   explicitly creates compilations.
3. Do not silently delete content. If a step cuts footage, it must record what
   was removed and why.
4. Preserve useful original audio. Enhancement layers may be added, but the
   original media should not be destructively changed.
5. Prefer small, verifiable improvements over vague "AI magic".
6. Each stage must produce artifacts that can be inspected: reports, manifests,
   frame previews, subtitles, edit plans, or final videos.
7. If an external API, model, TTS service, or DaVinci Resolve integration is
   required, stop and ask for configuration instead of faking success.

## What "Optimize" Means

Optimization can include multiple levels. We should not jump to the hardest
level first.

### Level 1: Technical Polish

- Normalize resolution and frame rate for short-form vertical delivery.
- Re-encode to reliable H.264/AAC.
- Improve loudness consistency.
- Apply conservative contrast, saturation, and sharpening.
- Preserve full duration.

This level is deterministic and safe. It is the current baseline.

### Level 2: Structural Cleanup

- Remove obvious dead air, long static starts, black frames, and broken tails.
- Detect low-information sections.
- Keep a cut log for every removed range.
- Preserve meaning and product claims.

This requires per-video analysis before cutting.

### Level 3: Caption And Text Enhancement

- Transcribe speech when allowed.
- Add readable burned-in subtitles.
- Optionally add short hook text, section labels, CTA, or product labels.
- Keep text grounded in visible or spoken content.

This needs an ASR/transcription path or user-provided subtitles.

### Level 4: Creative Re-Edit

- Reorder clips inside a single source video when it improves pacing.
- Add zooms, reframes, jump cuts, B-roll-style holds, or beat-synced cuts.
- Add music or sound design only with authorization.
- Produce a human-readable edit blueprint before rendering.

This is where DaVinci AutoEdit Agent or a similar editing pipeline becomes
useful.

### Level 5: DaVinci Resolve Timeline

- Create Resolve projects/timelines from approved edit blueprints.
- Verify actual timeline writes, gaps, repeats, source ranges, and render
   settings.
- Use this only after Resolve/MCP or Resolve Python API is configured.

## Current State

Already completed:

- Installed `davinci-autoedit-agent`, `viral-video-writer`, and
  `davinci-resolve-editor`.
- Scanned the raw video directory.
- Created Level 1 optimized outputs in:

`/Users/bytedance/Documents/trae_projects/Sound-Effect/videos_optimized`

- Created run artifacts in:

`/Users/bytedance/Documents/trae_projects/Sound-Effect/runs/davinci-raw-video-optimization`

Current limitation:

- Full DaVinci timeline automation is not configured yet.
- `check_setup.py` currently fails because `python-dotenv` is missing.
- No ASR/TTS/LLM API path has been confirmed for captions or creative analysis.

## Execution Roadmap

### Step 1: Freeze The Batch Contract

Deliverable:

- One command or script that processes every file in `videos_raw`.
- Output directory is predictable.
- A CSV maps each source to each output.
- Original files remain unchanged.

Verification:

- Input count equals output count.
- Every output probes successfully with ffprobe.
- Every output has expected resolution, frame rate, codec, and duration policy.

### Step 2: Add Per-Video Review Artifacts

Deliverable:

- Contact sheets or sampled frames for each video.
- Metadata manifest with duration, resolution, audio presence, and size.
- A simple quality report per video.

Verification:

- Every source video has review frames.
- The report identifies obvious issues such as black frames, no audio, wrong
  aspect ratio, very long static sections, or low resolution.

### Step 3: Implement Safe Auto-Cleanup

Deliverable:

- Optional trimming of only obvious bad ranges:
  black starts, silent/blank tails, frozen frame sections, or long idle gaps.
- A cut log per video.

Verification:

- No output is created without a cut log.
- Removed ranges are visible in the report.
- If confidence is low, the video is left uncut.

### Step 4: Add Captions When Speech Exists

Deliverable:

- Transcription artifacts.
- Burned-in subtitles or sidecar `.srt`.
- Subtitle style suitable for vertical social video.

Verification:

- Captions do not cover important product/UI content.
- Text is readable on mobile.
- Captions are grounded in transcript, not invented.

### Step 5: Add Creative Enhancement

Deliverable:

- Per-video edit blueprint describing pacing, reframes, text overlays, audio
  policy, and output target.
- Rendered enhanced video from the approved blueprint.

Verification:

- Blueprint exists before render.
- Render matches the blueprint.
- The output is clearly better than Level 1 without losing the original message.

### Step 6: Optional DaVinci Resolve Integration

Deliverable:

- Resolve project/timeline per video or per batch.
- Verified timeline audit report.

Verification:

- Resolve is actually connected.
- Project and timeline names are read back.
- Timeline item counts, source ranges, gaps, and render settings are verified.

## What I Need From You

Only when we move beyond Level 1, I may need:

1. Whether outputs should be TikTok/Reels vertical only, or also landscape.
2. Whether videos may be shortened automatically.
3. Whether subtitles are required.
4. Whether music/sound effects may be added.
5. Whether you want DaVinci Resolve timeline files, or only final MP4 outputs.
6. API choices if we need transcription, vision analysis, TTS, or remote models.

If you do not answer these yet, the safe default is:

- vertical MP4 output;
- keep original duration;
- no invented captions;
- no added music;
- source files untouched;
- produce reports and ask before destructive-looking creative cuts.

## Immediate Next Step

Turn the current Level 1 batch into a reusable script, then add Step 2 review
reports. After that, use the reports to decide which Level 2 cleanup rules are
safe enough to automate.
