# Sound Effect Agent

This agent follows the requested four-step flow:

1. First prompt: watch the video and output `start_hook`, `transition`, and `end_etf` nodes.
2. Rule filter: keep only valid node types, confidence >= `--min-confidence`, and limits of 1 start hook, 1 end ETF, and 3 transitions.
3. Second prompt: match each kept node to `function`, `acoustic_form`, `style`, and `intensity`.
4. Asset recall: retrieve concrete rows from `library/sfx_library.csv`.

## Run

Put keys in `sound_effect_agent/.env`, for example:

```bash
GEMINI_API_KEY=...
# or GPT5_API_KEY=...
# Optional, useful on office network:
GPT5_BASE_URL=https://aidp-i18ntt-sg.byteintl.net/api/modelhub/online/v2/crawl
GEMINI_BASE_URL=https://aidp-i18ntt-sg.byteintl.net/api/modelhub/online/v2/crawl
```

Then run with a model-readable video URL:

```bash
cd sound_effect_agent
python3 add_sfx.py "https://example.com/video.mp4"
```

For a local video path, upload it first:

```bash
cd sound_effect_agent
python3 add_sfx.py ./input.mp4
```

The default output is:

```text
sound_effect_agent/runs/latest_result.json
```

The current version recalls sound assets and writes JSON. It does not mix the final video yet.

By default, the second prompt extracts one frame per filtered node and sends those images with the node JSON. Use `--no-frame-context` to disable that.

## Render And Upload

Render top recalled SFX over the original video/audio:

```bash
python3 -m sound_effect_agent.run_agent "https://example.com/video.mp4" \
  --render \
  --render-output sound_effect_agent/runs/output_with_sfx.mp4 \
  --summary
```

Upload after render:

```bash
python3 -m sound_effect_agent.run_agent "https://example.com/video.mp4" \
  --render \
  --upload-result \
  --summary
```

The renderer copies the original video stream, keeps the original audio at its original level, and mixes in the selected SFX with intensity-aware volume. The audio track must be re-encoded to contain the added SFX, but the original audio is not lowered, limited, or dynamically processed.

## Prompt Pipeline Tests

Run both updated prompt schemes for the same video and write separate JSON outputs:

```bash
cd sound_effect_agent
python3 test_prompt_pipelines.py "https://example.com/video.mp4" \
  --output-dir runs/prompt_pipeline_tests
```

Run a specific pipeline:

```bash
python3 run_agent.py "https://example.com/video.mp4" \
  --pipeline three_stage \
  --output runs/three_stage_result.json \
  --summary

python3 run_agent.py "https://example.com/video.mp4" \
  --pipeline integrated \
  --output runs/integrated_result.json \
  --summary
```

The default library is `library/sfx_library.csv`. All SFX assets are local files under `library/assets/`.
