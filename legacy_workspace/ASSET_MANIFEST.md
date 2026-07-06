# Sound Effect Project Asset Manifest

This project is organized around repeatable video SFX workflows.

## Top-Level Layout

- `inputs/`: original source videos with descriptive names.
- `outputs/`: rendered videos grouped by campaign or product.
- `generated_sfx/`: generated and cut sound effects grouped by source/model/workflow.
- `analysis_frames/`: extracted frames and contact sheets used for timing analysis.
- `bgm/`: generated or selected background music assets.
- `references/`: external reference videos/audio used for style analysis.
- `sound-library/`: reusable local SFX library. Keep this directory structure stable.
- `videos/`: legacy sample files for the original config-driven editor.

## Source Videos

- `inputs/source_01_ai_app_demo.mp4`
- `inputs/source_02_xtrend.mp4`
- `inputs/source_03_yape.mp4`
- `inputs/source_04_shilajit.mp4`
- `inputs/source_05_dating_app.mp4`
- `inputs/source_06_remote_work.mp4`
- `inputs/source_07_product_event.mp4`
- `inputs/source_08_beauty_serum.mp4`

## Main Output Groups

- `outputs/mahjong_blast/`
- `outputs/ai_app/`
- `outputs/xtrend/`
- `outputs/yape/`
- `outputs/shilajit/`
- `outputs/dating_app/`
- `outputs/remote_work/`
- `outputs/product_event/`
- `outputs/beauty_serum/`

## Renamed Source Mapping

- `tiktok_source.mp4` -> `inputs/source_01_ai_app_demo.mp4`
- `tiktok_source_2.mp4` -> `inputs/source_02_xtrend.mp4`
- `tiktok_source_3.mp4` -> `inputs/source_03_yape.mp4`
- `tiktok_source_4.mp4` -> `inputs/source_04_shilajit.mp4`
- `tiktok_source_5.mp4` -> `inputs/source_05_dating_app.mp4`
- `tiktok_source_6.mp4` -> `inputs/source_06_remote_work.mp4`
- `tiktok_source_7.mp4` -> `inputs/source_07_product_event.mp4`
- `tiktok_source_8.mp4` -> `inputs/source_08_beauty_serum.mp4`

## Notes For Future Agents

- New downloaded source videos should be saved under `inputs/`.
- New analysis frames should be saved under `analysis_frames/<slug>/`.
- New generated raw SFX should be saved under `generated_sfx/<slug>_<provider>/`.
- New cut/mixed SFX should be saved under `generated_sfx/<slug>_<provider>_cut/`.
- Final rendered videos should be saved under `outputs/<slug>/`.
- Keep legacy scripts in the repository root unless they are refactored together.
