# SFX Agent

智能视频音效/音乐添加系统。Gemini 负责直接看视频，GPT 负责声音策略和最终规划。只添加新生成的 SFX/BGM，不主动压低、裁剪、替换或改写原视频音频。

当前分支按 `agent.md` 的商业广告 Sound Supervisor 设计重构：先判断某个时刻是否真的提升产品质感、节奏感、信息传达、用户注意力或转化，再决定是否生成音效。克制是默认策略，跳过原因会被记录下来。

## 现在的 pipeline

1. 下载/复制输入视频到 `runs/<run_id>/input.mp4`。
2. FFmpeg 分析画面切点、抽时间戳画面板。
3. 本地分析原音频：
   - `existing_audio`: 原视频已有声音区域。
   - `transient_times`: 原视频疑似已有点击、冲击、whoosh、ding 等瞬态音效。
   - `has_music`: 是否已有连续背景音乐。
4. 默认 `frames` 模式：GPT 看时间戳图板并规划。
5. `video` / `gemini-video` 模式：Gemini 直接看原视频，判断视频类型、目标和视觉时间线；GPT 结合 Gemini 结果、图板和原音频分析做最终规划。
   - Gemini 会输出 `scene_analysis`：每个 scene 相比上一个 scene 发生了什么、这一场在做什么、原视频是否已有音乐/对白/环境声/疑似音效、哪里适合加音效、哪里该留白。
   - GPT 会结合本地 scene cut、motion peak、active audio、transient evidence 做最终音效剪辑规划。
6. GPT 输出 `sfx_events` 和 `skipped_events`：
   - `sfx_events[*].value_scores` 必须说明是否提升产品质感、节奏、信息传达、注意力或转化。
   - `sfx_events[*].sfx_category` 优先使用 `Premium UI Pop`、`Glass Tick`、`Digital Click`、`Soft Confirmation Chime`、`Premium Tap`、`Menu Reveal`、`Interface Transition`、`Feature Highlight`、`Subtle Notification`、`Success Confirmation`。
   - 禁止使用 `Trailer Impact`、`Epic Boom`、`Cinematic Hit`、`Heavy Bass Drop`、`Explosion`、`Action Trailer Sound`、`Aggressive Hit`。
7. Pipeline 再跑一次商业价值门控、低优先级静音窗检查、时间冲突和预算筛选。
8. 如果 `has_music=false`，调用 ElevenLabs V2M 生成整段音乐。
9. ElevenLabs 生成 SFX，自动裁出最有效的片段。
10. 混音输出：
   - 原视频音轨作为底轨，不做 duck/volume/eq。
   - 只调整新 SFX 和新音乐的音量、淡入淡出、避让。

类型判断只作为辅助解释，不硬套模板。模型会先理解视频自身想让观众感受、理解、记住或行动什么，再决定声音策略。常见类型包括：电商/产品、应用广告、电影/电视剧切片、剧情、vlog、口播/播客、教程、新闻、体育、旅行、美食/菜谱、开箱评测、时尚美妆、健身、宠物、汽车、房产、直播切片、游戏、音乐舞蹈、meme/喜剧、ASMR、活动、纪录片等。

音效事件会保留 `sfx_type`，用于后续剪辑、质量检查和混音：

- `diegetic_foley`: 画面里真实动作本来会发生的声音，例如点击、碰撞、包装摩擦、倒水。
- `designed_effect`: 风格化或特效化的声音，用来增强冲击、趣味、戏剧性。
- `transition_effect`: 转场、镜头运动、段落桥接。
- `ui_feedback`: App、屏幕、按钮、点击反馈。
- `text_cta_accent`: 价格、优惠、卖点、CTA、品牌文字强调。
- `emotional_sweetener`: 情绪、喜剧、结果揭示等非写实甜味层。
- `rhythm_motif`: 重复动作或节奏型音效组。

## 项目结构

```text
sfx_agent/
  agent.py        # 兼容入口：python3 agent.py ...
  cli.py          # CLI 参数
  pipeline.py     # 主流程编排
  models.py       # 数据结构
  config.py       # 常量和默认模型
  video.py        # 下载、ffprobe、抽帧、原音频分析
  gemini.py       # Gemini 直接视频理解
  planner.py      # GPT 最终音频规划
  elevenlabs.py   # ElevenLabs SFX + V2M
  trimmer.py      # SFX 自动裁剪
  mixer.py        # 只叠加新音频，不改原音轨
  quality.py      # 音效质量守卫：刺耳、盖原声、听不见、卡点风险
  uploader.py     # 可选上传
```

## 环境

需要 `ffmpeg`、`ffprobe` 在 `PATH` 上。

```bash
export GPT5_API_KEY="..."
export GEMINI_API_KEY="..."
export ELEVENLABS_API_KEY="..."
```

可选：

```bash
export GPT5_BASE_URL="https://gpt-i18n.byteintl.net/gpt/openapi/online/multimodal/crawl"
export GPT5_API_VERSION="2024-03-01-preview"
export GEMINI_BASE_URL="$GPT5_BASE_URL"
export GEMINI_API_VERSION="$GPT5_API_VERSION"
```

办公网络建议：

```bash
export GPT5_BASE_URL="https://aidp-i18ntt-sg.byteintl.net/api/modelhub/online/v2/crawl"
export GEMINI_BASE_URL="https://aidp-i18ntt-sg.byteintl.net/api/modelhub/online/v2/crawl"
```

GPT 和 Gemini 都按老代码方式调用：

```python
openai.AzureOpenAI(
    azure_endpoint=BASE_URL,
    api_version=API_VERSION,
    api_key=API_KEY,
).chat.completions.create(...)
```

不要给 `BASE_URL` 手动拼 `/chat/completions` 或 `/openai/deployments/...`。

如需传 `X-TT-LOGID`：

```bash
export X_TT_LOGID="your_logid"
```

Gemini 视频输入默认使用：

```json
{"type": "file_url", "file_url": {"mime_type": "video/mp4", "url": "..."}}
```

如果你的兼容接口要求视频也走 `image_url`，设置：

```bash
export GEMINI_VIDEO_CONTENT_TYPE="image_url"
```

## 运行

从本文件夹运行：

```bash
cd /Users/bytedance/Documents/trae_projects/Sound-Effect/sfx_agent
python3 agent.py ../legacy_workspace/inputs/source_02_xtrend.mp4
```

也可以用包方式运行：

```bash
python3 -m sfx_agent ../legacy_workspace/inputs/source_02_xtrend.mp4
```

限制音效数量：

```bash
python3 agent.py input.mp4 --max-events 3
```

如果整条视频听感整体偏早/偏晚，可以毫秒级校正：

```bash
# 音效整体延后 80ms
python3 agent.py input.mp4 --sfx-offset-ms 80

# 音效整体提前 60ms
python3 agent.py input.mp4 --sfx-offset-ms -60
```

只加音效、不自动补音乐：

```bash
python3 agent.py input.mp4 --skip-music
```

让 Gemini 直接看视频，再交给 GPT 规划：

```bash
python3 agent.py "https://example.com/input.mp4" --analysis-mode video
```

如果是本地文件，直接视频模式需要提供可访问 URL：

```bash
python3 agent.py input.mp4 --analysis-mode video --video-url "https://example.com/input.mp4"
```

或者允许先上传本地视频再给 GPT：

```bash
python3 agent.py input.mp4 --analysis-mode video --upload
```

注意：GPT 不直接接视频；`--analysis-mode video` 是 Gemini 读视频，GPT 读 Gemini 的结构化结果和图板。

渲染后上传：

```bash
python3 agent.py input.mp4 --upload
```

## 输出

主要文件：

- `runs/<run_id>/video_analysis.json`
- `runs/<run_id>/gemini_analysis.json`，仅 `--analysis-mode video` 生成
- `runs/<run_id>/timeline.json`
  - `visual_read.scene_analysis` 记录逐场景理解：scene delta、scene purpose、原声状态、已有音效证据、可加音效和留白理由。
  - `visual_read.selling_points` 和 `visual_read.motion_design_notes` 记录卖点、价格/CTA/产品证明、文字/贴纸动效、转场、缩放、落点等可配音效的视觉证据。
  - `event_selection` 记录每个候选音效为什么被选中或跳过。
  - `skipped_events` 记录 GPT 或 pipeline 跳过的商业价值/调度原因。
  - `events[*].scene_id` 记录音效属于哪个 scene。
  - `events[*].sfx_type` 记录音效类型。
  - `events[*].sfx_category` / `priority` / `intensity` / `value_score` 记录商业广告策略字段。
  - `events[*].selling_point` / `events[*].motion_design` 记录该音效服务的卖点或动效。
- `runs/<run_id>/sfx_decision_report.json`
  - `selected_events` 是最终会生成并混入的事件。
  - `skipped_events` 是明确不生成的事件及原因。
  - `event_selection` 是候选筛选流水账，适合调试为什么某个点没加音效。
- `runs/<run_id>/raw_sfx/`
- `runs/<run_id>/cut_sfx/`
- `runs/<run_id>/audio_quality.json`，仅检测到质量风险时生成
- `runs/<run_id>/mix_report.json`，每个音效的实际智能混音参数
- `runs/<run_id>/music/v2m_music.mp3`
- `runs/<run_id>/output_with_added_audio.mp4`

CLI 最后会打印 JSON，里面的 `local_video` 就是最终视频路径。
