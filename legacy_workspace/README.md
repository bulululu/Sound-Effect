# 🎬 视频音效编辑器

一个简单易用的工具，用于给视频添加音效。现在支持 AI 生成自定义音效！

## 📦 音效库

- **388个音效** 来自两个音效库 (tts-sound-effects + my-sound-library)
- **AI 音效生成** 使用 Stable Audio 3 生成自定义音效
- **按分类整理**：交通工具、人物声音、动物声音、武器战斗、魔法特效、日常物品、成功提示、点击选择、滑动过渡、消除破碎、环境音效、开场音效、结束音效、其他、AI生成
- **统一中文命名格式**：成功.mp3、打字.mp3、雨声环境.mp3、咖啡馆环境.mp3...

## 🛠️ 主要工具

| 工具 | 功能 | 使用方式 |
|------|------|----------|
| `search_sounds.py` | 🎵 交互式搜索音效 | `python3 search_sounds.py` |
| `editor.py` | 🎬 添加音效到视频（配置文件） | 编辑 `config.json` 后运行 |
| `extract_clips.py` | ✂️ 提取原始视频片段 | `python3 extract_clips.py` |
| `generate_sound.py` | 🤖 AI 生成自定义音效 | `python3 generate_sound.py` |

## 📂 目录结构

```
Sound-Effect/
├── videos/                     # 视频文件
│   ├── input.mp4              # 原始视频
│   └── output_with_sounds.mp4 # 处理后视频
│
├── sound-library/             # 🎵 音效库 (388个，按分类)
│   ├── 交通工具/
│   ├── 人物声音/
│   ├── 动物声音/
│   ├── 武器战斗/
│   ├── 魔法特效/
│   ├── 日常物品/
│   ├── 成功提示/
│   ├── 点击选择/
│   ├── 滑动过渡/
│   ├── 消除破碎/
│   ├── 环境音效/
│   ├── 开场音效/
│   ├── 结束音效/
│   ├── AI生成/                # 🤖 AI生成的音效
│   └── 其他/
│
├── sounds/                    # 临时音效
├── sound-index.json           # 音效索引 (可搜索)
├── config.json                # 配置文件
├── requirements.txt           # 依赖包
└── generate_sound.py          # AI 音效生成脚本
```

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 1. 🤖 生成 AI 音效（新增！）

#### 交互式模式
```bash
python3 generate_sound.py
```

#### 命令行模式
```bash
# 基本使用
python3 generate_sound.py "数字翻动声"

# 指定时长
python3 generate_sound.py "按钮点击声" --duration 3

# 指定输出文件
python3 generate_sound.py "金币掉落声" -o my_coin_sound.wav

# 直接添加到音效库
python3 generate_sound.py "魔法特效" --add-to-library --category "魔法特效"
```

#### 参数说明
- `prompt`: 音效描述提示词（必需）
- `--duration, -d`: 音效时长（秒），默认5秒
- `--output, -o`: 输出文件路径
- `--steps, -s`: 扩散步数，默认8
- `--cfg, -c`: CFG scale，默认1.0
- `--add-to-library, -l`: 添加到音效库
- `--category`: 音效库分类，默认"AI生成"

#### 音效提示词示例
- `"数字快速翻动，计数器增加"`
- `"按钮点击，清脆的 UI 音效"`
- `"金币掉落，清脆的金属声"`
- `"魔法咒语施放，幻想风格音效"`
- `"物体滑动，平滑过渡音效"`
- `"爆炸声效，冲击力强"`
- `"环境音效，咖啡馆背景音"`

### 2. 搜索音效

```bash
python3 search_sounds.py
```

交互式搜索，找到你想要的音效文件名。

### 3. 使用配置文件添加音效

编辑 `config.json`，填入音效文件名和时间点，然后运行：

```bash
python3 editor.py
```

### 4. 提取片段

```bash
python3 extract_clips.py
```

## 📝 配置文件示例

```json
{
  "input_video": "videos/input.mp4",
  "output_video": "videos/output_with_sounds.mp4",
  "sound_effects": [
    {
      "name": "数字翻动声",
      "file": "成功.mp3",
      "time": 5.0
    },
    {
      "name": "滑动声",
      "file": "流水.mp3",
      "time": 6.2
    },
    {
      "name": "AI生成音效",
      "file": "AI生成/my_coin_sound.wav",
      "time": 10.0
    }
  ]
}
```

## 🔍 搜索音效

- 查看 `sound-index.json` 获取完整列表
- 按分类查看 `sound-library/` 子目录
- 使用搜索功能查找特定音效

## 🎵 关于 Stable Audio 3

Stable Audio 3 是 Stability AI 推出的快速潜在扩散模型，专为音效生成设计：

- **速度快**：在 H200 GPU 上 < 2秒，MacBook Pro M4 上 < 几秒
- **可变长度**：支持生成任意时长的音频
- **高质量**：训练于 127万+ 音频样本

更多信息：[stabilityai/stable-audio-3-small-sfx](https://huggingface.co/stabilityai/stable-audio-3-small-sfx)

---

✨ 享受编辑视频！
