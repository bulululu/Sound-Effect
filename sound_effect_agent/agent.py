from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from .effect_library import EffectLibrary
from .llm_client import AzureChatClient, DEFAULT_GEMINI_MODEL, DEFAULT_GPT_MODEL, load_env, parse_json_array, parse_json_object


NODE_LIMITS = {"start_hook": 1, "end_etf": 1, "transition": 3}
MIN_CONFIDENCE = 0.55
INDUSTRIES = [
    "Professional Services", "Non-Mobile Gaming", "Home Decor & Furniture", "Marketplace Retail",
    "Mobile Gaming", "Pharmaceutical", "Other Travel", "Public and Non-Profit Services",
    "Online Travel Agencies", "Fintech", "Cinema", "Subscription Based",
    "Online to Offline Software", "Other Commerce", "Consumer Computer Communication Electronics",
    "Apparel & Accessories", "Aftermarket", "Social Software", "Dining & Catering Services",
    "Medical Instrument", "Real Estate Services", "Preschool Education", "Hotels",
    "Hospitals and Healthcare Service Providers", "Energy", "Degree Education", "Manufacturer",
    "Traditional Banks/Credit Cards", "Beauty & Care", "Mother Baby & Pets", "Primary Sectors",
    "Mini Series", "Airlines", "Dealership", "Other Telecommunications", "Chemicals",
]


FIRST_ROUND_PROMPT = """你是一个短广告视频结构分析助手。请观看输入视频，并识别适合添加音效的关键节点，同时判断视频主行业和敏感标记。

当前只允许识别三类节点：
1. start_hook：视频开头第一个具有明显抓注意力价值的节点，通常位于0~1.5秒
2. end_etf：视频结尾用于CTA、品牌收束、优惠落点或end frame停留的节点，通常位于最后0.5~2秒
3. transition：视频中值得用音效强调的转场节点，包括硬切、运动转场、卡片切换、字幕整页切换、明显卖点切换

请严格遵守以下规则：
- 整个视频最多输出 1 个 start_hook
- 整个视频最多输出 1 个 end_etf
- transition 最多输出 3 个
- 只输出值得强调的节点，不要过度打点
- 如果某类节点不存在，可以不输出
- primary_industry 必须从行业枚举中选择 1 个；识别不确定时填 Other Commerce
- sensitive 表示该视频是否应使用更克制、更稳妥、更中性的音效策略
- sensitive = true 的触发条件：医疗/医药/金融/教育/公共服务相关，或疾病、疗效、金融风险、医疗建议、儿童健康、事故伤亡，或医生/专家/新闻播报/高级静默沉浸风格
- 时间戳使用秒，保留两位小数
- 输出必须是 JSON object，不要输出任何额外解释

行业枚举：
Professional Services, Non-Mobile Gaming, Home Decor & Furniture, Marketplace Retail, Mobile Gaming, Pharmaceutical, Other Travel, Public and Non-Profit Services, Online Travel Agencies, Fintech, Cinema, Subscription Based, Online to Offline Software, Other Commerce, Consumer Computer Communication Electronics, Apparel & Accessories, Aftermarket, Social Software, Dining & Catering Services, Medical Instrument, Real Estate Services, Preschool Education, Hotels, Hospitals and Healthcare Service Providers, Energy, Degree Education, Manufacturer, Traditional Banks/Credit Cards, Beauty & Care, Mother Baby & Pets, Primary Sectors, Mini Series, Airlines, Dealership, Other Telecommunications, Chemicals

输出字段要求：
- primary_industry
- sensitive
- nodes：节点列表，每个节点包含 timestamp、node_type、confidence、reason

reason 需简短说明为什么该位置属于该节点类型。"""


SECOND_ROUND_PROMPT = """你是一个短广告音效匹配助手。已知视频中存在若干已识别节点，请根据节点类型、节点位置和画面特征，为每个节点匹配合适的音效标签。

当前音效标签体系如下：
- function: hook（开头抓注意） / transition（转场切换） / end（结尾收束）
- acoustic_form: impact（冲击落点） / hit（短促击打） / whoosh（划过转场） / rise（上扬铺垫） / fall（下落收束） / pop（轻弹弹出） / click（点击触发） / ding（提示铃声） / glitch（数字扰动） / sweep（扫频过渡） / sparkle（闪亮点缀） / lock（确认锁定）
- style: promo（促销感） / tech（科技感） / lifestyle（生活感） / premium（高级感） / clean（干净克制） / cute（轻快可爱）
- intensity: light（轻） / medium（中） / strong（强）
- duration: xs / short / medium
- tail: dry / short_tail / long_tail
- voice_conflict: low / medium / high

匹配规则：
- start_hook 节点优先匹配 hook 类音效
- end_etf 节点优先匹配 end 类音效
- transition 节点优先匹配 transition 类音效
- acoustic_form 最多返回 2 个
- style 最多返回 2 个
- 只给出最合适的一组标签组合，不要返回多个冲突方案
- 输出必须是 JSON 数组，不要输出额外解释

对于每个节点，请输出：
- timestamp
- node_type
- sfx_match.function
- sfx_match.acoustic_form
- sfx_match.style
- sfx_match.intensity
- sfx_match.duration
- sfx_match.tail
- sfx_match.voice_conflict
- reason"""


ADAPTATION_PROMPT = """你是一个短广告视频结构分析助手。请观看输入视频，并判断该视频是否适合添加音效。

音效优化的目标不是增加音效数量，而是在合适的视频、合适的节点下，通过音效增强用户注意力、重点感知和节奏表达。如果视频本身不适合添加音效，则不要添加。

当前只考虑三类可能适合加音效的节点：
1. start_hook：视频开头第一个具有明显抓注意力价值的节点，通常位于0~1.5秒
2. transition：视频中值得用音效强调的转场节点，包括硬切、运动转场、卡片切换、字幕整页切换、明显卖点切换
3. end_etf：视频结尾用于CTA、品牌收束、优惠落点或end frame停留的节点，通常位于最后0.5~2秒

请严格遵守以下原则：
- 合适性优先于数量，宁缺毋滥
- fit_node_types 可以为空
- 最终判断结果可以是 skip_sfx
- 不追求节点类型覆盖，不得为了覆盖 start_hook、transition 或 end_etf 而强行判断为适合
- 如果音效存在抢夺口播信息、破坏信任感、干扰观看体验、削弱高级感或与原有音频冲突等风险，则应判断为不适合

请完成以下任务：
## Step 1：按时间顺序进行视频片段拆解
请按视频时间顺序，概括视频的主要片段结构。关注主体/产品、字幕或大标题切换、镜头/动作/构图变化、结尾CTA/品牌/优惠/end frame、人声或环境声密度。

## Step 2：加音效适配性判断及依据
若视频存在明确可强化节点，且加音效大概率能增强节奏、结构或表达，则输出 add_sfx；若视频结构平、节点弱、依靠音乐光影镜头语言营造情绪、BGM节奏强或加音效干扰风险更高，则输出 skip_sfx。

## Step 3：识别视频行业与 sensitive 标记
请基于视频整体内容，输出该视频的主行业标签 primary_industry 和敏感标记 sensitive。

行业枚举：
Professional Services, Non-Mobile Gaming, Home Decor & Furniture, Marketplace Retail, Mobile Gaming, Pharmaceutical, Other Travel, Public and Non-Profit Services, Online Travel Agencies, Fintech, Cinema, Subscription Based, Online to Offline Software, Other Commerce, Consumer Computer Communication Electronics, Apparel & Accessories, Aftermarket, Social Software, Dining & Catering Services, Medical Instrument, Real Estate Services, Preschool Education, Hotels, Hospitals and Healthcare Service Providers, Energy, Degree Education, Manufacturer, Traditional Banks/Credit Cards, Beauty & Care, Mother Baby & Pets, Primary Sectors, Mini Series, Airlines, Dealership, Other Telecommunications, Chemicals

primary_industry 必须从行业枚举中选择 1 个；识别不确定时填 Other Commerce。
sensitive = true 的触发条件：医疗/医药/金融/教育/公共服务相关，或疾病、疗效、金融风险、医疗建议、儿童健康、事故伤亡，或医生/专家/新闻播报/高级静默沉浸风格。

输出必须是 JSON object，不要输出任何额外解释。

输出字段：
- decision：add_sfx 或 skip_sfx
- confidence：0~1
- primary_industry
- sensitive
- summary
- video_breakdown：列表，每个片段包含 start_time、end_time、content_summary
- fit_node_types：可选 start_hook、transition、end_etf
- style_hint：可选 promo、tech、lifestyle、premium、clean、cute
- max_voice_conflict：low、medium、high
- reason"""


NODE_DETECTION_PROMPT = """你是一个短广告视频结构分析助手。请观看输入视频，并识别适合添加音效的关键节点，同时判断视频主行业和敏感标记。

音效打点的目标不是尽可能多地找节点，而是识别真正值得被音效强化的关键时刻。只有当某个时间点对注意力、节奏感、信息切换或结尾收束具有明确价值时，才应输出为节点。

当前只允许识别三类节点：
1. start_hook：视频开头第一个具有明显抓注意力价值的节点，通常位于0~1.5秒
2. end_etf：视频结尾用于CTA、品牌收束、优惠落点或end frame停留的节点，通常位于最后0.5~2秒
3. transition：视频中值得用音效强调的转场节点，包括硬切、运动转场、卡片切换、字幕整页切换、明显卖点切换

原则：
- 只输出值得强调的节点，不要过度打点
- start_hook、transition、end_etf 都可以为空
- 不追求节点类型覆盖，不得强行输出
- 节点附近口播非常密集且加音效大概率干扰时，谨慎输出
- primary_industry 必须从行业枚举中选择 1 个；识别不确定时填 Other Commerce
- sensitive 表示该视频是否应使用更克制、更稳妥、更中性的音效策略
- sensitive = true 的触发条件：医疗/医药/金融/教育/公共服务相关，或疾病、疗效、金融风险、医疗建议、儿童健康、事故伤亡，或医生/专家/新闻播报/高级静默沉浸风格

规则：
- start_hook 最多 1 个
- end_etf 最多 1 个
- transition 最多 3 个
- 时间戳使用秒，保留两位小数
- 输出必须是 JSON object，不要输出任何额外解释

行业枚举：
Professional Services, Non-Mobile Gaming, Home Decor & Furniture, Marketplace Retail, Mobile Gaming, Pharmaceutical, Other Travel, Public and Non-Profit Services, Online Travel Agencies, Fintech, Cinema, Subscription Based, Online to Offline Software, Other Commerce, Consumer Computer Communication Electronics, Apparel & Accessories, Aftermarket, Social Software, Dining & Catering Services, Medical Instrument, Real Estate Services, Preschool Education, Hotels, Hospitals and Healthcare Service Providers, Energy, Degree Education, Manufacturer, Traditional Banks/Credit Cards, Beauty & Care, Mother Baby & Pets, Primary Sectors, Mini Series, Airlines, Dealership, Other Telecommunications, Chemicals

输出字段：
- primary_industry
- sensitive
- nodes：节点列表，每个节点包含 timestamp、node_type、confidence、reason"""


SFX_MATCH_PROMPT = """你是一个短广告音效标签匹配助手。已知视频中存在若干已识别节点，请根据节点类型、节点位置和画面特征，为每个节点匹配合适的音效标签。

当前音效标签体系如下：
- function: hook / transition / end
- acoustic_form: impact / hit / whoosh / rise / fall / pop / click / ding / glitch / sweep / sparkle / lock
- style: promo / tech / lifestyle / premium / clean / cute
- intensity: light / medium / strong
- duration: xs / short / medium
- tail: dry / short_tail / long_tail
- voice_conflict: low / medium / high

匹配规则：
- start_hook 节点优先匹配 function = hook
- end_etf 节点优先匹配 function = end
- transition 节点优先匹配 function = transition
- acoustic_form 最多返回 2 个
- style 最多返回 2 个
- 如果节点附近口播较密或人声重要，优先选择 voice_conflict 更低、duration 更短、tail 更干净的标签
- 只给出最合适的一组标签组合，不要返回多个冲突方案
- 不要输出具体音效素材标识
- 输出必须是 JSON 数组，不要输出额外解释

对于每个节点，请输出：
- timestamp
- node_type
- sfx_match.function
- sfx_match.acoustic_form
- sfx_match.style
- sfx_match.intensity
- sfx_match.duration
- sfx_match.tail
- sfx_match.voice_conflict
- reason"""


INTEGRATED_PROMPT = """你是一名Tiktok广告视频的音效优化专家，擅长基于视频画面、字幕、口播、节奏、风格和广告目标，为视频在最合适的时间戳节点选择合适的短促音效。

任务目标：音效优化不是增加音效数量，而是在合适的视频、合适的节点下通过音效增强用户注意力、重点感知和点击意愿。

最高原则：
- 合适性优先于数量，宁缺毋滥；如果广告质量已经足够高，则不要再添加
- start_hook、middle_highlight、end_cta 均可为空
- 最终音效数量可以为 0 个
- 不追求片段类型覆盖，不得强行添加
- 如果音效会抢口播、破坏信任感、干扰观看体验、削弱高级感或与原有音频冲突，则不添加

请完成：
1. 按时间顺序拆解视频片段
2. 判断是否适合添加额外音效
3. 如果适合，识别音效添加节点

片段类型：
- start_hook：开头强抓注意力节点，通常前3秒，最多1个
- end_cta：结尾CTA、品牌收束、优惠落点或end frame，通常最后3秒，最多1个
- middle_highlight：除开头和结尾外，值得强调的转场、卖点、核心利益点、强字幕、按钮/App操作，最多3个

节点时间戳必须卡在触发画面出现的那一帧，避免音效早于触发点。

行业枚举：
Professional Services, Non-Mobile Gaming, Home Decor & Furniture, Marketplace Retail, Mobile Gaming, Pharmaceutical, Other Travel, Public and Non-Profit Services, Online Travel Agencies, Fintech, Cinema, Subscription Based, Online to Offline Software, Other Commerce, Consumer Computer Communication Electronics, Apparel & Accessories, Aftermarket, Social Software, Dining & Catering Services, Medical Instrument, Real Estate Services, Preschool Education, Hotels, Hospitals and Healthcare Service Providers, Energy, Degree Education, Manufacturer, Traditional Banks/Credit Cards, Beauty & Care, Mother Baby & Pets, Primary Sectors, Mini Series, Airlines, Dealership, Other Telecommunications, Chemicals

输出必须是 JSON object，不要输出任何额外解释。字段：
- decision：add_sfx 或 skip_sfx
- confidence：0~1
- reason
- primary_industry：必须从行业枚举中选择 1 个；识别不确定时填 Other Commerce
- sensitive：boolean，表示是否需要更克制、更稳妥、更中性的音效策略
- video_breakdown：列表，每项包含 segment_type、start_time、end_time、visual、change、text_or_speech、camera_motion、pacing、emotion、marketing_role
- nodes：列表，每项包含 timestamp、node_type、confidence、reason。node_type 只能为 start_hook、transition、end_etf；middle_highlight 请映射为 transition，end_cta 请映射为 end_etf。"""


class SoundEffectAgent:
    def __init__(
        self,
        library_csv: Path,
        work_dir: Path,
        node_model: str = DEFAULT_GEMINI_MODEL,
        match_model: str = DEFAULT_GPT_MODEL,
        min_confidence: float = MIN_CONFIDENCE,
        recall_limit: int = 3,
        use_frame_context: bool = True,
        pipeline_mode: str = "two_stage",
    ) -> None:
        load_env(work_dir / ".env")
        self.library = EffectLibrary(library_csv)
        self.work_dir = work_dir
        node_base_url = os.environ.get("GEMINI_BASE_URL") or os.environ.get("LLM_BASE_URL")
        node_api_version = os.environ.get("GEMINI_API_VERSION") or os.environ.get("LLM_API_VERSION")
        match_base_url = os.environ.get("GPT5_BASE_URL") or os.environ.get("LLM_BASE_URL")
        match_api_version = os.environ.get("GPT5_API_VERSION") or os.environ.get("LLM_API_VERSION")
        self.node_client = AzureChatClient(node_model, base_url=node_base_url, api_version=node_api_version)
        self.match_client = AzureChatClient(match_model, base_url=match_base_url, api_version=match_api_version)
        self.min_confidence = min_confidence
        self.recall_limit = recall_limit
        self.use_frame_context = use_frame_context
        self.pipeline_mode = pipeline_mode

    def run(self, video_url: str, output_path: Path | None = None, frame_source: Path | None = None) -> dict:
        total_start = time.monotonic()
        timings = {}
        source_path = None
        video_duration = None
        if self.use_frame_context:
            started = time.monotonic()
            source_path = ensure_source_video(
                video_url,
                frame_source or video_cache_dir(video_url, self.work_dir / "runs" / "frame_cache") / "source.mp4",
            )
            timings["source_download_s"] = elapsed(started)
            started = time.monotonic()
            video_duration = probe_duration(source_path)
            timings["probe_duration_s"] = elapsed(started)
        adaptation = None
        integrated = None
        video_profile = default_video_profile()
        if self.pipeline_mode == "three_stage":
            started = time.monotonic()
            adaptation = self.analyze_adaptation(video_url)
            video_profile = extract_video_profile(adaptation)
            timings["adaptation_prompt_s"] = elapsed(started)
            timings["suitability_judgment_s"] = timings["adaptation_prompt_s"]
            if adaptation.get("decision") == "skip_sfx":
                raw_nodes = []
                timings["node_detection_prompt_s"] = 0.0
            else:
                started = time.monotonic()
                detection = self.detect_nodes(video_url)
                video_profile = detection["video_profile"]
                raw_nodes = detection["nodes"]
                timings["node_detection_prompt_s"] = elapsed(started)
        elif self.pipeline_mode == "integrated":
            started = time.monotonic()
            integrated = self.analyze_integrated(video_url)
            video_profile = extract_video_profile(integrated)
            timings["integrated_prompt_s"] = elapsed(started)
            timings["suitability_judgment_s"] = timings["integrated_prompt_s"]
            raw_nodes = [] if integrated.get("decision") == "skip_sfx" else integrated.get("nodes", [])
        else:
            timings["suitability_judgment_s"] = 0.0
            started = time.monotonic()
            detection = self.detect_nodes(video_url)
            video_profile = detection["video_profile"]
            raw_nodes = detection["nodes"]
            timings["node_detection_prompt_s"] = elapsed(started)
        if is_skip_sfx(adaptation, integrated):
            timings.update(
                {
                    "filter_nodes_s": 0.0,
                    "extract_frames_s": 0.0,
                    "sfx_match_prompt_s": 0.0,
                    "sfx_recall_s": 0.0,
                }
            )
            timings["agent_total_s"] = elapsed(total_start)
            payload = build_payload(
                video_url=video_url,
                video_duration=video_duration,
                pipeline_mode=self.pipeline_mode,
                timings=timings,
                adaptation=adaptation,
                integrated=integrated,
                video_profile=video_profile,
                raw_nodes=raw_nodes,
                filtered_nodes=[],
                frame_paths=[],
                sfx_matches=[],
                result=[],
            )
            if output_path:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return payload
        started = time.monotonic()
        filtered_nodes = filter_nodes(raw_nodes, self.min_confidence, max_timestamp=video_duration)
        timings["filter_nodes_s"] = elapsed(started)
        frame_paths = []
        if self.use_frame_context and filtered_nodes:
            started = time.monotonic()
            frame_paths = extract_node_frames(source_path, filtered_nodes)
            timings["extract_frames_s"] = elapsed(started)
        else:
            timings["extract_frames_s"] = 0.0
        if filtered_nodes:
            started = time.monotonic()
            sfx_matches = normalize_sfx_matches(
                self.match_sfx(filtered_nodes, frame_paths, adaptation=adaptation, integrated=integrated, video_profile=video_profile),
                filtered_nodes,
            )
            timings["sfx_match_prompt_s"] = elapsed(started)
        else:
            sfx_matches = []
            timings["sfx_match_prompt_s"] = 0.0
        started = time.monotonic()
        result = attach_recalled_effects(sfx_matches, self.library, self.recall_limit, video_profile=video_profile)
        timings["sfx_recall_s"] = elapsed(started)
        timings["agent_total_s"] = elapsed(total_start)
        payload = build_payload(
            video_url=video_url,
            video_duration=video_duration,
            pipeline_mode=self.pipeline_mode,
            timings=timings,
            adaptation=adaptation,
            integrated=integrated,
            video_profile=video_profile,
            raw_nodes=raw_nodes,
            filtered_nodes=filtered_nodes,
            frame_paths=frame_paths,
            sfx_matches=sfx_matches,
            result=result,
        )
        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    def analyze_adaptation(self, video_url: str) -> dict:
        return create_json_object(self.node_client, [{"type": "text", "text": ADAPTATION_PROMPT}, video_part(video_url)])

    def analyze_integrated(self, video_url: str) -> dict:
        data = create_json_object(self.node_client, [{"type": "text", "text": INTEGRATED_PROMPT}, video_part(video_url)])
        data["nodes"] = normalize_integrated_nodes(data.get("nodes") or [])
        return data

    def detect_nodes(self, video_url: str) -> dict:
        prompt = NODE_DETECTION_PROMPT if self.pipeline_mode in {"three_stage", "integrated"} else FIRST_ROUND_PROMPT
        data = create_json_object(self.node_client, [{"type": "text", "text": prompt}, video_part(video_url)])
        return {
            "video_profile": extract_video_profile(data),
            "nodes": data.get("nodes") or [],
        }

    def match_sfx(
        self,
        nodes: list[dict],
        frame_paths: list[Path] | None = None,
        adaptation: dict | None = None,
        integrated: dict | None = None,
        video_profile: dict | None = None,
    ) -> list[dict]:
        if self.pipeline_mode in {"three_stage", "integrated"}:
            prompt = (
                SFX_MATCH_PROMPT
                + "\n\n视频适配/拆解上下文：\n"
                + json.dumps(adaptation or integrated or {}, ensure_ascii=False, indent=2)
                + "\n\n视频行业与敏感标记：\n"
                + json.dumps(video_profile or extract_video_profile(adaptation or integrated or {}), ensure_ascii=False, indent=2)
                + "\n\n已识别节点：\n"
                + json.dumps(nodes, ensure_ascii=False, indent=2)
            )
        else:
            prompt = (
                SECOND_ROUND_PROMPT
                + "\n\n视频行业与敏感标记：\n"
                + json.dumps(video_profile or default_video_profile(), ensure_ascii=False, indent=2)
                + "\n\n已识别节点：\n"
                + json.dumps(nodes, ensure_ascii=False, indent=2)
            )
        content = [{"type": "text", "text": prompt}]
        for index, frame_path in enumerate(frame_paths or [], start=1):
            content.append({"type": "text", "text": f"节点 {index} 的参考帧：{frame_path.name}"})
            content.append({"type": "image_url", "image_url": {"url": image_data_url(frame_path)}})
        return create_json_array(self.match_client, content)


def video_part(video_url: str) -> dict:
    return {"type": "file_url", "file_url": {"mime_type": "video/mp4", "url": video_url}}


def build_payload(
    video_url: str,
    video_duration: float | None,
    pipeline_mode: str,
    timings: dict,
    adaptation: dict | None,
    integrated: dict | None,
    video_profile: dict,
    raw_nodes: list[dict],
    filtered_nodes: list[dict],
    frame_paths: list[Path],
    sfx_matches: list[dict],
    result: list[dict],
) -> dict:
    return {
        "video_url": video_url,
        "video_duration": video_duration,
        "pipeline_mode": pipeline_mode,
        "timings": timings,
        "suitability": suitability_summary(pipeline_mode, adaptation, integrated, timings),
        "video_profile": video_profile,
        "adaptation": adaptation,
        "integrated_analysis": integrated,
        "raw_nodes": raw_nodes,
        "filtered_nodes": filtered_nodes,
        "frame_context": [str(path) for path in frame_paths],
        "sfx_matches": sfx_matches,
        "result": result,
    }


def is_skip_sfx(adaptation: dict | None, integrated: dict | None) -> bool:
    context = adaptation or integrated or {}
    return str(context.get("decision") or "").strip() == "skip_sfx"


def default_video_profile() -> dict:
    return {"primary_industry": "Other Commerce", "sensitive": False}


def extract_video_profile(data: dict | None) -> dict:
    data = data or {}
    industry = str(data.get("primary_industry") or "").strip()
    if industry not in INDUSTRIES:
        industry = "Other Commerce"
    return {
        "primary_industry": industry,
        "sensitive": parse_bool_value(data.get("sensitive")),
    }


def parse_bool_value(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "y", "t"}


def extract_node_frames(source: Path, nodes: list[dict]) -> list[Path]:
    frame_dir = source.parent
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_paths = []
    for index, node in enumerate(nodes, start=1):
        timestamp = max(0.0, float(node["timestamp"]))
        frame_path = frame_dir / f"node_{index:02d}_{timestamp:.2f}.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{timestamp:.2f}",
                "-i",
                str(source),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(frame_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        frame_paths.append(frame_path)
    return frame_paths


def download_video(video_url: str, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path
    with urllib.request.urlopen(video_url, timeout=300) as response:
        output_path.write_bytes(response.read())
    return output_path


def ensure_source_video(video_url: str, source_path: Path) -> Path:
    if source_path.exists():
        return source_path
    return download_video(video_url, source_path)


def video_cache_dir(video_url: str, root: Path) -> Path:
    digest = hashlib.sha1(video_url.encode("utf-8")).hexdigest()[:12]
    path = root / digest
    path.mkdir(parents=True, exist_ok=True)
    return path


def probe_duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        check=True,
        text=True,
        capture_output=True,
    )
    return float(result.stdout.strip())


def image_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def create_json_array(client: AzureChatClient, content: list[dict]) -> list[dict]:
    return create_json_with_retry(client, content, parse_json_array)


def create_json_object(client: AzureChatClient, content: list[dict]) -> dict:
    return create_json_with_retry(client, content, parse_json_object)


def create_json_with_retry(client: AzureChatClient, content: list[dict], parser):
    max_retries = int(os.environ.get("SFX_LLM_MAX_RETRIES", "3"))
    base_sleep = float(os.environ.get("SFX_LLM_RETRY_SLEEP", "10"))
    for attempt in range(max_retries + 1):
        raw = client.create(content)
        try:
            return parser(raw)
        except Exception:
            if attempt >= max_retries:
                raise
            time.sleep(base_sleep * (2 ** attempt))


def elapsed(started: float) -> float:
    return round(time.monotonic() - started, 3)


def filter_nodes(nodes: list[dict], min_confidence: float = MIN_CONFIDENCE, max_timestamp: float | None = None) -> list[dict]:
    valid = []
    for node in nodes:
        node_type = node.get("node_type")
        if node_type not in NODE_LIMITS:
            continue
        try:
            confidence = float(node.get("confidence", 0))
            timestamp = round(parse_timestamp(node.get("timestamp")), 2)
        except (TypeError, ValueError):
            continue
        if confidence < min_confidence:
            continue
        if max_timestamp is not None and timestamp > max_timestamp + 0.25:
            continue
        kept = dict(node)
        kept["timestamp"] = timestamp
        kept["confidence"] = confidence
        valid.append(kept)

    valid.sort(key=lambda item: (-item["confidence"], item["timestamp"]))
    selected = []
    counts = {key: 0 for key in NODE_LIMITS}
    for node in valid:
        node_type = node["node_type"]
        if counts[node_type] >= NODE_LIMITS[node_type]:
            continue
        counts[node_type] += 1
        selected.append(node)
    selected.sort(key=lambda item: item["timestamp"])
    return selected


def attach_recalled_effects(matches: list[dict], library: EffectLibrary, limit: int, video_profile: dict | None = None) -> list[dict]:
    result = []
    profile = video_profile or default_video_profile()
    for item in matches:
        match = dict(item.get("sfx_match") or {})
        enriched = dict(item)
        enriched.pop("sfx_id", None)
        enriched["recalled_effects"] = library.recall(
            match,
            limit=limit,
            primary_industry=profile.get("primary_industry", ""),
            sensitive=bool(profile.get("sensitive")),
        )
        result.append(enriched)
    return result


def normalize_sfx_matches(matches: list[dict], nodes: list[dict]) -> list[dict]:
    normalized = []
    for index, item in enumerate(matches):
        if not isinstance(item, dict):
            continue
        fallback = nodes[index] if index < len(nodes) else {}
        kept = dict(item)
        try:
            timestamp = parse_timestamp(kept.get("timestamp"))
        except (TypeError, ValueError):
            timestamp = parse_timestamp(fallback.get("timestamp"))
        kept["timestamp"] = round(timestamp, 2)
        kept.pop("sfx_id", None)
        if isinstance(kept.get("sfx_match"), dict):
            kept["sfx_match"] = {key: value for key, value in kept["sfx_match"].items() if key != "sfx_id"}
        if not kept.get("node_type") and fallback.get("node_type"):
            kept["node_type"] = fallback["node_type"]
        normalized.append(kept)
    return normalized


def suitability_summary(pipeline_mode: str, adaptation: dict | None, integrated: dict | None, timings: dict) -> dict:
    context = adaptation or integrated
    if not context:
        return {
            "enabled": False,
            "stage": "not_run",
            "decision": "not_run",
            "confidence": None,
            "reason": "two_stage pipeline does not run suitability judgment",
            "timing_s": timings.get("suitability_judgment_s", 0.0),
        }
    return {
        "enabled": True,
        "stage": "integrated_prompt" if pipeline_mode == "integrated" else "adaptation_prompt",
        "decision": str(context.get("decision") or "").strip(),
        "confidence": context.get("confidence"),
        "reason": str(context.get("reason") or context.get("summary") or "").replace("\n", " ").strip(),
        "timing_s": timings.get("suitability_judgment_s", 0.0),
    }


def normalize_integrated_nodes(nodes: list[dict]) -> list[dict]:
    normalized = []
    type_map = {"middle_highlight": "transition", "end_cta": "end_etf"}
    for node in nodes:
        if not isinstance(node, dict):
            continue
        item = dict(node)
        item["node_type"] = type_map.get(item.get("node_type"), item.get("node_type"))
        if "timestamp" not in item:
            item["timestamp"] = item.get("音效起始节点") or item.get("start_time")
        if "reason" not in item:
            item["reason"] = item.get("音效节点依据") or item.get("reason", "")
        normalized.append(item)
    return normalized


def parse_timestamp(value: object) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value or "").strip()
    if not text:
        raise ValueError("empty timestamp")
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text)
    match = re.search(r"(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2})(?:\.(\d{1,3}))?", text)
    if not match:
        raise ValueError(f"invalid timestamp: {value}")
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    millis = int((match.group(4) or "0").ljust(3, "0"))
    return hours * 3600 + minutes * 60 + seconds + millis / 1000
