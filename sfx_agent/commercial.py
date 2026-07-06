from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .models import AudioAnalysis


PREFERRED_SFX_CATEGORIES = (
    "Premium UI Pop",
    "Glass Tick",
    "Digital Click",
    "Soft Confirmation Chime",
    "Premium Tap",
    "Menu Reveal",
    "Interface Transition",
    "Feature Highlight",
    "Subtle Notification",
    "Success Confirmation",
)

CAUTIOUS_SFX_CATEGORIES = (
    "Light Whoosh",
    "Soft Sweep",
    "Gentle Riser",
)

FORBIDDEN_SFX_TERMS = (
    "Trailer Impact",
    "Epic Boom",
    "Cinematic Hit",
    "Heavy Bass Drop",
    "Explosion",
    "Action Trailer Sound",
    "Aggressive Hit",
)

MAX_ELEVENLABS_SFX_TEXT_CHARS = 430


# ---- 统一的关键词表：每张表 = {分类: (关键词, ...)} ----
# 关键词匹配规则：前后必须是非字母数字字符（或字符串边界），不区分大小写。
# 中文关键词直接子串匹配 —— 中文没有空格。

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Success Confirmation": ("success", "checkout", "purchase", "order", "cta", "complete", "\u4e0b\u5355", "\u8d2d\u4e70"),
    "Menu Reveal": ("menu", "list", "expand", "drawer", "panel", "\u5217\u8868", "\u5c55\u5f00"),
    "Interface Transition": ("transition", "swipe", "slide", "page", "screen", "\u8f6c\u573a", "\u5207\u6362", "\u6ed1\u5165"),
    "Feature Highlight": ("feature", "benefit", "selling", "badge", "highlight", "\u5356\u70b9", "\u529f\u80fd", "\u4eae\u70b9"),
    "Glass Tick": ("price", "offer", "coupon", "discount", "\u4ef7\u683c", "\u4f18\u60e0", "\u6298\u6263", "\u5238"),
    "Premium Tap": ("tap", "touch", "product", "material", "\u70b9\u51fb", "\u89e6\u78b0", "\u5546\u54c1", "\u4ea7\u54c1"),
    "Digital Click": ("button", "click", "app", "ui", "screen", "\u6309\u94ae", "\u5c4f\u5e55"),
    "Subtle Notification": ("notification", "message", "alert", "\u6d88\u606f", "\u63d0\u9192"),
}

MATERIAL_KEYWORDS: dict[str, tuple[str, ...]] = {
    "wet liquid": ("paint", "wet", "liquid", "water", "splash", "\u55b7", "\u6c34", "\u6db2\u4f53"),
    "glass screen": ("glass", "screen", "phone", "ui", "app", "\u624b\u673a", "\u5c4f\u5e55"),
    "paper label": ("paper", "card", "label", "price", "coupon", "\u7eb8", "\u6807\u7b7e", "\u4ef7\u683c", "\u5238"),
    "soft fabric": ("fabric", "cloth", "jacket", "pants", "clothes", "\u5e03\u6599", "\u8863\u670d", "\u88e4"),
    "thin plastic packaging": ("plastic", "package", "bag", "\u5305\u88c5", "\u5851\u6599"),
    "small metal": ("metal", "zipper", "clasp", "\u91d1\u5c5e", "\u62c9\u94fe"),
}

ACTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "price reveal": ("price", "offer", "discount", "coupon", "\u4ef7\u683c", "\u4f18\u60e0", "\u6298\u6263"),
    "tap": ("tap", "click", "button", "press", "\u70b9\u51fb", "\u6309\u94ae"),
    "transition": ("transition", "swipe", "slide", "\u8f6c\u573a", "\u6ed1\u5165"),
    "visual reveal": ("reveal", "appear", "pop-in", "\u5f39\u51fa", "\u51fa\u73b0", "\u4eae\u76f8"),
    "fashion movement": ("walk", "turn", "pose", "jacket", "\u8d70", "\u8f6c\u8eab"),
}

# 商业价值评分用的分类 —— 每个分类命中时加多少分
VALUE_CATEGORIES_SCORES = [
    ("Premium Tap", 1.0),
    ("Glass Tick", 1.0),
    ("Feature Highlight", 0.9),
    ("Digital Click", 0.8),
    ("Interface Transition", 0.8),
]

FORBIDDEN_LOWER = tuple(term.lower() for term in FORBIDDEN_SFX_TERMS)
PREFERRED_LOWER = {term.lower(): term for term in PREFERRED_SFX_CATEGORIES}
CAUTIOUS_LOWER = {term.lower(): term for term in CAUTIOUS_SFX_CATEGORIES}


def _word_match(text: str, keyword: str) -> bool:
    """判断 keyword 是否在 text 中以"词"形式出现。
    ASCII 关键词按"非字母数字边界"匹配；中文关键词按子串匹配。
    """
    if not text or not keyword:
        return False
    lowered = text.lower()
    kw = keyword.lower()
    # 纯 ASCII → 按词边界匹配；含非 ASCII（中文）→ 直接子串匹配
    if kw.isascii():
        return re.search(r"(?:^|[^a-z0-9])" + re.escape(kw) + r"(?:$|[^a-z0-9])", lowered) is not None
    return kw in lowered


def _any_match(text: str, keywords: tuple[str, ...]) -> bool:
    return any(_word_match(text, kw) for kw in keywords)


def _match_category(text: str, mapping: dict[str, tuple[str, ...]]) -> str:
    for name, keywords in mapping.items():
        if _any_match(text, keywords):
            return name
    return ""


@dataclass
class CommercialDecision:
    score: float
    priority: str
    intensity: float
    category: str
    justification: str
    passed: bool
    reason: str


def normalize_priority(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"high", "medium", "low"}:
        return text
    return "medium"


def normalize_intensity(value: Any, default: float = 0.5) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    return max(0.0, min(0.7, number))


def normalize_category(value: Any, event_text: str = "") -> str:
    text = str(value or "").strip()
    lowered = text.lower()
    if lowered in PREFERRED_LOWER:
        return PREFERRED_LOWER[lowered]
    if lowered in CAUTIOUS_LOWER:
        return CAUTIOUS_LOWER[lowered]

    combined = f"{lowered} {event_text.lower()}"
    # 按 PREFERRED_SFX_CATEGORIES 的顺序匹配，保证优先级稳定
    for name in PREFERRED_SFX_CATEGORIES:
        keywords = CATEGORY_KEYWORDS.get(name, ())
        if _any_match(combined, keywords):
            return name
    return "Premium UI Pop"


def contains_forbidden_sound(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    for term in FORBIDDEN_LOWER:
        if _word_match(lowered, term):
            return True
    return False


def sanitize_forbidden_sound(text: str, replacement: str = "Premium UI Pop") -> str:
    clean = text
    for term in FORBIDDEN_SFX_TERMS:
        clean = clean.replace(term, replacement)
        clean = clean.replace(term.lower(), replacement)
    return clean


def commercial_value_decision(raw: dict[str, Any], event_text: str) -> CommercialDecision:
    priority = normalize_priority(raw.get("priority"))
    intensity = normalize_intensity(raw.get("intensity"), default=0.55 if priority == "high" else 0.45)
    category = normalize_category(raw.get("sfx_category") or raw.get("sfx_name"), event_text)
    justification = str(
        raw.get("value_justification")
        or raw.get("why_effective")
        or raw.get("expected_perceptual_effect")
        or ""
    ).strip()

    dimensions = raw.get("value_scores") if isinstance(raw.get("value_scores"), dict) else {}
    score = 0.0
    for key in (
        "improves_product_quality",
        "improves_rhythm",
        "improves_information_delivery",
        "captures_attention",
        "improves_conversion",
    ):
        score += _truthy_score(dimensions.get(key))

    lowered = event_text.lower()

    # 用统一表做商业词评分
    for name, points in VALUE_CATEGORIES_SCORES:
        if _any_match(lowered, CATEGORY_KEYWORDS.get(name, ())):
            score += points

    if justification:
        score += 0.6
    if priority == "high":
        score += 0.8
    elif priority == "low":
        score -= 0.4

    if contains_forbidden_sound(event_text):
        return CommercialDecision(score, priority, intensity, category, justification, False, "forbidden SFX style requested")
    if score <= 0.0:
        return CommercialDecision(score, priority, intensity, category, justification, False, "no commercial value dimension passed")
    if priority == "low" and score < 1.6:
        return CommercialDecision(score, priority, intensity, category, justification, False, "low-priority event has weak commercial value")
    return CommercialDecision(score, priority, intensity, category, justification, True, "passed commercial value gate")


def _truthy_score(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        lowered = str(value).strip().lower()
        if lowered in {"true", "yes", "high", "strong", "present"}:
            return 1.0
        if lowered in {"false", "no", "low", "weak", "absent", ""}:
            return 0.0
        return 0.5
    return max(0.0, min(1.0, number))


def low_priority_has_quiet_window(audio: AudioAnalysis, start: float, minimum_seconds: float = 0.5) -> bool:
    if not audio.has_audio:
        return True
    for region in audio.quiet_regions:
        if region.start <= start <= region.end and region.end - region.start >= minimum_seconds:
            return True
    return False


def prompt_with_commercial_style(prompt: str, category: str, intensity: float, event_text: str) -> str:
    target = _single_effect_target(prompt, category, event_text)
    details = [_intensity_detail(intensity)]
    if "beat_sync" in event_text.lower():
        details.append("no sustain, sharp transient only")
    details.append("close-mic, dry, isolated Foley, no room reverb, no music, no voice")
    return fit_elevenlabs_prompt(f"{target}. {', '.join(details)}.")


def fit_elevenlabs_prompt(text: str, max_chars: int = MAX_ELEVENLABS_SFX_TEXT_CHARS) -> str:
    clean = sanitize_forbidden_sound(text)
    clean = re.sub(r"\[[^\]]+\]", " ", clean)
    clean = re.sub(r"\b(Instruments|Sound Analogy|Scene Context|Duration|Chinese|中文简介)\s*:", " ", clean, flags=re.I)
    clean = re.sub(r"\s+", " ", clean).strip(" .")
    if len(clean) <= max_chars:
        return clean + "."

    sentences = [part.strip(" .") for part in re.split(r"(?<=[.!?])\s+", clean) if part.strip(" .")]
    shortened = []
    for sentence in sentences:
        candidate = ". ".join(shortened + [sentence]).strip()
        if len(candidate) + 1 > max_chars:
            break
        shortened.append(sentence)
    if shortened:
        return ". ".join(shortened).rstrip(".") + "."
    return clean[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" .,") + "."


# ---- 针对每个 SFX 类别的"默认音效描述"兜底 ----
CATEGORY_DEFAULT_PROMPT = {
    "Glass Tick": "{material or 'small glass'} tick for {action or 'a price or offer reveal'}, crisp and close-mic",
    "Digital Click": "dry glass-screen button click for {action or 'a UI tap'}, tiny haptic tick, clean finger contact",
    "Soft Confirmation Chime": "soft two-note confirmation chime for {action or 'a successful CTA'}, gentle warm bell decay",
    "Menu Reveal": "small menu reveal for {action or 'a list opening'}, soft paper flick plus one UI landing tick",
    "Interface Transition": "short interface transition for {action or 'a screen change'}, clean swipe and single landing tick",
    "Feature Highlight": "subtle feature highlight tick for {action or 'a product benefit reveal'}, glass and paper texture",
    "Subtle Notification": "subtle notification tick for {action or 'a message reveal'}, light digital tone, short tail",
    "Success Confirmation": "clean success confirmation chime for {action or 'a purchase or signup moment'}, gentle bright tail",
    "Premium Tap": "{material or 'close-mic product'} tap for {action or 'a product touch'}, tactile and dry",
}

DEFAULT_PROMPT_FALLBACK = "{material or 'premium UI'} pop for {action or 'a visual reveal'}, short clean transient"


def _single_effect_target(prompt: str, category: str, event_text: str) -> str:
    clean = sanitize_forbidden_sound(" ".join(prompt.strip().split()))
    clean = _drop_review_text(clean)
    clean = _remove_negative_style_text(clean)
    clean = clean.strip(" .")
    if clean and not _looks_like_review_or_multi_effect(clean):
        return _trim_to_phrase(clean, 260)

    material = _match_category(event_text, MATERIAL_KEYWORDS)
    action = _match_category(event_text, ACTION_KEYWORDS)

    template = CATEGORY_DEFAULT_PROMPT.get(category, DEFAULT_PROMPT_FALLBACK)
    # 把 {material or '...'} 和 {action or '...'} 替换为实际内容
    if material:
        template = re.sub(r"\{material[^}]*\}", material, template)
    if action:
        template = re.sub(r"\{action[^}]*\}", action, template)
    # 未命中的占位保留为默认英文短语
    template = re.sub(r"\{material or ['\"]([^'\"]+)['\"]\}", r"\1", template)
    template = re.sub(r"\{action or ['\"]([^'\"]+)['\"]\}", r"\1", template)
    return template


def _drop_review_text(text: str) -> str:
    for marker in ("[中文简介]", "中文简介", "Scene Context:", "用于广告", "Used at the moment"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text


def _remove_negative_style_text(text: str) -> str:
    text = re.sub(r"\b(no|without)\s+(loud|voice|music|aggressive|trailer|explosion)[^,.]*", "", text, flags=re.I)
    text = re.sub(r"\bclean premium commercial style[^,.]*", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text)


def _looks_like_review_or_multi_effect(text: str) -> bool:
    lowered = text.lower()
    if len(text) > 300:
        return True
    if any(bad in lowered for bad in ("foley bed", "sound bed", "ambience bed", "audio bed")):
        return True
    if any(bad in lowered for bad in ("instruments:", "sound analogy:", "scene context:", "duration:", "\u4e2d\u6587")):
        return True
    return lowered.count(" then ") >= 1 or lowered.count(",") >= 5


def _trim_to_phrase(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0].rstrip(" .,")


def _intensity_detail(intensity: float) -> str:
    if intensity < 0.4:
        return "subtle, delicate, low intensity"
    if intensity > 0.65:
        return "clear and present, medium intensity"
    return "restrained, medium-soft intensity"


def decision_report_entry(raw: dict[str, Any], decision: CommercialDecision, status: str, reason: str) -> dict[str, Any]:
    entry = asdict(decision)
    entry.update(
        {
            "event_id": raw.get("event_id"),
            "start": raw.get("start"),
            "duration": raw.get("duration"),
            "priority_raw": raw.get("priority"),
            "intensity_raw": raw.get("intensity"),
            "category_raw": raw.get("sfx_category") or raw.get("sfx_name"),
            "event_text_snippet": (str(raw.get("label") or "") + " | " + str(raw.get("why_effective") or ""))[:220],
            "status": status,
            "reason": reason,
        }
    )
    return entry
