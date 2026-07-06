from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any


@dataclass
class VideoInfo:
    duration: float
    width: int
    height: int
    fps: str
    has_audio: bool


@dataclass
class AudioRegion:
    start: float
    end: float
    avg_dbfs: float
    peak_dbfs: float
    kind: str


@dataclass
class AudioAnalysis:
    has_audio: bool
    active_regions: list[AudioRegion]
    quiet_regions: list[AudioRegion]
    transient_times: list[float]
    coverage: float
    noise_floor_dbfs: float
    has_music: bool = False
    music_confidence: float = 0.0
    notes: str = ""


@dataclass
class VideoAnalysis:
    info: VideoInfo
    scene_times: list[float]
    motion_times: list[float]
    audio: AudioAnalysis
    contact_sheet: str
    contact_sheets: list[str] = field(default_factory=list)


@dataclass
class SFXEvent:
    event_id: str
    start: float
    duration: float
    label: str
    visual_trigger: str
    why_effective: str
    prompt: str
    mix_gain: float = 1.0
    generated_seconds: float = 5.0
    scene_id: str = ""
    sfx_type: str = ""
    selling_point: str = ""
    motion_design: str = ""
    sound_role: str = ""
    sync_point: str = ""
    action_type: str = ""
    sound_source_material: str = ""
    layer_intent: str = ""
    sfx_category: str = ""
    value_justification: str = ""
    priority: str = "medium"
    intensity: float = 0.5
    value_score: float = 0.0
    metadata: dict | None = None


@dataclass
class MusicPlan:
    description: str
    tags: list[str]
    mix_gain: float


@dataclass
class AgentResult:
    decision: str
    local_video: str | None
    uploaded_url: str | None
    uploaded_vid: str | None
    run_dir: str
    events: list[dict[str, Any]]
    music: dict[str, Any] | None = None
    skipped_events: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""
