from dataclasses import dataclass, field
from typing import List, Optional, Dict


@dataclass
class Segment:
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    label: str = ""
    description: str = ""
    confidence: float = 0.0
    signals: Dict[str, float] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def to_dict(self) -> Dict:
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "duration": round(self.duration, 3),
            "label": self.label,
            "description": self.description,
            "confidence": round(self.confidence, 3),
            "signals": {k: round(v, 3) for k, v in self.signals.items()}
        }