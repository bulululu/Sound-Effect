import cv2
import numpy as np
from typing import List, Dict


class SignalDetector:
    def __init__(
        self,
        frame_diff_threshold: float = 30.0,
        hist_threshold: float = 0.4
    ):
        self.frame_diff_threshold = frame_diff_threshold
        self.hist_threshold = hist_threshold

    def frame_difference(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
        diff = cv2.absdiff(prev_gray, curr_gray)
        return float(np.mean(diff))

    def histogram_diff(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> float:
        score = 0.0
        for ch in range(3):
            h1 = cv2.calcHist([prev_frame], [ch], None, [64], [0, 256])
            h2 = cv2.calcHist([curr_frame], [ch], None, [64], [0, 256])
            cv2.normalize(h1, h1)
            cv2.normalize(h2, h2)
            score += cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)
        return score / 3.0

    def detect_shot_boundaries(self, signals: List[Dict]) -> List[int]:
        shot_boundaries = []
        for s in signals:
            if s["frame_diff"] > self.frame_diff_threshold or s["hist_diff"] > self.hist_threshold:
                shot_boundaries.append(s["frame"])
        return shot_boundaries
