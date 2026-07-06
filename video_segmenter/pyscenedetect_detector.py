import os
from typing import List, Dict, Optional, Tuple

try:
    from scenedetect import open_video, SceneManager
    from scenedetect.detectors import ContentDetector
    PYSDETECT_AVAILABLE = True
except ImportError:
    PYSDETECT_AVAILABLE = False


class PySceneDetectAdapter:
    """PySceneDetect 适配器 - 使用更强的 ContentDetector 做场景切分

    PySceneDetect 比原始 ffmpeg scene 强得多，因为它:
    - 综合了亮度、饱和度、色调三个通道的变化
    - 对渐变和缓慢变化的过渡更鲁棒
    - 可配置阈值和最小场景长度
    """

    def __init__(
        self,
        threshold: float = 27.0,
        min_scene_len: float = 0.5
    ):
        self.threshold = threshold
        self.min_scene_len = min_scene_len

    def is_available(self) -> bool:
        return PYSDETECT_AVAILABLE

    def detect_scenes(
        self,
        video_path: str,
        fps: float
    ) -> List[Dict]:
        if not self.is_available():
            print("提示: PySceneDetect 未安装，跳过使用它进行检测")
            print("      如需使用，请运行: pip install scenedetect")
            return []

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        video = open_video(video_path)
        scene_manager = SceneManager()
        min_frames = max(1, int(fps * self.min_scene_len))
        scene_manager.add_detector(
            ContentDetector(threshold=self.threshold, min_scene_len=min_frames)
        )

        scene_manager.detect_scenes(video=video, show_progress=False)
        scenes = scene_manager.get_scene_list()

        result = []
        for start, end in scenes:
            result.append({
                "start_time": start.get_seconds(),
                "end_time": end.get_seconds(),
                "start_frame": start.get_frames(),
                "end_frame": end.get_frames()
            })

        return result

    def to_boundary_frames(
        self,
        scenes: List[Dict]
    ) -> List[int]:
        """把场景列表转成边界帧号列表"""
        boundaries = []
        for scene in scenes:
            if scene["start_frame"] > 0:
                boundaries.append(scene["start_frame"])
            boundaries.append(scene["end_frame"])
        return sorted(set(boundaries))