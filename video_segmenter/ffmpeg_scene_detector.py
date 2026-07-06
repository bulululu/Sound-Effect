import subprocess
import os
from typing import List, Dict
from shutil import which


class FFmpegSceneDetector:
    """利用 ffmpeg scene 滤镜检测场景切换

    核心思路：
    1. ffmpeg scene 滤镜能快速找到硬切（画面突变）
    2. 返回场景切换点
    3. 与光流法互补：scene找硬切，光流找软动作
    """

    def __init__(self, scene_threshold: float = 0.3):
        self.scene_threshold = scene_threshold

    def detect_scenes(self, video_path: str, fps: float) -> List[Dict]:
        """用 ffmpeg scene 滤镜检测场景切换"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        if not which("ffmpeg"):
            raise RuntimeError("ffmpeg 未安装或不在PATH中")

        scenes = []

        cmd = [
            "ffmpeg",
            "-i", video_path,
            "-vf", f"select='gt(scene,{self.scene_threshold})',metadata=print",
            "-an",
            "-f", "null",
            "-"
        ]

        try:
            result = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            stderr_output = result.stderr.decode('utf-8', errors='ignore')
        except Exception as e:
            print(f"ffmpeg scene 检测失败: {str(e)}")
            return []

        for line in stderr_output.split("\n"):
            if "pts_time:" in line:
                try:
                    time_match = line.split("pts_time:")[1].split()[0]
                    time_val = float(time_match)
                    scenes.append({
                        "time": time_val,
                        "frame": int(time_val * fps),
                        "score": self.scene_threshold
                    })
                except (ValueError, IndexError):
                    pass

        return scenes
