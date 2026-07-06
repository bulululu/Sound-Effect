from video_segmenter import VisualSceneSegmenter


def single_video():
    segmenter = VisualSceneSegmenter()
    result = segmenter.segment("videos_raw/video_01.mp4")
    segmenter.export(result, "segmentation_results/video_01_visual_clean_segments.json")
    segmenter.cut_clips(result, "segmentation_results/video_01_visual_clean_clips")


def less_fragmented():
    segmenter = VisualSceneSegmenter(
        pyscene_threshold=18.0,
        min_segment_sec=0.6,
        ffmpeg_min_distance_sec=0.6,
        opencv_min_distance_sec=1.0,
    )
    result = segmenter.segment("videos_raw/video_07.mp4")
    segmenter.export(result, "segmentation_results/video_07_less_fragmented_segments.json")
    segmenter.cut_clips(result, "segmentation_results/video_07_less_fragmented_clips")


if __name__ == "__main__":
    single_video()
