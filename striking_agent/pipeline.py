from typing import Dict, Any

from .chains import run_coarse_segmentation, run_fine_segmentation
from .models import CoarseSegmentation, FineSegmentation
from .pose_tool import compute_pose_summary, pose_summary_for_prompt


def analyze_video(video_path: str) -> Dict[str, Any]:
    """
    Full two-stage pipeline using Gemini + pose-tool:

    1. Run pose estimation and build a compact summary.
    2. Coarse segmentation + broad classification (using video + pose summary).
    3. Fine-grained classification for each segment (also using pose summary).

    Returns a plain dict that is JSON-serializable.
    """
    # 1) Pose estimation tool
    pose_summary = compute_pose_summary(video_path)
    pose_summary_json = pose_summary_for_prompt(pose_summary)

    # 2) Coarse stage with extra context
    coarse: CoarseSegmentation = run_coarse_segmentation(
        video_path,
        pose_summary_json=pose_summary_json,
    )

    # 3) Fine stage with same pose context
    fine: FineSegmentation = run_fine_segmentation(
        video_path,
        coarse,
        pose_summary_json=pose_summary_json,
    )

    return {
        "video_path": video_path,
        "pose_summary": pose_summary.model_dump(),
        "coarse": coarse.model_dump(),
        "fine": fine.model_dump(),
    }