# strike_agent/pipeline.py
from typing import Dict, Any

from .chains import run_coarse_segmentation, run_fine_segmentation
from .models import CoarseSegmentation, FineSegmentation


def analyze_video(video_path: str) -> Dict[str, Any]:
    """
    Full two-stage pipeline using Gemini:

    1. Coarse segmentation + broad classification
    2. Fine-grained classification for each segment

    Returns a plain dict that is JSON-serializable.
    """
    coarse: CoarseSegmentation = run_coarse_segmentation(video_path)
    fine: FineSegmentation = run_fine_segmentation(video_path, coarse)

    return {
        "video_path": video_path,
        "coarse": coarse.model_dump(),
        "fine": fine.model_dump(),
    }
