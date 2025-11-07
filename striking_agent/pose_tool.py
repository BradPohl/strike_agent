# striking_agent/pose_tool.py

from pathlib import Path
from typing import Dict, List
import json

import cv2
import mediapipe as mp
import numpy as np
from pydantic import BaseModel, Field


JOINTS_OF_INTEREST = [
    "left_wrist",
    "right_wrist",
    "left_elbow",
    "right_elbow",
    "left_ankle",
    "right_ankle",
    "left_knee",
    "right_knee",
]


class PoseSummary(BaseModel):
    """Compact summary of pose motion over time for a video."""
    fps: float = Field(..., description="Frames per second of the video")
    num_frames: int = Field(..., description="Total processed frames")
    joints: List[str] = Field(..., description="Names of tracked joints")
    # For each joint: list of motion magnitudes (normalized) per frame index
    joint_speeds: Dict[str, List[float]] = Field(
        ..., description="Per-frame motion magnitude for each joint"
    )


def _landmarks_to_dict(landmarks) -> Dict[str, np.ndarray]:
    """Convert MediaPipe landmarks to a dict of joint -> (x, y)."""
    lm = mp.solutions.pose.PoseLandmark
    mapping = {
        "nose": lm.NOSE,
        "left_wrist": lm.LEFT_WRIST,
        "right_wrist": lm.RIGHT_WRIST,
        "left_elbow": lm.LEFT_ELBOW,
        "right_elbow": lm.RIGHT_ELBOW,
        "left_knee": lm.LEFT_KNEE,
        "right_knee": lm.RIGHT_KNEE,
        "left_ankle": lm.LEFT_ANKLE,
        "right_ankle": lm.RIGHT_ANKLE,
    }
    out = {}
    for name, idx in mapping.items():
        point = landmarks[idx]
        out[name] = np.array([point.x, point.y], dtype=float)
    return out


def compute_pose_summary(video_path: str, max_frames: int = 600) -> PoseSummary:
    """
    Run MediaPipe Pose on the video and produce a simple motion summary.

    - Tracks a subset of joints.
    - For each joint, stores per-frame speed (delta in normalized x,y).
    - Limits to max_frames for token budget.
    """
    video_path = str(Path(video_path))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    joint_speeds: Dict[str, List[float]] = {j: [] for j in JOINTS_OF_INTEREST}

    prev_points = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame_idx >= max_frames:
            break

        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:
            points = _landmarks_to_dict(results.pose_landmarks.landmark)
            if prev_points is not None:
                for j in JOINTS_OF_INTEREST:
                    if j in points and j in prev_points:
                        v = points[j] - prev_points[j]
                        speed = float(np.linalg.norm(v))
                    else:
                        speed = 0.0
                    joint_speeds[j].append(speed)
            else:
                # first frame: zero speeds
                for j in JOINTS_OF_INTEREST:
                    joint_speeds[j].append(0.0)
            prev_points = points
        else:
            # no landmarks -> treat as zero motion
            for j in JOINTS_OF_INTEREST:
                joint_speeds[j].append(0.0)
            prev_points = None

        frame_idx += 1

    cap.release()
    pose.close()

    # Normalize speeds per joint into [0,1] to make them easier for the LLM
    for j, vals in joint_speeds.items():
        if not vals:
            continue
        max_v = max(vals) or 1e-8
        joint_speeds[j] = [float(v / max_v) for v in vals]

    return PoseSummary(
        fps=fps,
        num_frames=frame_idx,
        joints=JOINTS_OF_INTEREST,
        joint_speeds=joint_speeds,
    )


def pose_summary_for_prompt(summary: PoseSummary, max_points: int = 80) -> str:
    """
    Downsample the per-frame speeds so we don't blow up tokens,
    and return a JSON string safe to embed in a prompt.

    We keep at most `max_points` evenly spaced samples per joint.
    """
    sampled: Dict[str, List[float]] = {}
    for j, vals in summary.joint_speeds.items():
        n = len(vals)
        if n <= max_points:
            sampled[j] = vals
        else:
            idxs = np.linspace(0, n - 1, max_points).astype(int)
            sampled[j] = [float(vals[i]) for i in idxs]

    prompt_obj = {
        "fps": summary.fps,
        "num_frames": summary.num_frames,
        "joints": summary.joints,
        # Each list corresponds to motion magnitude over time (downsampled).
        "joint_speeds_downsampled": sampled,
    }
    return json.dumps(prompt_obj)
