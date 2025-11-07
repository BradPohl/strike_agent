import base64
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from .config import get_llm_config
from .models import CoarseSegmentation, FineSegmentation
from .prompts import COARSE_SYSTEM_PROMPT, FINE_SYSTEM_PROMPT


def _build_llm() -> ChatGoogleGenerativeAI:
    """
    Build a Gemini chat model via LangChain.

    Assumes GOOGLE_API_KEY is set in the environment.
    Uses model + temperature from get_llm_config().
    """
    cfg = get_llm_config()


    return ChatGoogleGenerativeAI(
        model=cfg.model,
        temperature=cfg.temperature,
    )


def _video_message_content(video_path: str, text: str) -> List[Dict[str, Any]]:
    """
    Build a Gemini-compatible multimodal message for a LOCAL video file.

    This follows the official LangChain + Google GenAI docs for video input:
    HumanMessage(content=[{"type": "text", ...}, {"type": "file", "source_type": "base64", ...}])
    :contentReference[oaicite:2]{index=2}
    """
    video_bytes = Path(video_path).read_bytes()
    video_base64 = base64.b64encode(video_bytes).decode("utf-8")

    # Try to guess MIME type; fall back to video/mp4.
    mime_type, _ = mimetypes.guess_type(video_path)
    if mime_type is None:
        mime_type = "video/mp4"

    return [
        {
            "type": "text",
            "text": text,
        },
        {
            "type": "file",
            "source_type": "base64",
            "mime_type": mime_type,
            "data": video_base64,
        },
    ]


def run_coarse_segmentation(video_path: str, pose_summary_json: Optional[str] = None)-> CoarseSegmentation:
    """
    Stage 1: ask Gemini to segment the video and assign coarse labels.
    Optionally provide a compact pose summary as extra context.
    """
    base_llm = _build_llm()

    coarse_llm = base_llm.with_structured_output(
        CoarseSegmentation,
        method="json_schema",
    )

    # Build the text part
    base_text = "Analyze this video and return the coarse segmentation as JSON."
    if pose_summary_json is not None:
        base_text += (
            "\n\nYou are also given a compact pose-motion summary computed by a separate tool.\n"
            "Use this as supporting evidence to determine when strikes happen and which limb moves.\n"
            "PoseSummary JSON:\n```json\n"
            f"{pose_summary_json}\n```"
        )

    system_msg = SystemMessage(content=COARSE_SYSTEM_PROMPT)
    human_msg = HumanMessage(
        content=_video_message_content(
            video_path,
            base_text,
        )
    )

    result: CoarseSegmentation = coarse_llm.invoke([system_msg, human_msg])
    return result


def run_fine_segmentation(video_path: str, coarse: CoarseSegmentation, pose_summary_json: Optional[str] = None) -> FineSegmentation:
    """
    Stage 2: ask Gemini to refine coarse segments into fine-grained labels.

    We:
    - embed the coarse segmentation JSON into the text
    - optionally embed pose summary JSON as extra context
    - re-send the same video as a base64 'file' part
    """
    base_llm = _build_llm()
    fine_llm = base_llm.with_structured_output(
        FineSegmentation,
        method="json_schema",
    )

    coarse_json = coarse.model_dump()
    coarse_json_str = json.dumps(coarse_json, indent=2)

    human_text = f"""
        Here is the coarse segmentation for this video (as JSON):

        ```json
        {coarse_json_str}
        """.strip()
    
    if pose_summary_json is not None:
        human_text += (
            "\n\nYou are also given a compact pose-motion summary from a separate pose estimation tool.\n"
            "Use this information to reason about which limb is striking, which side (lead vs rear),\n"
            "and whether it is a punch vs kick vs knee, etc.\n"
            "PoseSummary JSON:\n```json\n"
            f"{pose_summary_json}\n```"
        )

    human_text += "\n\nNow return a FineSegmentation JSON for these segments."

    system_msg = SystemMessage(content=FINE_SYSTEM_PROMPT)
    human_msg = HumanMessage(
        content=_video_message_content(
            video_path,
            human_text,
        )
    )

    result: FineSegmentation = fine_llm.invoke([system_msg, human_msg])
    return result
