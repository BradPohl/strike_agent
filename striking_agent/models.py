from typing import List, Literal, Optional
from pydantic import BaseModel, Field

CoarseLabel = Literal[
    "punch",
    "kick",
    "knee",
    "elbow",
    "block",
    "movement",
    "downtime"
]


class CoarseSegment(BaseModel):
    start_time: float = Field(..., description="Start time of the segment in seconds")
    end_time: float = Field(..., description="End time of the segment in seconds")
    coarse_label: CoarseLabel = Field(..., description="Broad category for the segment")


class CoarseSegmentation(BaseModel):
    """List of coarse segments over the whole video."""
    segments: List[CoarseSegment]


class FineSegment(BaseModel):
    start_time: float = Field(..., description="Start time of the segment in seconds")
    end_time: float = Field(..., description="End time of the segment in seconds")
    coarse_label: str = Field(..., description="Broad category for the segment")
    fine_label: str = Field(..., description="Detailed label for the segment")
    notes: Optional[str] = Field(None, description="Additional notes about the segment")


class FineSegmentation(BaseModel):
    """List of fine segments over the whole video."""
    segments: List[FineSegment]
