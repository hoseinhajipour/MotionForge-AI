from pydantic import BaseModel, Field
from typing import Literal


class PathPoint(BaseModel):
    x: float
    z: float


class TimelineSegment(BaseModel):
    start: float = Field(ge=0, le=600)
    end: float = Field(gt=0, le=600)
    prompt: str = Field(min_length=1, max_length=400)


class GenerateRequest(BaseModel):
    character_id: str
    project_id: str | None = None
    prompt: str = Field(min_length=1)
    duration: float = Field(default=4.0, gt=0, le=60)
    fps: int = Field(default=30, ge=12, le=120)
    speed: float = Field(default=2.0, ge=0.5, le=2.5)
    emotion: str = "Neutral"
    emotion_intensity: float = Field(default=0.5, ge=0, le=1)
    style: str = "cartoon"
    body_animation: bool = True
    facial_animation: bool = True
    hand_animation: bool = True
    root_motion: bool = False
    use_neural_model: bool = False
    gen2: Literal["text", "guided", "gen25"] | None = None
    clip_id: str | None = None
    constraints: bool = True
    bind_pose: bool = False
    seamless_loop: bool = False
    seed: int = 0
    path: list[PathPoint] | None = Field(default=None, max_length=512)
    path_closed: bool = False
    path_flip: bool = False
    segments: list[TimelineSegment] | None = Field(default=None, max_length=64)


class PoseKey(BaseModel):
    frame: int = Field(ge=0)
    joint: str
    degrees: tuple[float, float, float]


class PoseEdit(BaseModel):
    keys: list[PoseKey] = Field(min_length=1, max_length=4096)
    constraints: bool = True


class CharacterRename(BaseModel):
    name: str = Field(min_length=1, max_length=255)


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    character_id: str


class ProjectRename(BaseModel):
    name: str = Field(min_length=1, max_length=255)


class ThumbnailUpload(BaseModel):
    data_url: str = Field(min_length=32, max_length=1_000_000)


class MixamoClipRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
