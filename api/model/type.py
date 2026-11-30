from typing import Literal

from pydantic import BaseModel, Field

ModelName = Literal["t5-v1", "t5-v2", "qwen"]


class ModelParams(BaseModel):
    name: ModelName = Field(
        default="t5-v1",
        description="The model to use for prediction.",
    )