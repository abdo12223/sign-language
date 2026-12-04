"""Shared inference pipeline for image and webcam inputs."""

from .config import InferenceConfig, load_inference_config
from .pipeline import InferenceOutput, InferencePipeline

__all__ = [
    "InferenceConfig",
    "InferenceOutput",
    "InferencePipeline",
    "load_inference_config",
]
