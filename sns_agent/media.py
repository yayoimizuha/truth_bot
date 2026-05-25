from __future__ import annotations

import base64
import os

import httpx

from .gpu_tasks import GPUTaskLimiter
from .image_backends import ImageBackend, build_image_backend
from .schemas import GeneratedImage, GeneratedVideo, ImageGenerationRequest, VideoGenerationRequest


class ImageGenerator:
    def __init__(self, gpu_task_limiter: GPUTaskLimiter | None = None):
        self._backend: ImageBackend = build_image_backend(gpu_task_limiter)

    async def aclose(self) -> None:
        await self._backend.aclose()

    async def generate(self, request: ImageGenerationRequest) -> list[GeneratedImage]:
        images = await self._backend.generate(request)
        if images:
            return images
        raise RuntimeError("image generation backend returned no images")


class VideoGenerator:
    def __init__(self):
        self._api_url = os.getenv("VIDEO_API_URL")
        self._api_key = os.getenv("VIDEO_API_KEY")
        self._http_client = httpx.AsyncClient(timeout=120.0)

    async def aclose(self) -> None:
        await self._http_client.aclose()

    async def generate(self, request: VideoGenerationRequest) -> GeneratedVideo:
        if not self._api_url or not self._api_key:
            raise RuntimeError("video generation backend is not configured")
        response = await self._http_client.post(
            self._api_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": request.model or os.getenv("VIDEO_API_MODEL"),
                "prompt": request.prompt,
                "duration_seconds": request.duration_seconds,
                "size": request.size,
                "fps": request.fps,
                "seed": request.seed,
            },
        )
        response.raise_for_status()
        response_json = response.json()
        if response_json.get("b64_json"):
            return GeneratedVideo(content=base64.b64decode(response_json["b64_json"]), source=self._api_url)
        if response_json.get("url"):
            binary_response = await self._http_client.get(response_json["url"])
            binary_response.raise_for_status()
            return GeneratedVideo(content=binary_response.content, source=response_json["url"])
        raise RuntimeError("video generation backend returned no media")
