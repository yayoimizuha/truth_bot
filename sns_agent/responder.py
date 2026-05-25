from __future__ import annotations

import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import logging
import os
import re

import httpx
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ImageUrl, ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.providers.openrouter import OpenRouterProvider

from .media import ImageGenerator, VideoGenerator
from .schemas import AgentResponse, ImageGenerationRequest, MediaAttachment, MediaImage, NormalizedPost, VideoGenerationRequest

MENTION_RE = re.compile(r"@([A-Za-z0-9_.-]+)")
logger = logging.getLogger(__name__)
MediaDownloader = Callable[[MediaAttachment], Awaitable[bytes]]


@dataclass(slots=True)
class ResponderDeps:
    image_generator: ImageGenerator
    video_generator: VideoGenerator
    response: AgentResponse


class PromptBuilder:
    def __init__(self, media_downloader: MediaDownloader | None, bot_username: str | None):
        self._media_downloader = media_downloader
        self._bot_username = bot_username

    async def message_history(
        self,
        chain: list[NormalizedPost],
        target_post: NormalizedPost,
    ) -> list[ModelMessage]:
        history: list[ModelMessage] = []
        for post in chain:
            if post.post_id == target_post.post_id:
                continue
            if self._is_assistant_post(post):
                history.append(
                    ModelResponse(parts=[TextPart(content=self._post_text(post, []))])
                )
                continue
            history.append(ModelRequest(parts=[UserPromptPart(content=await self.prompt_parts(post))]))
        return history

    async def prompt_parts(self, post: NormalizedPost) -> list[str | ImageUrl]:
        images = await self._prompt_images(post)
        text = self._post_text(post, images)
        return [text, *(self._image_part(image) for image in images)]

    async def _prompt_images(self, post: NormalizedPost) -> list[MediaImage]:
        images: list[MediaImage] = []
        for media in post.media:
            prompt_image = media.prompt_image()
            if prompt_image is None:
                continue
            if self._should_inline_media(media, prompt_image.url):
                prompt_image = await self._inline_image(media, prompt_image)
                if prompt_image is None:
                    continue
            images.append(prompt_image)
        return images

    async def _inline_image(self, media: MediaAttachment, image: MediaImage) -> MediaImage | None:
        if self._media_downloader is None:
            logger.warning("media downloader is not configured; skipping protected media url=%s", image.url)
            return None
        try:
            content = await self._media_downloader(media)
        except httpx.HTTPError as exc:
            logger.warning("failed to download prompt media url=%s error=%s", image.url, exc)
            return None
        return MediaImage(
            media_id=image.media_id,
            url=self._data_url(content, image.mime_type),
            mime_type=image.mime_type,
        )

    def _post_text(self, post: NormalizedPost, embedded_images: list[MediaImage]) -> str:
        embedded_ids = {image.media_id for image in embedded_images}
        media_note = self._unembedded_media_note(post, embedded_ids)
        lines = [
            f"投稿者: @{post.author_handle}",
            f"本文: {post.llm_text or '(empty)'}",
        ]
        if media_note:
            lines.append(media_note)
        return "\n".join(lines)

    def _unembedded_media_note(self, post: NormalizedPost, embedded_ids: set[str]) -> str:
        unembedded = [
            media.media_type
            for media in post.media
            if media.media_id not in embedded_ids and media.prompt_image() is None
        ]
        if not unembedded:
            return ""
        return f"添付メディア: {', '.join(unembedded)}"

    def _is_assistant_post(self, post: NormalizedPost) -> bool:
        return bool(self._bot_username) and post.author_handle == self._bot_username

    @staticmethod
    def _image_part(image: MediaImage) -> ImageUrl:
        return ImageUrl(url=image.url, media_type=image.mime_type, identifier=image.media_id)

    @staticmethod
    def _should_inline_media(media: MediaAttachment, url: str) -> bool:
        return media.source != "media_host" and not url.startswith("data:")

    @staticmethod
    def _data_url(content: bytes, media_type: str) -> str:
        encoded = base64.b64encode(content).decode("ascii")
        return f"data:{media_type};base64,{encoded}"


class LLMResponder:
    def __init__(
        self,
        image_generator: ImageGenerator,
        video_generator: VideoGenerator,
        media_downloader: MediaDownloader | None = None,
    ):
        self._image_generator = image_generator
        self._video_generator = video_generator
        self._api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY") or ""
        self._model = os.getenv("LLM_MODEL", "openai/gpt-4.1-mini")
        self._site_url = os.getenv("LLM_HTTP_REFERER")
        self._site_name = os.getenv("LLM_X_TITLE")
        self._http_client = httpx.AsyncClient(timeout=120.0)
        self._prompt_builder = PromptBuilder(media_downloader, os.getenv("TRUTHSOCIAL_USERNAME"))
        self._agent = self._build_agent()

    async def respond(self, chain: list[NormalizedPost], target_post: NormalizedPost) -> AgentResponse:
        if not self._api_key:
            return AgentResponse(
                text="OPENROUTER_API_KEY が未設定のため、通常会話応答を生成できません。",
                mentions=[],
            )
        response = AgentResponse(text="")
        deps = ResponderDeps(
            image_generator=self._image_generator,
            video_generator=self._video_generator,
            response=response,
        )
        result = await self._agent.run(
            user_prompt=await self._build_run_user_prompt(target_post),
            message_history=await self._build_run_message_history(chain, target_post),
            deps=deps,
        )
        response.text = result.output.strip()
        response.mentions = [match.group(1) for match in MENTION_RE.finditer(response.text)]
        response.validate()
        return response

    async def aclose(self) -> None:
        await self._http_client.aclose()

    def _build_agent(self) -> Agent[ResponderDeps, str]:
        provider = OpenRouterProvider(
            api_key=self._api_key,
            app_url=self._site_url,
            app_title=self._site_name,
            http_client=self._http_client,
        )
        model = OpenRouterModel(self._model, provider=provider)
        settings = self._build_model_settings()
        agent = Agent(
            model,
            deps_type=ResponderDeps,
            output_type=str,
            instructions=(
                "プレーンテキストで応答を作成し、Markdown は使わないでください。"
                "必要なときだけ tool を使って画像または動画を生成してください。"
                "画像は最大4枚、動画は最大1件で、両方同時には使えません。"
            ),
            model_settings=settings,
            retries=1,
        )

        @agent.tool
        async def generate_image(
            ctx: RunContext[ResponderDeps],
            prompt: str,
            model: str | None = None,
            size: str | None = None,
            steps: int | None = None,
            cfg_scale: float | None = None,
            seed: int | None = None,
            count: int = 1,
            negative: str | None = None,
            sampler: str | None = None,
        ) -> str:
            """画像を生成して返信に追加する。動画と同時には使わない。"""
            if ctx.deps.response.video is not None:
                raise RuntimeError("video already selected; cannot generate images")
            request = ImageGenerationRequest(
                prompt=prompt,
                model=model,
                size=size,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                count=min(max(count, 1), 4),
                negative=negative,
                sampler=sampler,
            )
            ctx.deps.response.images.extend(await ctx.deps.image_generator.generate(request))
            ctx.deps.response.images = ctx.deps.response.images[:4]
            return f"{len(ctx.deps.response.images)} image(s) prepared"

        @agent.tool
        async def generate_video(
            ctx: RunContext[ResponderDeps],
            prompt: str,
            model: str | None = None,
            duration_seconds: int | None = None,
            size: str | None = None,
            fps: int | None = None,
            seed: int | None = None,
        ) -> str:
            """動画を1件生成して返信に追加する。画像と同時には使わない。"""
            if ctx.deps.response.images:
                raise RuntimeError("images already selected; cannot generate video")
            request = VideoGenerationRequest(
                prompt=prompt,
                model=model,
                duration_seconds=duration_seconds,
                size=size,
                fps=fps,
                seed=seed,
            )
            ctx.deps.response.video = await ctx.deps.video_generator.generate(request)
            return "video prepared"

        return agent

    async def _build_run_message_history(
        self,
        chain: list[NormalizedPost],
        target_post: NormalizedPost,
    ) -> list[ModelMessage]:
        return await self._prompt_builder.message_history(chain, target_post)

    async def _build_run_user_prompt(self, target_post: NormalizedPost) -> list[str | ImageUrl]:
        return await self._prompt_builder.prompt_parts(target_post)

    @staticmethod
    def _build_model_settings() -> OpenRouterModelSettings | None:
        reasoning_effort = os.getenv("OPENROUTER_REASONING_EFFORT")
        if not reasoning_effort:
            return OpenRouterModelSettings(openrouter_usage={"include": True})
        return OpenRouterModelSettings(
            openrouter_reasoning={"effort": reasoning_effort},
            openrouter_usage={"include": True},
        )
