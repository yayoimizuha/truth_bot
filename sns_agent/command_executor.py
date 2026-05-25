from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Protocol

from .commands import CommandParseError, to_image_request, to_video_request
from .media import ImageGenerator, VideoGenerator
from .schemas import AgentResponse, CommandEnvelope, MediaAttachment, NormalizedPost, ReferenceImage


class ReferenceImageSource(Protocol):
    async def download_media(self, media: MediaAttachment) -> bytes: ...

    def infer_media_filename(self, media: MediaAttachment) -> str: ...


CommandHandler = Callable[[CommandEnvelope, NormalizedPost, list[NormalizedPost]], Awaitable[AgentResponse]]


class CommandExecutor:
    def __init__(
        self,
        image_generator: ImageGenerator,
        video_generator: VideoGenerator,
        reference_image_source: ReferenceImageSource,
    ):
        self._image_generator = image_generator
        self._video_generator = video_generator
        self._reference_image_source = reference_image_source
        self._handlers: dict[str, CommandHandler] = {
            "image_gen": self._execute_image_generation,
            "image_edit": self._execute_image_edit,
            "video": self._execute_video_generation,
        }

    async def execute(
        self,
        command: CommandEnvelope,
        target_post: NormalizedPost,
        chain: list[NormalizedPost],
    ) -> AgentResponse:
        handler = self._handlers.get(command.name)
        if handler is None:
            raise CommandParseError(f"unsupported command: /{command.name}")
        return await handler(command, target_post, chain)

    async def _execute_image_generation(
        self,
        command: CommandEnvelope,
        _target_post: NormalizedPost,
        _chain: list[NormalizedPost],
    ) -> AgentResponse:
        images = await self._image_generator.generate(to_image_request(command))
        return AgentResponse(text="", images=images)

    async def _execute_image_edit(
        self,
        command: CommandEnvelope,
        target_post: NormalizedPost,
        chain: list[NormalizedPost],
    ) -> AgentResponse:
        request = to_image_request(command)
        request.reference_images = await self._collect_reference_images(target_post, chain)
        if not request.reference_images:
            raise CommandParseError("/image_edit requires at least one attached image in the target post or conversation")
        images = await self._image_generator.generate(request)
        return AgentResponse(text="", images=images)

    async def _execute_video_generation(
        self,
        command: CommandEnvelope,
        _target_post: NormalizedPost,
        _chain: list[NormalizedPost],
    ) -> AgentResponse:
        video = await self._video_generator.generate(to_video_request(command))
        return AgentResponse(text="", video=video)

    async def _collect_reference_images(
        self,
        target_post: NormalizedPost,
        chain: list[NormalizedPost],
    ) -> list[ReferenceImage]:
        images: list[ReferenceImage] = []
        seen_media_ids: set[str] = set()
        for media in self._candidate_reference_media(target_post, chain):
            if media.media_id in seen_media_ids:
                continue
            seen_media_ids.add(media.media_id)
            content = await self._reference_image_source.download_media(media)
            images.append(
                ReferenceImage(
                    content=content,
                    filename=self._reference_image_source.infer_media_filename(media),
                    mime_type=media.mime_type or "image/png",
                    source_url=media.url,
                )
            )
        return images

    @staticmethod
    def _candidate_reference_media(
        target_post: NormalizedPost,
        chain: list[NormalizedPost],
    ) -> list[MediaAttachment]:
        posts = [target_post, *(post for post in reversed(chain[:-1]) if post.post_id != target_post.post_id)]
        return [media for post in posts for media in post.media if media.is_image]
