import unittest
import asyncio
from unittest.mock import patch

from pydantic_ai.messages import ImageUrl, ModelRequest, ModelResponse, TextPart, UserPromptPart

from sns_agent.responder import LLMResponder, PromptBuilder
from sns_agent.schemas import MediaAttachment, NormalizedPost


class ResponderPromptTests(unittest.TestCase):
    @staticmethod
    def _post(
        post_id: str,
        author_handle: str,
        text: str,
        media: list[MediaAttachment] | None = None,
    ) -> NormalizedPost:
        return NormalizedPost(
            post_id=post_id,
            author_handle=author_handle,
            author_display_name=author_handle,
            parent_post_id=None,
            raw_content=text,
            plain_text=text,
            llm_text=text,
            command_text=text,
            leading_mentions=[],
            inline_mentions=[],
            expanded_urls=[],
            media=media or [],
            created_at=None,
        )

    def test_build_user_prompt_embeds_target_media_host_images(self):
        post = self._post(
            "1",
            "alice",
            "see this",
            [
                MediaAttachment(
                    media_id="media-host:abc:1",
                    media_type="image",
                    url="http://media.example/media/abc/1-cat.png",
                    mime_type="image/png",
                    source="media_host",
                )
            ],
        )

        prompt = asyncio.run(PromptBuilder(None, "bot").prompt_parts(post))

        self.assertTrue(any(isinstance(part, ImageUrl) for part in prompt))
        image_part = next(part for part in prompt if isinstance(part, ImageUrl))
        self.assertEqual(image_part.url, "http://media.example/media/abc/1-cat.png")
        text_parts = "".join(part for part in prompt if isinstance(part, str))
        self.assertNotIn("[1]", text_parts)
        self.assertNotIn("返信を1件だけ生成", text_parts)
        self.assertNotIn("対象投稿ID", text_parts)

    def test_build_user_prompt_inlines_truthsocial_images(self):
        post = self._post(
            "1",
            "alice",
            "画像の内容を説明してください。",
            [
                MediaAttachment(
                    media_id="truth-image-1",
                    media_type="image",
                    url="https://static.example/cat.jpg",
                    mime_type=None,
                    source="truthsocial",
                )
            ],
        )
        downloaded_media_ids: list[str] = []

        async def download_media(media: MediaAttachment) -> bytes:
            downloaded_media_ids.append(media.media_id)
            return b"png-bytes"

        prompt = asyncio.run(PromptBuilder(download_media, "bot").prompt_parts(post))

        image_parts = [part for part in prompt if isinstance(part, ImageUrl)]
        self.assertEqual(downloaded_media_ids, ["truth-image-1"])
        self.assertEqual(len(image_parts), 1)
        self.assertTrue(image_parts[0].url.startswith("data:image/png;base64,"))
        self.assertEqual(image_parts[0].media_type, "image/png")
        text_parts = "".join(part for part in prompt if isinstance(part, str))
        self.assertNotIn("添付メディア: image", text_parts)

    def test_run_prompt_inlines_truthsocial_images_as_data_urls(self):
        post = self._post(
            "1",
            "alice",
            "画像の内容を説明してください。",
            [
                MediaAttachment(
                    media_id="truth-image-1",
                    media_type="image",
                    url="https://static-assets-1.truthsocial.com/image.jpg",
                    mime_type="image/jpeg",
                    source="truthsocial",
                )
            ],
        )
        downloaded_media_ids: list[str] = []

        async def download_media(media: MediaAttachment) -> bytes:
            downloaded_media_ids.append(media.media_id)
            return b"jpeg-bytes"

        async def run_test() -> None:
            with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}, clear=False):
                responder = LLMResponder(None, None, media_downloader=download_media)
            try:
                prompt = await responder._build_run_user_prompt(post)
            finally:
                await responder.aclose()

            image_parts = [part for part in prompt if isinstance(part, ImageUrl)]
            self.assertEqual(downloaded_media_ids, ["truth-image-1"])
            self.assertEqual(len(image_parts), 1)
            self.assertTrue(image_parts[0].url.startswith("data:image/jpeg;base64,"))
            self.assertNotIn("static-assets-1.truthsocial.com", image_parts[0].url)

        asyncio.run(run_test())

    def test_build_message_history_splits_user_and_assistant_roles(self):
        user_post = self._post("1", "alice", "こんにちは！")
        assistant_post = self._post("2", "bot", "こんにちは！ご挨拶ありがとうございます。")
        target_post = self._post("3", "alice", "画像を説明して")

        history = asyncio.run(
            PromptBuilder(None, "bot").message_history([user_post, assistant_post, target_post], target_post)
        )

        self.assertEqual(len(history), 2)
        self.assertIsInstance(history[0], ModelRequest)
        self.assertIsInstance(history[0].parts[0], UserPromptPart)
        self.assertIn("こんにちは！", history[0].parts[0].content[0])
        self.assertIsInstance(history[1], ModelResponse)
        self.assertIsInstance(history[1].parts[0], TextPart)
        self.assertIn("ご挨拶ありがとうございます", history[1].parts[0].content)
        self.assertNotIn("画像を説明して", str(history))


if __name__ == "__main__":
    unittest.main()
