from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import gc
import importlib.util
import inspect
import logging
import os
from pathlib import Path
import secrets
import sys
from types import ModuleType
from typing import Protocol

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from .gpu_tasks import GPUTaskLimiter
from .schemas import GeneratedImage, ImageGenerationRequest

logger = logging.getLogger(__name__)


class ImageBackend(Protocol):
    async def generate(self, request: ImageGenerationRequest) -> list[GeneratedImage]: ...

    async def aclose(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ImageModelCatalog:
    enabled_models: tuple[str, ...]
    legacy_model: str | None = None

    @classmethod
    def from_env(cls) -> ImageModelCatalog:
        return cls(
            enabled_models=_parse_model_list(os.getenv("IMAGE_MODEL")),
            legacy_model=os.getenv("IMAGE_API_MODEL")
            or os.getenv("IMAGE_OPENROUTER_MODEL", "google/gemini-2.5-flash-image"),
        )

    def resolve(self, requested_model: str | None, *, backend_label: str) -> str:
        if requested_model:
            if requested_model not in self.enabled_models:
                allowed = ", ".join(self.enabled_models)
                raise RuntimeError(
                    f"model '{requested_model}' is not enabled for {backend_label}; allowed models: {allowed}"
                )
            return requested_model
        if self.enabled_models:
            return self.enabled_models[0]
        if self.legacy_model:
            return self.legacy_model
        raise RuntimeError(f"IMAGE_MODEL is required for {backend_label} backend")


@dataclass(frozen=True, slots=True)
class ImageApiRetryConfig:
    max_retries: int
    base_seconds: float
    max_seconds: float

    @classmethod
    def from_env(cls) -> ImageApiRetryConfig:
        base_seconds = max(0.0, float(os.getenv("IMAGE_API_RETRY_BASE_SECONDS", "1.0")))
        return cls(
            max_retries=max(0, int(os.getenv("IMAGE_API_MAX_RETRIES", "3"))),
            base_seconds=base_seconds,
            max_seconds=max(base_seconds, float(os.getenv("IMAGE_API_RETRY_MAX_SECONDS", "8.0"))),
        )

    def delay_for_attempt(self, attempt: int) -> float:
        return min(self.max_seconds, self.base_seconds * (2 ** attempt))


def build_image_backend(gpu_task_limiter: GPUTaskLimiter | None = None) -> ImageBackend:
    catalog = ImageModelCatalog.from_env()
    backend_name = _normalized_backend_name(os.getenv("IMAGE_BACKEND", "api"))
    disabled_message = "image generation is disabled; configure IMAGE_BACKEND, IMAGE_MODEL, and backend settings"
    if not catalog.enabled_models:
        return DisabledImageBackend(disabled_message)
    if backend_name == "stable-diffusion-cpp":
        return LocalModuleImageBackend(
            catalog=catalog,
            image_models_dir=Path(os.getenv("IMAGE_MODELS_DIR", "image_models")),
            gpu_task_limiter=gpu_task_limiter,
        )
    if backend_name != "api":
        return DisabledImageBackend(f"unsupported image backend: {backend_name}")

    api_style = os.getenv("IMAGE_API_STYLE", "openai-images").lower()
    api_key = _resolve_api_key(api_style)
    if not api_key:
        return DisabledImageBackend(disabled_message)
    http_client = httpx.AsyncClient(timeout=120.0)
    if api_style == "openrouter-chat":
        return OpenRouterChatImageBackend(
            catalog=catalog,
            api_url=os.getenv("IMAGE_API_URL") or "https://openrouter.ai/api/v1/chat/completions",
            api_key=api_key,
            http_client=http_client,
        )
    return OpenAIImagesBackend(
        catalog=catalog,
        api_key=api_key,
        api_url=os.getenv("IMAGE_API_URL"),
        http_client=http_client,
        retry_config=ImageApiRetryConfig.from_env(),
    )


@dataclass(frozen=True, slots=True)
class DisabledImageBackend:
    message: str

    async def aclose(self) -> None:
        return None

    async def generate(self, request: ImageGenerationRequest) -> list[GeneratedImage]:
        raise RuntimeError(self.message)


class OpenAIImagesBackend:
    def __init__(
        self,
        *,
        catalog: ImageModelCatalog,
        api_key: str,
        api_url: str | None,
        http_client: httpx.AsyncClient,
        retry_config: ImageApiRetryConfig,
    ):
        self._catalog = catalog
        self._http_client = http_client
        self._retry_config = retry_config
        self._openai_client = AsyncOpenAI(
            api_key=api_key,
            base_url=_resolve_openai_base_url(api_url),
            timeout=120.0,
            max_retries=0,
        )

    async def aclose(self) -> None:
        await self._http_client.aclose()
        close_result = self._openai_client.close()
        if inspect.isawaitable(close_result):
            await close_result

    async def generate(self, request: ImageGenerationRequest) -> list[GeneratedImage]:
        model_name = self._catalog.resolve(request.model, backend_label="api")
        payload = self._build_payload(model_name, request)
        response = await self._call_images_generate(model_name, payload, _openai_extra_body(request))
        images: list[GeneratedImage] = []
        for index, item in enumerate(response.data or [], start=1):
            if item.b64_json:
                images.append(
                    GeneratedImage(
                        content=base64.b64decode(item.b64_json),
                        filename=f"image-{index}.png",
                        source=model_name,
                    )
                )
            elif item.url:
                binary_response = await self._http_client.get(item.url)
                binary_response.raise_for_status()
                images.append(
                    GeneratedImage(
                        content=binary_response.content,
                        filename=f"image-{index}.png",
                        source=model_name,
                    )
                )
        return images[:4]

    async def _call_images_generate(
        self,
        model_name: str,
        payload: dict[str, object],
        extra_body: dict[str, object] | None,
    ):
        for attempt in range(self._retry_config.max_retries + 1):
            try:
                return await self._openai_client.images.generate(**payload, extra_body=extra_body)
            except Exception as exc:
                if not _is_retryable_openai_error(exc) or attempt >= self._retry_config.max_retries:
                    raise _normalize_openai_error(exc, model_name) from exc
                delay = self._retry_config.delay_for_attempt(attempt)
                logger.warning(
                    "image generation retrying model=%s attempt=%d delay=%.2fs error=%s",
                    model_name,
                    attempt + 1,
                    delay,
                    exc,
                )
                await asyncio.sleep(delay)

    @staticmethod
    def _build_payload(model_name: str, request: ImageGenerationRequest) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": model_name,
            "prompt": request.prompt,
            "n": request.count,
        }
        if request.size:
            payload["size"] = request.size
        return payload


class OpenRouterChatImageBackend:
    def __init__(
        self,
        *,
        catalog: ImageModelCatalog,
        api_url: str,
        api_key: str,
        http_client: httpx.AsyncClient,
    ):
        self._catalog = catalog
        self._api_url = api_url
        self._api_key = api_key
        self._http_client = http_client

    async def aclose(self) -> None:
        await self._http_client.aclose()

    async def generate(self, request: ImageGenerationRequest) -> list[GeneratedImage]:
        model_name = self._catalog.resolve(request.model, backend_label="api")
        response = await self._http_client.post(
            self._api_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                **_openrouter_headers(),
            },
            json=self._build_payload(model_name, request),
        )
        _raise_for_status_with_body(response, f"image generation failed for model '{model_name}'")
        return _decode_openrouter_images(response.json(), source=model_name)

    @staticmethod
    def _build_payload(model_name: str, request: ImageGenerationRequest) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": model_name,
            "messages": [{"role": "user", "content": request.prompt}],
            "modalities": ["image", "text"],
            "stream": False,
        }
        if request.size:
            payload["image_config"] = _openrouter_image_config(request.size)
        return payload


class LocalModuleImageBackend:
    def __init__(
        self,
        *,
        catalog: ImageModelCatalog,
        image_models_dir: Path,
        gpu_task_limiter: GPUTaskLimiter | None,
    ):
        self._catalog = catalog
        self._image_models_dir = image_models_dir
        self._gpu_task_limiter = gpu_task_limiter

    async def aclose(self) -> None:
        return None

    async def generate(self, request: ImageGenerationRequest) -> list[GeneratedImage]:
        if self._gpu_task_limiter is None:
            return await self._generate_with_module(request)
        return await self._gpu_task_limiter.run(lambda: self._generate_with_module(request))

    def resolve_model_name(self, requested_model: str | None) -> str:
        return self._catalog.resolve(requested_model, backend_label="stable-diffusion.cpp")

    def resolve_module_path(self, model_name: str) -> Path:
        if not self._image_models_dir.exists():
            raise RuntimeError(f"image models directory does not exist: {self._image_models_dir}")
        module_path = self._image_models_dir / f"{model_name}.py"
        if not module_path.is_file():
            raise RuntimeError(
                f"local image model module '{model_name}.py' was not found under {self._image_models_dir}"
            )
        return module_path

    async def _generate_with_module(self, request: ImageGenerationRequest) -> list[GeneratedImage]:
        model_name = self.resolve_model_name(request.model)
        module = self.load_module(model_name, self.resolve_module_path(model_name))
        try:
            generated = await self.invoke_generate(module, request, model_name)
            if not generated:
                raise RuntimeError(f"local image model '{model_name}' produced no images")
            return generated[:4]
        finally:
            await self.teardown_module(module)

    @staticmethod
    async def invoke_generate(
        module: ModuleType,
        request: ImageGenerationRequest,
        model_name: str,
    ) -> list[GeneratedImage]:
        generate = _callable_module_attr(module, "generate", f"local image model '{model_name}' must define generate(request)")
        result = await _invoke_callable(generate, request)
        images = _generated_image_list(result, model_name)
        for image in images:
            if image.source == "unknown":
                image.source = model_name
        return images

    async def teardown_module(self, module: ModuleType) -> None:
        cleanup = _optional_callable_module_attr(module, "cleanup")
        try:
            if cleanup is not None:
                await _invoke_callable(cleanup)
        finally:
            self.unload_module(module)
            gc.collect()
            best_effort_release_vram()

    @staticmethod
    def load_module(model_name: str, module_path: Path) -> ModuleType:
        qualified_name = f"image_models.{model_name}_{secrets.token_hex(8)}"
        spec = importlib.util.spec_from_file_location(qualified_name, module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to load local image model module: {module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[qualified_name] = module
        spec.loader.exec_module(module)
        return module

    @staticmethod
    def unload_module(module: ModuleType) -> None:
        sys.modules.pop(module.__name__, None)


def best_effort_release_vram() -> None:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


async def _invoke_callable(call: Callable[..., object], *args: object) -> object:
    if inspect.iscoroutinefunction(call):
        return await call(*args)
    return await asyncio.to_thread(call, *args)


def _callable_module_attr(module: ModuleType, name: str, error_message: str) -> Callable[..., object]:
    attr = getattr(module, name, None)
    if not callable(attr):
        raise RuntimeError(error_message)
    return attr


def _optional_callable_module_attr(module: ModuleType, name: str) -> Callable[[], object] | None:
    attr = getattr(module, name, None)
    if attr is None:
        return None
    if not callable(attr):
        raise RuntimeError(f"local image model attribute '{name}' must be callable")
    return attr


def _generated_image_list(value: object, model_name: str) -> list[GeneratedImage]:
    if not isinstance(value, list):
        raise RuntimeError(f"local image model '{model_name}' must return list[GeneratedImage]")
    for image in value:
        if not isinstance(image, GeneratedImage):
            raise RuntimeError(f"local image model '{model_name}' must return list[GeneratedImage]")
    return value


def _openai_extra_body(request: ImageGenerationRequest) -> dict[str, object] | None:
    extra_body: dict[str, object] = {}
    if request.negative:
        extra_body["negative_prompt"] = request.negative
    if request.seed is not None:
        extra_body["seed"] = request.seed
    return extra_body or None


def _decode_openrouter_images(payload: object, *, source: str) -> list[GeneratedImage]:
    data = _json_object(payload, "OpenRouter image response")
    choices = _json_array(data.get("choices"), "choices")
    if not choices:
        return []
    first_choice = _json_object(choices[0], "choice")
    message = _json_object(first_choice.get("message"), "message")
    images: list[GeneratedImage] = []
    for index, item in enumerate(_json_array(message.get("images", ()), "images"), start=1):
        image = _json_object(item, "image")
        image_url = _required_text(_json_object(image.get("image_url"), "image_url"), "url")
        images.append(
            GeneratedImage(
                content=_decode_image_url(image_url),
                filename=f"image-{index}.png",
                source=source,
            )
        )
    return images[:4]


def _json_object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"{label} must be a JSON object")
    return value


def _json_array(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise RuntimeError(f"{label} must be a JSON array")
    return value


def _required_text(payload: Mapping[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"{key} must be a non-empty string")
    return value


def _decode_image_url(image_url: str) -> bytes:
    if image_url.startswith("data:"):
        _, encoded = image_url.split(",", 1)
        return base64.b64decode(encoded)
    raise RuntimeError("OpenRouter returned non-data-url image response")


def _openrouter_image_config(size: str) -> dict[str, str]:
    config: dict[str, str] = {}
    normalized = size.lower()
    aspect_ratio_map = {
        "1024x1024": "1:1",
        "832x1248": "2:3",
        "1248x832": "3:2",
        "864x1184": "3:4",
        "1184x864": "4:3",
        "896x1152": "4:5",
        "1152x896": "5:4",
        "768x1344": "9:16",
        "1344x768": "16:9",
        "1536x672": "21:9",
    }
    if normalized in aspect_ratio_map:
        config["aspect_ratio"] = aspect_ratio_map[normalized]
    size_labels = (("4k", "4K"), ("2k", "2K"), ("1k", "1K"))
    for prefix, label in size_labels:
        if normalized.startswith(prefix):
            config["image_size"] = label
            break
    return config


def _openrouter_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    if os.getenv("LLM_HTTP_REFERER"):
        headers["HTTP-Referer"] = os.getenv("LLM_HTTP_REFERER", "")
    if os.getenv("LLM_X_TITLE"):
        headers["X-Title"] = os.getenv("LLM_X_TITLE", "")
    return headers


def _parse_model_list(raw_models: str | None) -> tuple[str, ...]:
    if not raw_models:
        return ()
    return tuple(model.strip() for model in raw_models.split(",") if model.strip())


def _normalized_backend_name(raw_backend: str) -> str:
    backend = raw_backend.lower()
    return "api" if backend == "openrouter" else backend


def _resolve_api_key(api_style: str) -> str | None:
    if api_style == "openai-images":
        return os.getenv("IMAGE_API_KEY") or os.getenv("OPENAI_API_KEY")
    return os.getenv("IMAGE_API_KEY") or os.getenv("OPENROUTER_API_KEY")


def _resolve_openai_base_url(api_url: str | None) -> str | None:
    if not api_url:
        return None
    suffix = "/images/generations"
    if api_url.endswith(suffix):
        return api_url[: -len(suffix)]
    return api_url


def _is_retryable_openai_error(exc: Exception) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in {408, 409, 429} or exc.status_code >= 500
    return False


def _normalize_openai_error(exc: Exception, model_name: str) -> RuntimeError:
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status_code is not None:
        body = response.text.strip() if response is not None and getattr(response, "text", None) else ""
        detail = body or str(exc)
        return RuntimeError(f"image generation failed for model '{model_name}': {status_code} {detail}")
    if isinstance(exc, APIStatusError):
        body = exc.response.text.strip() if exc.response is not None else ""
        detail = body or str(exc)
        return RuntimeError(f"image generation failed for model '{model_name}': {exc.status_code} {detail}")
    return RuntimeError(f"image generation failed for model '{model_name}': {exc}")


def _raise_for_status_with_body(response: httpx.Response, context: str) -> None:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        body = response.text.strip()
        detail = body if body else "<empty response body>"
        raise RuntimeError(f"{context}: {response.status_code} {detail}") from exc
