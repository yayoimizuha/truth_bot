from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import html
from io import BytesIO
import json
import mimetypes
import os
import secrets
import shutil
from pathlib import Path

import av
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from PIL import Image, ImageOps, UnidentifiedImageError

JsonObject = Mapping[str, object]
OG_WIDTH = 1200
OG_HEIGHT = 630
OG_GUTTER = 12


@dataclass(slots=True)
class MediaItem:
    filename: str
    mime_type: str
    kind: str
    url: str
    poster_filename: str | None = None
    poster_mime_type: str | None = None
    poster_url: str | None = None

    @classmethod
    def from_json(cls, payload: JsonObject) -> MediaItem:
        return cls(
            filename=required_text(payload, "filename"),
            mime_type=required_text(payload, "mime_type"),
            kind=required_text(payload, "kind"),
            url=required_text(payload, "url"),
            poster_filename=optional_text(payload, "poster_filename"),
            poster_mime_type=optional_text(payload, "poster_mime_type"),
            poster_url=optional_text(payload, "poster_url"),
        )

    def to_json(self) -> dict[str, str]:
        payload = {
            "filename": self.filename,
            "mime_type": self.mime_type,
            "kind": self.kind,
            "url": self.url,
        }
        if self.poster_filename is not None:
            payload["poster_filename"] = self.poster_filename
        if self.poster_mime_type is not None:
            payload["poster_mime_type"] = self.poster_mime_type
        if self.poster_url is not None:
            payload["poster_url"] = self.poster_url
        return payload

    @property
    def preview_filename(self) -> str:
        return self.poster_filename or self.filename


@dataclass(slots=True)
class MediaPageMetadata:
    page_id: str
    items: list[MediaItem]

    @classmethod
    def from_json(cls, payload: JsonObject) -> MediaPageMetadata:
        return cls(
            page_id=required_text(payload, "page_id"),
            items=[MediaItem.from_json(require_object(item, "media item")) for item in sequence_field(payload, "items")],
        )

    def to_json(self) -> dict[str, object]:
        return {
            "page_id": self.page_id,
            "items": [item.to_json() for item in self.items],
        }


def require_object(value: object, label: str) -> JsonObject:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def required_text(payload: JsonObject, key: str) -> str:
    value = optional_text(payload, key)
    if value is None:
        raise ValueError(f"{key} is required")
    return value


def optional_text(payload: JsonObject, key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    return str(value)


def sequence_field(payload: JsonObject, key: str) -> Sequence[object]:
    value = payload.get(key)
    if value is None:
        return []
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value
    raise ValueError(f"{key} must be a list")


def storage_dir() -> Path:
    return Path(os.getenv("MEDIA_HOST_STORAGE_DIR", "media_host_storage"))


def ensure_storage_dir() -> Path:
    path = storage_dir()
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_filename(filename: str) -> str:
    name = Path(filename or "image").name
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in name) or "image"


def build_public_url(request: Request, page_id: str) -> str:
    return str(request.url_for("media_page", page_id=page_id))


def build_og_image_url(request: Request, page_id: str) -> str:
    return str(request.url_for("og_image", page_id=page_id))


def upload_password() -> str:
    return os.getenv("MEDIA_HOST_UPLOAD_PASSWORD", "")


def is_supported_mime_type(mime_type: str) -> bool:
    return mime_type.startswith("image/") or mime_type.startswith("video/")


def media_kind(mime_type: str) -> str:
    if mime_type.startswith("image/"):
        return "image"
    if mime_type.startswith("video/"):
        return "video"
    raise HTTPException(status_code=400, detail="only image and video files are supported")


def load_metadata(page_id: str) -> MediaPageMetadata:
    metadata_path = ensure_storage_dir() / page_id / "metadata.json"
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="page not found")
    try:
        return MediaPageMetadata.from_json(require_object(json.loads(metadata_path.read_text()), "metadata"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail="invalid metadata") from exc


def extract_video_poster(video_path: Path) -> Image.Image:
    try:
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise HTTPException(status_code=400, detail="video stream not found")
            for frame in container.decode(video=0):
                return frame.to_image().convert("RGB")
    except av.FFmpegError as exc:
        raise HTTPException(status_code=400, detail="invalid video file") from exc
    raise HTTPException(status_code=400, detail="video contains no decodable frames")


def save_video_poster(page_dir: Path, filename: str, video_path: Path) -> tuple[str, str]:
    poster_name = f"{Path(filename).stem}.poster.png"
    poster_path = page_dir / poster_name
    poster = extract_video_poster(video_path)
    try:
        poster.save(poster_path, format="PNG", optimize=True)
    finally:
        poster.close()
    return poster_name, "image/png"


def open_page_preview_images(page_id: str, items: list[MediaItem]) -> list[Image.Image]:
    page_dir = ensure_storage_dir() / page_id
    images: list[Image.Image] = []
    try:
        for item in items:
            image_path = page_dir / Path(item.preview_filename).name
            image = Image.open(image_path)
            image.load()
            images.append(image.convert("RGB"))
    except FileNotFoundError as exc:
        for image in images:
            image.close()
        raise HTTPException(status_code=404, detail="file not found") from exc
    except UnidentifiedImageError as exc:
        for image in images:
            image.close()
        raise HTTPException(status_code=500, detail="invalid stored image") from exc
    return images


def paste_image(canvas: Image.Image, source: Image.Image, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    fitted = ImageOps.fit(source, (x1 - x0, y1 - y0), method=Image.Resampling.LANCZOS)
    canvas.paste(fitted, (x0, y0))


def render_og_image(images: list[Image.Image]) -> bytes:
    count = min(len(images), 4)
    canvas = Image.new("RGB", (OG_WIDTH, OG_HEIGHT), color=(17, 17, 17))
    for image, box in zip(images[:count], og_layout_boxes(count), strict=False):
        paste_image(canvas, image, box)

    output = BytesIO()
    canvas.save(output, format="PNG", optimize=True)
    return output.getvalue()


def og_layout_boxes(count: int) -> list[tuple[int, int, int, int]]:
    mid_x = OG_WIDTH // 2
    mid_y = OG_HEIGHT // 2
    two_column = [
        (0, 0, mid_x - OG_GUTTER // 2, OG_HEIGHT),
        (mid_x + OG_GUTTER // 2, 0, OG_WIDTH, OG_HEIGHT),
    ]
    four_grid = [
        (0, 0, mid_x - OG_GUTTER // 2, mid_y - OG_GUTTER // 2),
        (mid_x + OG_GUTTER // 2, 0, OG_WIDTH, mid_y - OG_GUTTER // 2),
        (0, mid_y + OG_GUTTER // 2, mid_x - OG_GUTTER // 2, OG_HEIGHT),
        (mid_x + OG_GUTTER // 2, mid_y + OG_GUTTER // 2, OG_WIDTH, OG_HEIGHT),
    ]
    layouts = {
        1: [(0, 0, OG_WIDTH, OG_HEIGHT)],
        2: two_column,
        3: four_grid,
        4: four_grid,
    }
    return layouts.get(count, [])


app = FastAPI()
basic_auth = HTTPBasic(auto_error=False)


def require_upload_auth(credentials: HTTPBasicCredentials | None) -> None:
    password = upload_password()
    if not password:
        return
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="upload authentication required",
            headers={"WWW-Authenticate": "Basic"},
        )
    username_ok = secrets.compare_digest(credentials.username, "upload")
    password_ok = secrets.compare_digest(credentials.password, password)
    if username_ok and password_ok:
        return
    raise HTTPException(
        status_code=401,
        detail="invalid upload credentials",
        headers={"WWW-Authenticate": "Basic"},
    )


@app.post("/media")
async def create_media_page(
    request: Request,
    files: list[UploadFile] = File(...),
    credentials: HTTPBasicCredentials | None = Depends(basic_auth),
):
    require_upload_auth(credentials)
    if not files:
        raise HTTPException(status_code=400, detail="at least one file is required")
    if len(files) > 4:
        raise HTTPException(status_code=400, detail="up to 4 files are supported")

    page_id = secrets.token_urlsafe(8)
    page_dir = ensure_storage_dir() / page_id
    page_dir.mkdir(parents=True, exist_ok=False)

    items: list[MediaItem] = []
    page_committed = False
    try:
        for index, upload in enumerate(files, start=1):
            mime_type = upload.content_type or "application/octet-stream"
            if not is_supported_mime_type(mime_type):
                raise HTTPException(status_code=400, detail="only image and video files are supported")

            kind = media_kind(mime_type)
            default_name = "image" if kind == "image" else "video"
            suffix = Path(upload.filename or "").suffix or mimetypes.guess_extension(mime_type) or ".bin"
            filename = f"{index}-{sanitize_filename(Path(upload.filename or default_name).stem)}{suffix}"
            target_path = page_dir / filename
            target_path.write_bytes(await upload.read())

            item = MediaItem(
                filename=filename,
                mime_type=mime_type,
                kind=kind,
                url=str(request.url_for("media_file", page_id=page_id, filename=filename)),
            )
            if kind == "video":
                poster_filename, poster_mime_type = save_video_poster(page_dir, filename, target_path)
                item.poster_filename = poster_filename
                item.poster_mime_type = poster_mime_type
                item.poster_url = str(request.url_for("media_file", page_id=page_id, filename=poster_filename))

            items.append(item)

        metadata = MediaPageMetadata(page_id=page_id, items=items)
        (page_dir / "metadata.json").write_text(json.dumps(metadata.to_json(), ensure_ascii=False, indent=2))
        page_committed = True
    finally:
        if not page_committed:
            shutil.rmtree(page_dir, ignore_errors=True)

    return {
        "page_id": page_id,
        "public_url": build_public_url(request, page_id),
    }


@app.get("/api/pages/{page_id}")
async def media_page_json(request: Request, page_id: str):
    metadata = load_metadata(page_id)
    return {
        "page_id": page_id,
        "public_url": build_public_url(request, page_id),
        "og_image_url": build_og_image_url(request, page_id),
        "items": [item.to_json() for item in metadata.items],
    }


@app.get("/m/{page_id}", name="media_page")
async def media_page(request: Request, page_id: str):
    metadata = load_metadata(page_id)
    items = metadata.items
    if not items:
        raise HTTPException(status_code=404, detail="page is empty")

    public_url = build_public_url(request, page_id)
    og_image_url = build_og_image_url(request, page_id)
    title = f"Generated Media {page_id}"
    body_media = "\n".join(render_media_item(item) for item in items)
    content = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{html.escape(title)}</title>
    <meta property="og:title" content="{html.escape(title, quote=True)}">
    <meta property="og:type" content="website">
    <meta property="og:url" content="{html.escape(public_url, quote=True)}">
    <meta property="og:image" content="{html.escape(og_image_url, quote=True)}">
    <style>
      body {{
        margin: 0;
        font-family: sans-serif;
        background: #111;
        color: #f5f5f5;
      }}
      main {{
        max-width: 960px;
        margin: 0 auto;
        padding: 24px;
      }}
      img {{
        display: block;
        width: 100%;
        height: auto;
        margin: 0 0 16px;
        border-radius: 12px;
      }}
      video {{
        display: block;
        width: 100%;
        height: auto;
        margin: 0 0 16px;
        border-radius: 12px;
      }}
    </style>
  </head>
  <body>
    <main>
      <h1>{html.escape(title)}</h1>
      {body_media}
    </main>
  </body>
</html>
"""
    return HTMLResponse(content)


def render_media_item(item: MediaItem) -> str:
    if item.kind == "video":
        poster_url = item.poster_url
        poster_attr = f' poster="{html.escape(poster_url, quote=True)}"' if poster_url else ""
        return (
            f'<video controls preload="metadata" playsinline{poster_attr}>'
            f'<source src="{html.escape(item.url, quote=True)}" type="{html.escape(item.mime_type, quote=True)}">'
            "Your browser does not support the video tag."
            "</video>"
        )
    return f'<img src="{html.escape(item.url, quote=True)}" alt="generated media" loading="lazy">'


@app.get("/og/{page_id}.png", name="og_image")
async def og_image(page_id: str):
    metadata = load_metadata(page_id)
    items = metadata.items
    if not items:
        raise HTTPException(status_code=404, detail="page is empty")
    images = open_page_preview_images(page_id, items)
    try:
        return Response(content=render_og_image(images), media_type="image/png")
    finally:
        for image in images:
            image.close()


@app.get("/media/{page_id}/{filename}", name="media_file")
async def media_file(page_id: str, filename: str):
    safe_name = Path(filename).name
    target_path = ensure_storage_dir() / page_id / safe_name
    if not target_path.exists():
        raise HTTPException(status_code=404, detail="file not found")
    return FileResponse(target_path)
