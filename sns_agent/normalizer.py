from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence

from bs4 import BeautifulSoup, NavigableString, Tag
from bs4.element import PageElement

from .schemas import MediaAttachment, NormalizedPost

MENTION_RE = re.compile(r"@([A-Za-z0-9_.-]+)")
URL_RE = re.compile(r"https?://[^\s]+")
TRUTH_HANDLE_RE = re.compile(r"/@([A-Za-z0-9_.-]+)")
LEADING_MENTION_RE = re.compile(r"^@([A-Za-z0-9_.-]+)\s*")
JsonObject = Mapping[str, object]


def _render_node(node: PageElement) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""

    if node.name == "br":
        return "\n"
    if node.name in {"p", "div", "li"}:
        inner = "".join(_render_node(child) for child in node.children)
        return f"{inner}\n"
    return "".join(_render_node(child) for child in node.children)


def _split_leading_mentions(text: str) -> tuple[list[str], str]:
    mentions: list[str] = []
    remaining = text
    while True:
        match = LEADING_MENTION_RE.match(remaining)
        if match is None:
            return mentions, remaining.strip()
        mentions.append(match.group(1))
        remaining = remaining[match.end():]


def normalize_text(html: str) -> tuple[str, list[str]]:
    soup = BeautifulSoup(html or "", "lxml")
    urls: list[str] = []

    for anchor in soup.find_all("a"):
        href = anchor.get("href")
        if href:
            urls.append(href)
        handle_match = TRUTH_HANDLE_RE.search(href or "")
        if handle_match and not anchor.get_text(strip=True).startswith("@"):
            anchor.string = f"@{handle_match.group(1)}"

    raw = "".join(_render_node(child) for child in soup.children)
    raw = raw.replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
    plain_text = "\n".join(line for line in lines if line).strip()

    expanded_urls = list(dict.fromkeys(urls + URL_RE.findall(plain_text)))
    return plain_text, expanded_urls


def normalize_status(payload: JsonObject) -> NormalizedPost:
    account = _object_field(payload, "account")
    plain_text, expanded_urls = normalize_text(_text_field(payload, "content"))
    leading_mentions, command_text = _split_leading_mentions(plain_text)
    bot_username = os.getenv("TRUTHSOCIAL_USERNAME")
    if bot_username:
        leading_mentions = [mention for mention in leading_mentions if mention != bot_username]
    inline_mentions = [m.group(1) for m in MENTION_RE.finditer(command_text)]
    llm_text = command_text

    return NormalizedPost(
        post_id=_required_text_field(payload, "id"),
        author_handle=_required_text_field(account, "acct"),
        author_display_name=_text_field(account, "display_name") or _required_text_field(account, "acct"),
        parent_post_id=_optional_text_field(payload, "in_reply_to_id"),
        raw_content=_text_field(payload, "content"),
        plain_text=plain_text,
        llm_text=llm_text,
        command_text=command_text,
        leading_mentions=leading_mentions,
        inline_mentions=inline_mentions,
        expanded_urls=expanded_urls,
        media=_media_attachments(payload),
        created_at=_optional_text_field(payload, "created_at"),
        quote_post_id=_optional_text_field(payload, "quote_id"),
        source_payload=dict(payload),
    )


def _media_attachments(payload: JsonObject) -> list[MediaAttachment]:
    return [_media_attachment(item) for item in _sequence_field(payload, "media_attachments")]


def _media_attachment(item: object) -> MediaAttachment:
    media = _require_object(item, "media attachment")
    return MediaAttachment(
        media_id=_required_text_field(media, "id"),
        media_type=_text_field(media, "type") or "unknown",
        url=_text_field(media, "url") or _text_field(media, "preview_url"),
        preview_url=_optional_text_field(media, "preview_url"),
        mime_type=_optional_text_field(media, "mime_type"),
    )


def _object_field(payload: JsonObject, key: str) -> JsonObject:
    return _require_object(payload.get(key), key)


def _require_object(value: object, label: str) -> JsonObject:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _sequence_field(payload: JsonObject, key: str) -> Sequence[object]:
    value = payload.get(key)
    if value is None:
        return []
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value
    raise ValueError(f"{key} must be a list")


def _required_text_field(payload: JsonObject, key: str) -> str:
    value = _optional_text_field(payload, key)
    if value is None:
        raise ValueError(f"{key} is required")
    return value


def _text_field(payload: JsonObject, key: str) -> str:
    return _optional_text_field(payload, key) or ""


def _optional_text_field(payload: JsonObject, key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    return str(value)
