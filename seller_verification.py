"""Passive AntSeed evidence. No probes, prompt forwarding or per-day spend."""
from __future__ import annotations

import hashlib
import logging
import os
import re
from functools import cache
from pathlib import Path

_MAX_TEXT = 4096
_MAX_NAME = 256


@cache
def _encoding():
    """Only use the pinned, prewarmed cache. Never fetch ranks on a cache miss."""
    directory = os.getenv("TIKTOKEN_CACHE_DIR")
    if not directory:
        return None
    url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
    path = Path(directory) / hashlib.sha1(url.encode()).hexdigest()
    try:
        if hashlib.sha256(path.read_bytes()).hexdigest() != (
                "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"):
            return None
        import tiktoken
        return tiktoken.get_encoding("o200k_base")
    except Exception as exc:
        logging.getLogger(__name__).warning("Seller tokenizer unavailable (%s)", type(exc).__name__)
        return None


def sample(offer: dict, response: dict) -> tuple:
    """Snapshot only bounded scalar fields for the existing route writer."""
    def name(value):
        return value if isinstance(value, str) and len(value) <= _MAX_NAME else ""

    text = response.get("text")
    count = response.get("tokens_out")
    message = response.get("provider_message") or {}
    if (not isinstance(text, str) or not 1 <= len(text) <= _MAX_TEXT
            or type(count) is not int or count < 0 or response.get("tool_calls")
            or response.get("tokens_reasoning") or not isinstance(message, dict)
            or any(message.get(k) for k in ("reasoning", "reasoning_content", "reasoning_details", "audio"))):
        text, count = "", None
    return name(offer.get("wire_model_id")), name(response.get("raw_model")), text, count


def _identity(name: str) -> str:
    from sources.antseed import _split_variant, _split_vendor, canon_service

    base = canon_service(_split_variant(name)[0])
    # Providers sometimes return a qualified name (qwen/qwen-..., etc.)
    # even when the seller advertised an unqualified one.
    vendor, rest = _split_vendor(base)
    if base.startswith("meta-llama-") and not rest.startswith("llama-"):
        base = base.removeprefix("meta-")
    elif vendor and (vendor == _split_vendor(rest)[0] or vendor == "openai"
                   or base.startswith(("anthropic-", "google-", "meta-llama-"))):
        base = rest
    return re.sub(r"-20\d\d-?\d\d-?\d\d$", "", base)


def check(family: str, wire: str, reported: str, text: str, count: int | None) -> bool | None:
    """A contradictory model ID is negative evidence. Echoing the request
    is never positive evidence. Check visible output independently where
    we have a local tokenizer, allowing for non-canonical token splits."""
    claimed = _identity(family.partition("@")[0])
    actual = _identity(reported)
    if actual and actual not in (claimed, _identity(wire)):
        return False
    if count is None or not re.match(r"^gpt-(4o|4-1|5|6)(-|$)", claimed):
        return None
    encoding = _encoding()
    if encoding is None:
        return None
    expected = len(encoding.encode_ordinary(text))
    if expected < 64:
        return None
    delta = abs(count - expected)
    if delta <= max(2, expected * 0.03):
        return True
    if delta > expected * 0.15:
        return False
    return None
