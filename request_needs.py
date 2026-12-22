"""Capability needs derived from the request itself.

The engine's `meets_req` only asks for a capability that the contract names in
`requirements.needs` (or that it can see in `tools` / `response_format`). Images
live inside message content, so the host adds `vision` here, once, before every
rank and execute: a published route, a `profile:*` and a raw `policy_ir` then
all drop models that cannot read images, exactly as automatic routes already do.
"""

IMAGE_PARTS = ("image_url", "input_image")


def has_image(messages) -> bool:
    """Whether any message carries an image content part. One pass over the
    parts already in memory, stopping at the first image: no I/O."""
    if not isinstance(messages, list):
        return False
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") in IMAGE_PARTS for part in content):
            return True
    return False


def with_derived_needs(contract: dict) -> dict:
    """Return `contract` with `vision` added to `requirements.needs` when a
    message carries an image. The caller's dict is never mutated, and a request
    without images is returned as is, so it ranks exactly as before."""
    requirements = contract.get("requirements") or {}
    needs = requirements.get("needs") or []
    if "vision" in needs or not has_image(contract.get("messages")):
        return contract
    return {**contract, "requirements": {**requirements, "needs": sorted({*needs, "vision"})}}
