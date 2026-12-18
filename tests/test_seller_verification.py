import pytest

import seller_verification as verification


@pytest.mark.parametrize("model", ["", "openai/gpt-5.5-2026-01-01", "gpt-5.5"])
def test_name_alone_cannot_verify(model):
    assert verification.check("gpt-5.5", "gpt-5.5", model, "", None) is None


def test_output_count_despite_echoed_name(monkeypatch):
    class Encoder:
        def encode_ordinary(self, text):
            return text.split()

    monkeypatch.setattr(verification, "_encoding", lambda: Encoder())
    text = " token" * 100
    for count, expected in [(100, True), (110, None), (120, False)]:
        sample = verification.sample({"wire_model_id": "gpt-5.5"}, {
            "raw_model": "gpt-5.5", "text": text, "tokens_out": count,
            "provider_message": {"role": "assistant", "content": text}})
        assert verification.check("gpt-5.5", *sample) is expected


@pytest.mark.parametrize("extra", [{"text": "x" * 4097}, {"tool_calls": [{}]},
                                   {"tokens_reasoning": 1}, {"tokens_out": "100"}])
def test_unsuitable_counts_are_ignored(extra):
    sample = verification.sample({}, {"text": "hello", "tokens_out": 100, **extra})
    assert sample[-2:] == ("", None)


def test_variant_and_vendor_do_not_create_false_contradictions():
    assert verification.check("claude-sonnet-4-6@web", "sonnet-4.6:web",
                              "anthropic/claude-sonnet-4-6", "", None) is None
    assert verification.check("qwen-3", "qwen-3", "qwen/qwen-3", "", None) is None
    assert verification.check("gpt-5.5", "gpt-5.5", "gpt-5.5-mini", "", None) is False


def test_cache_miss_never_fetches(monkeypatch, tmp_path):
    import tiktoken

    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _: pytest.fail("cold load"))
    verification._encoding.cache_clear()
    try:
        assert verification.check("gpt-5.5", "", "", " token" * 100, 100) is None
    finally:
        verification._encoding.cache_clear()
