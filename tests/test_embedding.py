"""Cohere wrapper: batching, image encoding, quota and rate-limit handling, rerank fallback."""

import base64
import io

import numpy as np
import pytest
from PIL import Image

import embedding_rate_limit as erl
from rate_limiter import QuotaExceededError, RateLimiter


def test_texts_are_embedded_in_batches_of_96_in_order(cohere):
    texts = [f"text number {i}" for i in range(200)]
    vectors = erl.embed_texts(texts)
    assert [c[1] for c in cohere.calls] == [96, 96, 8]
    assert np.allclose(vectors[150], erl.embed_texts([texts[150]])[0])


def test_images_are_batched_by_payload_size(cohere, monkeypatch):
    images = [Image.new("RGB", (4, 4)) for _ in range(10)]
    for i, image in enumerate(images):
        image.info["tag"] = f"p{i}" + "#" * 1000  # ~1 KB payload each
    monkeypatch.setattr(erl, "MAX_IMAGE_BYTES_PER_CALL", 3500)
    assert len(erl.embed_images(images)) == 10
    assert [c[1] for c in cohere.calls] == [3, 3, 3, 1]
    assert all(c[2] <= 3500 for c in cohere.calls)

    cohere.calls.clear()
    monkeypatch.setattr(erl, "MAX_IMAGE_BYTES_PER_CALL", 18 * 1024 * 1024)
    erl.embed_images(images)
    assert [c[1] for c in cohere.calls] == [10], "a normal PDF's pages fit in one call"


def test_rendered_pages_are_sent_compressed_not_as_raw_ppm():
    # pdf2image returns pages as PPM; under the pixel cap they are not resized,
    # and must still be re-encoded rather than sent as multi-megabyte bitmaps
    buffer = io.BytesIO()
    Image.new("RGB", (1200, 1600), "white").save(buffer, format="PPM")
    page = Image.open(io.BytesIO(buffer.getvalue()))
    assert page.format == "PPM"

    uri = erl.base64_from_image(page)
    header, data = uri.split(",", 1)
    assert header in ("data:image/png;base64", "data:image/jpeg;base64")
    assert len(base64.b64decode(data)) < len(buffer.getvalue()) / 20


def test_photo_pages_use_jpeg_and_text_pages_png():
    rng = np.random.default_rng(0)
    photo = Image.fromarray(rng.integers(0, 255, (800, 600, 3), dtype=np.uint8))
    text_page = Image.new("RGB", (800, 600), "white")
    assert erl.base64_from_image(photo).startswith("data:image/jpeg")
    assert erl.base64_from_image(text_page).startswith("data:image/png")


def test_large_images_are_resized_to_the_pixel_cap():
    resized = erl.resize_image(Image.new("RGB", (4000, 3000)))
    assert resized.size[0] * resized.size[1] <= erl.MAX_PIXELS


def test_monthly_quota_raises_immediately_without_retrying(cohere):
    cohere.quota_after = 0
    with pytest.raises(QuotaExceededError, match="1,000 API calls per month"):
        erl.embed_texts(["a"])
    assert len(cohere.calls) == 1


def test_per_minute_limit_is_retried(cohere):
    cohere.minute_failures = 2
    assert len(erl.embed_texts(["a", "b"])) == 2
    assert [c[0] for c in cohere.calls] == ["error", "error", "texts"]


def test_per_minute_limit_beyond_retries_is_raised(cohere):
    cohere.minute_failures = 5
    with pytest.raises(Exception, match="429"):
        erl.embed_texts(["a"])


def test_query_embedding_raises_on_quota_and_returns_none_on_other_errors(cohere):
    cohere.quota_after = 0
    with pytest.raises(QuotaExceededError):
        erl.get_query_embedding("q")
    cohere.quota_after, cohere.minute_failures = None, 5
    assert erl.get_query_embedding("q") is None


def test_rerank_returns_none_on_failure_or_when_limited(cohere):
    cohere.rerank_fails = True
    assert erl.rerank_texts("q", ["a", "b"], 2) is None
    cohere.rerank_fails = False
    erl.cohere_rerank_limiter.calls.clear()
    results = [erl.rerank_texts("q", ["a", "b"], 2) for _ in range(12)]
    assert all(r is not None for r in results[:10]) and results[10] is None, "10 per minute"
    assert erl.rerank_texts("q", [], 5) == []


def test_rerank_with_wait_raises_quota_errors(cohere):
    cohere.quota_after = 0
    with pytest.raises(QuotaExceededError):
        erl.rerank_texts("q", ["a"], 1, wait=True)


def test_rate_limiter_is_a_sliding_window(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("rate_limiter.time.time", lambda: now[0])
    slept = []
    monkeypatch.setattr("rate_limiter.time.sleep", lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    limiter = RateLimiter(max_calls=2, period=60)
    assert limiter.try_acquire() and limiter.try_acquire()
    assert not limiter.try_acquire()
    now[0] += 30
    assert not limiter.try_acquire(), "still within 60 s of both calls"
    limiter.acquire()  # waits until the oldest call leaves the window
    assert slept and 29 < slept[0] <= 31
