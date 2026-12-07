# embedding_rate_limit.py
# Cohere calls (embed texts, page images and queries; rerank), batched and rate limited.

import numpy as np
import io
import base64
import time
from PIL import Image
import config
from config import COHERE_API_KEY
import cohere
from rate_limiter import QuotaExceededError, RateLimiter, cohere_rate_limiter

# Constants
MAX_PIXELS = 1568 * 1568  # Cohere image size limit
EMBED_MODEL = "embed-v4.0"
MAX_TEXTS_PER_CALL = 96  # Cohere limit per embed request
MAX_IMAGES_PER_CALL = 96
# Cohere allows 20MB of images per request; leave headroom for the rest of the payload
MAX_IMAGE_BYTES_PER_CALL = 18 * 1024 * 1024
# On a per-minute 429, wait this long and retry (up to RATE_LIMIT_RETRIES times)
RATE_LIMIT_RETRY_SECONDS = 30
RATE_LIMIT_RETRIES = 2
# Override with COHERE_RERANK_MODEL in config.py (e.g. a newer rerank model)
RERANK_MODEL = getattr(config, "COHERE_RERANK_MODEL", "rerank-v3.5")

# Initialize Cohere client
co_client = cohere.ClientV2(api_key=COHERE_API_KEY)

# Trial keys allow 10 rerank requests per minute, separately from embeddings
cohere_rerank_limiter = RateLimiter(max_calls=10, period=60.0)


def rerank_texts(query, texts, top_n, wait=False):
    """
    Order texts by relevance to the query with Cohere Rerank.

    Args:
        wait: False (the app): never block; return None when the per-minute limit
            is reached or the call fails, so the caller keeps vector-search order.
            True (evaluation): wait for the rate limiter and raise on failure, so
            results are never silently un-reranked.

    Returns:
        [(index into texts, relevance score)], best first; or None (wait=False only).
    """
    if not texts:
        return []
    if wait:
        cohere_rerank_limiter.acquire()
    elif not cohere_rerank_limiter.try_acquire():
        print("Rerank limit reached; using vector-search order")
        return None
    try:
        response = co_client.rerank(
            model=RERANK_MODEL,
            query=query,
            documents=texts,
            top_n=min(top_n, len(texts)),
        )
        return [(result.index, result.relevance_score) for result in response.results]
    except Exception as e:
        if wait:
            if _is_monthly_quota_error(e):
                raise QuotaExceededError(QUOTA_MESSAGE) from e
            raise
        print(f"Rerank error: {e}")
        return None

def resize_image(pil_image):
    """Resize image if too large for embedding API"""
    org_width, org_height = pil_image.size
    if org_width * org_height > MAX_PIXELS:
        scale_factor = (MAX_PIXELS / (org_width * org_height)) ** 0.5
        new_width = int(org_width * scale_factor)
        new_height = int(org_height * scale_factor)
        return pil_image.resize((new_width, new_height))
    return pil_image

def _encode(pil_image, img_format, **options):
    with io.BytesIO() as buffer:
        pil_image.save(buffer, format=img_format, **options)
        return buffer.getvalue()


def base64_from_image(pil_image):
    """
    Encode a page image as a data URI for Cohere: PNG or JPEG, whichever is smaller.

    Rendered PDF pages arrive as uncompressed PPM (several MB each), so they are
    always re-encoded. PNG is smaller for text pages, JPEG for photos; smaller
    payloads mean more pages per embed call.
    """
    pil_image = resize_image(pil_image).convert("RGB")
    png = _encode(pil_image, "PNG")
    jpeg = _encode(pil_image, "JPEG", quality=90)
    img_format, img_bytes = ("png", png) if len(png) <= len(jpeg) else ("jpeg", jpeg)
    return f"data:image/{img_format};base64," + base64.b64encode(img_bytes).decode("utf-8")

QUOTA_MESSAGE = (
    "Cohere API quota used up: trial keys are limited to 1,000 API calls per month. "
    "Wait for the monthly reset, or use a production key "
    "(https://dashboard.cohere.com/api-keys)."
)


def _is_monthly_quota_error(error):
    text = str(error).lower()
    return "429" in text and "month" in text


def _is_rate_limit_error(error):
    return getattr(error, "status_code", None) == 429 or "status_code: 429" in str(error)


def _embed_call(**kwargs):
    """
    One rate-limited embed request; returns the list of float vectors.

    Retries per-minute 429s after a pause. Raises QuotaExceededError on the monthly
    cap (retrying would only waste time) and re-raises any other error.
    """
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        cohere_rate_limiter.acquire()
        try:
            response = co_client.embed(model=EMBED_MODEL, embedding_types=["float"], **kwargs)
            return [np.array(vector) for vector in response.embeddings.float]
        except Exception as e:
            if _is_monthly_quota_error(e):
                raise QuotaExceededError(QUOTA_MESSAGE) from e
            if _is_rate_limit_error(e) and attempt < RATE_LIMIT_RETRIES:
                print(f"Cohere rate limit hit; retrying in {RATE_LIMIT_RETRY_SECONDS}s")
                time.sleep(RATE_LIMIT_RETRY_SECONDS)
                continue
            raise


def embed_texts(texts, input_type="search_document"):
    """
    Embed texts, up to MAX_TEXTS_PER_CALL per API call.

    Returns one vector per text, in order. Raises QuotaExceededError or the API
    error instead of returning partial results.
    """
    vectors = []
    for start in range(0, len(texts), MAX_TEXTS_PER_CALL):
        batch = list(texts[start:start + MAX_TEXTS_PER_CALL])
        batch_vectors = _embed_call(input_type=input_type, texts=batch)
        if len(batch_vectors) != len(batch):
            raise RuntimeError(f"Cohere returned {len(batch_vectors)} embeddings for {len(batch)} texts")
        vectors.extend(batch_vectors)
    return vectors


def _image_batches(encoded_images):
    """Group base64 images so each request stays under the size and count limits."""
    batch, batch_bytes = [], 0
    for image in encoded_images:
        if batch and (batch_bytes + len(image) > MAX_IMAGE_BYTES_PER_CALL
                      or len(batch) == MAX_IMAGES_PER_CALL):
            yield batch
            batch, batch_bytes = [], 0
        batch.append(image)
        batch_bytes += len(image)
    if batch:
        yield batch


def embed_images(images):
    """
    Embed PIL images (e.g. PDF pages), as many per API call as the size limit allows.

    Returns one vector per image, in order. Raises like embed_texts.
    """
    vectors = []
    for batch in _image_batches([base64_from_image(image) for image in images]):
        inputs = [{"content": [{"type": "image", "image": image}]} for image in batch]
        batch_vectors = _embed_call(input_type="search_document", inputs=inputs)
        if len(batch_vectors) != len(batch):
            raise RuntimeError(f"Cohere returned {len(batch_vectors)} embeddings for {len(batch)} images")
        vectors.extend(batch_vectors)
    return vectors


def get_query_embedding(query):
    """
    Embed a search query.

    Returns None if the call fails, but raises QuotaExceededError so the app can
    say the quota is used up instead of "no results".
    """
    try:
        return embed_texts([query], input_type="search_query")[0]
    except QuotaExceededError:
        raise
    except Exception as e:
        print(f"Query embedding error: {e}")
        return None

def get_rate_limiter_stats():
    """Get current rate limiter statistics"""
    return cohere_rate_limiter.get_stats()