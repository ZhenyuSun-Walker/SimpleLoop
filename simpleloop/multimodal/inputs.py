"""Image items, their decoding and the prompt placeholders (see the package docstring)."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Pseudo token ids of image placeholders: PAD_BASE | 62 bits of the image's content hash. Every
# vocabulary is far below; the ids stay int64.
PAD_BASE = 1 << 62
_KEY_MASK = PAD_BASE - 1
# Pixels of one checkerboard square under transparent pixels, and its two grey levels (the
# reference processors composite RGBA images onto it).
_CHECKER, _LIGHT, _DARK = 8, 204, 153


class ImageError(ValueError):
    """An image input that cannot be used (unreadable, refused source, placeholder mismatch)."""


@dataclass(frozen=True)
class ImageSpec:
    """What a model that takes images needs from its callers: the side in pixels of the square
    cell one language-model token covers (images are padded to whole cells, never resized), the
    placeholder token id of the prompt (one per image, as the chat template writes it) and the
    width of the embeddings its encoder writes."""

    cell: int
    image_token_id: int
    hidden_size: int = 0

    def grid(self, height: int, width: int) -> tuple[int, int]:
        """(rows, columns) of cells, i.e. of language-model tokens, of an image."""
        return -(-height // self.cell), -(-width // self.cell)


@dataclass(eq=False)
class ImageItem:
    """One image of a request: its decoded pixels (HWC uint8 RGB, unpadded), its grid of
    tokens, the content key of its placeholders and, once placed, the index of its first
    placeholder in the prompt. ``embeds`` holds the encoder's rows on the device from the first
    forward that needs them until the forward with the image's last token (a long prompt is
    prefilled in chunks; a request that is retracted encodes its images again)."""

    pixels: np.ndarray
    grid: tuple[int, int]
    key: int
    offset: int = -1
    embeds: Any = field(default=None, repr=False)

    @property
    def length(self) -> int:
        return self.grid[0] * self.grid[1]

    @property
    def pad_id(self) -> int:
        return PAD_BASE | (self.key & _KEY_MASK)

    def __getstate__(self):  # (pickled across the engine's pipe: never with device rows)
        state = dict(self.__dict__)
        state["embeds"] = None
        return state


# ------------------------------------------------------------------- decoding
def _pil():
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImageError("image inputs need Pillow: pip install pillow") from e
    return Image


def composite_on_checkerboard(rgba: np.ndarray) -> np.ndarray:
    """RGBA uint8 [H, W, 4] -> RGB uint8 [H, W, 3] over an 8-pixel checkerboard of 204 / 153,
    rounded as ``(c * a + bg * (255 - a) + 127) // 255`` (the reference processors' rule)."""
    h, w, _ = rgba.shape
    y, x = np.ogrid[:h, :w]
    bg = np.where((y // _CHECKER + x // _CHECKER) % 2 == 0, _LIGHT, _DARK).astype(np.uint32)
    px = rgba.astype(np.uint32)
    alpha = px[:, :, 3:4]
    return ((px[:, :, :3] * alpha + bg[:, :, None] * (255 - alpha) + 127) // 255).astype(np.uint8)


def _from_pil(image) -> np.ndarray:
    # transparency (an alpha channel, a palette or a grey image with a transparent colour) is
    # composited onto the checkerboard; everything else is converted to RGB. No EXIF rotation:
    # the reference processors use the stored orientation.
    if image.has_transparency_data:
        return composite_on_checkerboard(np.asarray(image.convert("RGBA")))
    return np.array(image.convert("RGB"), dtype=np.uint8)


def _decode(data: bytes) -> np.ndarray:
    if data[:2] == b"\xff\xd8" and not data.endswith(b"\xff\xd9"):
        data += b"\xff\xd9"  # a JPEG cut short of its end marker still decodes (as the references do)
    try:
        with _pil().open(io.BytesIO(data)) as image:
            image.load()
            return _from_pil(image)
    except ImageError:
        raise
    except Exception as e:  # noqa: BLE001 - whatever the decoder raises on bad data
        raise ImageError(f"cannot decode the image: {type(e).__name__}: {e}") from None


def _from_array(a: np.ndarray) -> np.ndarray:
    if a.dtype != np.uint8:
        raise ImageError(f"image arrays must be uint8, got {a.dtype}")
    if a.ndim == 2:
        return np.ascontiguousarray(np.repeat(a[:, :, None], 3, axis=2))
    if a.ndim != 3 or a.shape[2] not in (1, 3, 4):
        raise ImageError(f"image arrays must be [H, W], [H, W, 1], [H, W, 3] or [H, W, 4], got {list(a.shape)}")
    if a.shape[2] == 1:
        return np.ascontiguousarray(np.repeat(a, 3, axis=2))
    if a.shape[2] == 4:
        return composite_on_checkerboard(a)
    return np.ascontiguousarray(a)


def _read_path(path: str, paths: bool | str) -> bytes:
    if paths is False:
        raise ImageError("local image paths are not accepted here (start the server with "
                         "--allowed-local-media-path DIR to allow files under DIR)")
    real = os.path.realpath(path)
    if isinstance(paths, str) and not isinstance(paths, bool):
        root = os.path.realpath(paths)
        if os.path.commonpath([root, real]) != root:
            raise ImageError(f"image path {path!r} is outside the allowed directory")
    try:
        with open(real, "rb") as f:
            return f.read()
    except OSError as e:
        raise ImageError(f"cannot read image file {path!r}: {e.strerror}") from None


def _from_string(s: str, paths: bool | str) -> bytes:
    if s.startswith("data:"):
        head, sep, payload = s.partition(",")
        if not sep or ";base64" not in head:
            raise ImageError("an image data URL must be base64: data:image/<type>;base64,<data>")
        try:
            return base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            raise ImageError("the image data URL holds invalid base64") from None
    if s.startswith(("http://", "https://")):
        raise ImageError("remote image URLs are not fetched: pass the image as a data URL "
                         "(data:image/png;base64,...), as bytes or as a local file")
    if s.startswith("file://"):
        return _read_path(s[len("file://"):], paths)
    if paths is not False and (os.path.isabs(s) or os.path.exists(s)):
        return _read_path(s, paths)
    try:  # plain base64 (SGLang's /generate takes it)
        return base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        raise ImageError("an image must be a data URL, base64 data or a readable local file") from None


def load_image(src: Any, paths: bool | str = True) -> tuple[np.ndarray, bytes | None]:
    """Decode an image to HWC uint8 RGB. ``src``: encoded bytes, a data URL, base64 text, a
    local path or ``file://`` URL (``paths``: True any, a directory only files under it, False
    none), a PIL image, or a uint8 array ([H, W] grey, [H, W, 3] RGB, [H, W, 4] RGBA). Returns the
    pixels and the encoded bytes they came from (None for decoded inputs)."""
    data = None
    if isinstance(src, str):
        data = _from_string(src, paths)
    elif isinstance(src, (bytes, bytearray, memoryview)):
        data = bytes(src)
    if data is not None:
        return _decode(data), data
    if isinstance(src, np.ndarray):
        return _from_array(src), None
    if type(src).__module__.startswith("torch") and hasattr(src, "numpy"):
        return _from_array(src.detach().cpu().numpy()), None
    Image = _pil()
    if isinstance(src, Image.Image):
        return _from_pil(src), None
    raise ImageError(f"unsupported image input of type {type(src).__name__}")


def content_key(pixels: np.ndarray, data: bytes | None) -> int:
    """64-bit key of an image's content (SHA-256, truncated): of its encoded bytes when it came
    encoded (decoding is deterministic, and the bytes are usually far fewer than the pixels), else
    of its pixels. (SHA-256 runs at 1.6 GB/s on a Xeon 6530P with SHA extensions, BLAKE2b at 0.8.)"""
    h = hashlib.sha256()
    if data is not None:
        h.update(b"enc:")
        h.update(data)
    else:
        h.update(b"rgb:%d:%d:" % pixels.shape[:2])
        h.update(np.ascontiguousarray(pixels).data)
    return int.from_bytes(h.digest()[:8], "little")


def make_item(src: Any, spec: ImageSpec, paths: bool | str = True) -> ImageItem:
    """Decode ``src`` (see ``load_image``) into an item of a model with ``spec``."""
    if isinstance(src, ImageItem):  # (a copy: the item is placed in this prompt, which sets its offset)
        return ImageItem(pixels=src.pixels, grid=src.grid, key=src.key)
    pixels, data = load_image(src, paths)
    if pixels.shape[0] == 0 or pixels.shape[1] == 0:
        raise ImageError("the image is empty")
    return ImageItem(pixels=pixels, grid=spec.grid(*pixels.shape[:2]), key=content_key(pixels, data))


_POOL = None
# threads that decode and hash a call's images (Pillow and hashlib release the interpreter lock)
DECODE_THREADS = 8


def make_items(srcs: list, spec: ImageSpec, paths: bool | str = True) -> list[ImageItem]:
    """``make_item`` of every source, on threads when there are several."""
    global _POOL
    if len(srcs) <= 1:
        return [make_item(s, spec, paths) for s in srcs]
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(DECODE_THREADS, thread_name_prefix="images")
    return list(_POOL.map(lambda s: make_item(s, spec, paths), srcs))


def expand_prompt(ids: list[int], items: list[ImageItem], spec: ImageSpec) -> list[int]:
    """The prompt with each image's placeholders expanded to one token per cell, carrying the
    image's pseudo id; sets each item's ``offset``. A run of consecutive placeholders is one
    image: a single placeholder (what the chat template writes) is expanded, a run of exactly
    the image's token count is taken as already expanded."""
    tok = spec.image_token_id
    out: list[int] = []
    k, i, n = 0, 0, len(ids)
    while i < n:
        if ids[i] != tok:
            out.append(ids[i])
            i += 1
            continue
        j = i
        while j < n and ids[j] == tok:
            j += 1
        if k >= len(items):
            raise ImageError(f"the prompt has more image placeholders than the {len(items)} image(s) given")
        item = items[k]
        if j - i not in (1, item.length):
            raise ImageError(f"image {k}: a run of {j - i} placeholders; expected 1 or the image's "
                             f"{item.length} tokens ({item.grid[0]} x {item.grid[1]} cells)")
        item.offset = len(out)
        out.extend([item.pad_id] * item.length)
        k, i = k + 1, j
    if k != len(items):
        raise ImageError(f"{len(items)} image(s) given but the prompt has {k} image placeholder(s) "
                         f"(token id {tok}, one per image)")
    return out


# ------------------------------------------------------- a forward's image rows
@dataclass(eq=False)
class ImageOverlay:
    """The image rows of a CUDA graph's batch (prefill and mixed graphs of a model that takes images):
    static buffers the graph reads, ``where(mask, vals, embeddings)`` row by row; a replay with image
    rows writes them first (``CudaGraphRunner``), one without clears ``mask`` if it is ``dirty``."""

    mask: Any  # [N] bool
    vals: Any  # [N, hidden]
    dirty: bool = False


@dataclass(eq=False)
class MMBatch:
    """The image rows of one forward: ``segments`` of (row of the forward's first token, item,
    first row of the item's embeddings, row count), in the forward's token order."""

    segments: list

    def items(self) -> list[ImageItem]:
        seen, out = set(), []
        for _, item, _, _ in self.segments:
            if id(item) not in seen:
                seen.add(id(item))
                out.append(item)
        return out


def mm_batch(reqs, starts: list[int], lens: list[int]) -> MMBatch | None:
    """The image rows of a forward over positions ``[starts[i], starts[i] + lens[i])`` of each
    request (requests in the forward's order), or None when it has none."""
    segments, row = [], 0
    for req, s, n in zip(reqs, starts, lens):
        items = getattr(req, "mm_items", None)
        if items:
            e = s + n
            for item in items:
                lo, hi = max(s, item.offset), min(e, item.offset + item.length)
                if lo < hi:
                    segments.append((row + lo - s, item, lo - item.offset, hi - lo))
        row += n
    return MMBatch(segments) if segments else None
