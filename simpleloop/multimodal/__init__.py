"""Image inputs: decoding, the per-image items requests carry, and prompt placeholders.

A model that takes images declares an ``ImageSpec`` (``LoopCausalLM.image_spec``): the side in
pixels of the square cell one language-model token covers, and the placeholder token id. The
caller (``Engine.generate``, the HTTP front) decodes each image once into an ``ImageItem``
(``make_item``) and expands the prompt's placeholders to one token per cell
(``expand_prompt``). The expanded placeholders of an image carry a pseudo token id derived from
the image's content (``pad_id``, at least ``PAD_BASE``, never a vocabulary id), so the radix
prefix cache and the scheduler's prefix hashing key image tokens by content with no change of
their own: two prompts share KV through an image only when the image is the same. The model
maps those ids back before its embedding lookup and writes the image's encoder rows in their
place (``ForwardBatch.mm``).
"""

from simpleloop.multimodal.inputs import (
    PAD_BASE,
    ImageError,
    ImageItem,
    ImageOverlay,
    ImageSpec,
    MMBatch,
    expand_prompt,
    load_image,
    make_item,
    make_items,
    mm_batch,
)

__all__ = [
    "PAD_BASE",
    "ImageError",
    "ImageItem",
    "ImageOverlay",
    "ImageSpec",
    "MMBatch",
    "expand_prompt",
    "load_image",
    "make_item",
    "make_items",
    "mm_batch",
]
