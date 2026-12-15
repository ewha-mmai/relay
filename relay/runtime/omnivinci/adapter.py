"""Entry point for native OmniVinci packed-feature inference.

Input validation/serialization lives in packed_input; the model-specific layer
loop and selection operations live in decoder. Evaluation configures decoder
initial-input hooks explicitly before invoking this entry point.
"""

from . import decoder
from .packed_input import PackedInput, load_packed, save_packed

run_packed = decoder.run_packed
load_native_prior = decoder.load_native_prior
