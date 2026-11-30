"""Shared helpers: API errors, request retry, node mixins and audio/image conversions."""

from .errors import (
    APIError,
    APITransientError,
    APIPermanentError,
    APIQuotaError,
    parse_error_response,
    scrub_secrets,
)

from .retry import (
    api_request_with_retry,
)

from .node_utils import (
    AlwaysExecuteMixin,
    InputCacheMixin,
    redact_secrets,
)

from .conversions import (
    tensor_to_pil,
    pil_to_tensor,
    tensor_to_base64,
    tensor_to_jpeg_bytes,
    mask_to_jpeg_bytes,
    bytes_to_tensor,
    audio_to_comfy,
    comfy_to_audio_bytes,
)

__all__ = [
    # errors
    "APIError",
    "APITransientError",
    "APIPermanentError",
    "APIQuotaError",
    "parse_error_response",
    "scrub_secrets",
    # retry
    "api_request_with_retry",
    # node_utils
    "AlwaysExecuteMixin",
    "InputCacheMixin",
    "redact_secrets",
    # conversions
    "tensor_to_pil",
    "pil_to_tensor",
    "tensor_to_base64",
    "tensor_to_jpeg_bytes",
    "mask_to_jpeg_bytes",
    "bytes_to_tensor",
    "audio_to_comfy",
    "comfy_to_audio_bytes",
]
