"""Bounded decoding shared by chat attachments and administrator uploads."""

from __future__ import annotations

import base64
import binascii


class UploadError(ValueError):
    """A validation error whose message is safe to show to the uploader."""


def decode_upload(data: object, *, max_bytes: int, allow_data_url: bool = False) -> bytes:
    """Check encoded length before allocating decoded bytes; never trust file.size."""
    if not isinstance(data, str) or not data:
        raise UploadError("Tệp tải lên trống hoặc dữ liệu không hợp lệ. Vui lòng chọn lại tệp.")
    limit_message = f"Tệp đính kèm vượt quá giới hạn {max_bytes // (1024 * 1024)} MB."
    max_encoded = 4 * ((max_bytes + 2) // 3)
    # Data-URL headers are small. Bound the entire input before splitting/copying.
    if len(data) > max_encoded + (256 if allow_data_url else 0):
        raise UploadError(limit_message)
    if data.startswith("data:"):
        header, separator, data = data.partition(",")
        if not allow_data_url or not separator or len(header) > 255 or not header.endswith(";base64"):
            raise UploadError("Dữ liệu tệp không hợp lệ. Vui lòng chọn lại tệp.")
    if len(data) > max_encoded:
        raise UploadError(limit_message)
    try:
        content = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise UploadError("Dữ liệu tệp không hợp lệ. Vui lòng chọn lại tệp.") from None
    if len(content) > max_bytes:
        raise UploadError(limit_message)
    if not content:
        raise UploadError("Tệp tải lên trống. Vui lòng chọn tệp có nội dung.")
    return content
