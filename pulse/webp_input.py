"""Normalize inline WebP blocks before forwarding to Extensa. No file or URL I/O."""
import base64
import binascii
from io import BytesIO


MAX_BODY = 32 << 20  # Extensa kMaxHttpBodyBytes
MAX_PIXELS = 16 << 20
MAX_RGB = 128 << 20


class WebPError(ValueError):
    pass


def _png(data, remaining):
    # Pillow is optional for the existing text and native image paths.
    try:
        from PIL import Image, ImageOps
        from PIL import WebPImagePlugin
    except ImportError as exc:
        raise WebPError("WebP decoder unavailable. Please use PNG or JPEG.") from exc
    if not WebPImagePlugin.SUPPORTED:
        raise WebPError("WebP decoder unavailable. Please use PNG or JPEG.")
    try:
        payload = b"".join(data.encode("ascii").split())
        raw = base64.b64decode(payload + b"=" * (-len(payload) % 4), validate=True)
        with Image.open(BytesIO(raw), formats=["WEBP"]) as src:
            pixels = src.width * src.height
            if pixels > MAX_PIXELS or 3 * pixels > remaining:
                raise WebPError("WebP exceeds the 16M pixel or 128 MiB decoded image limit.")
            # Stay on frame zero. Apply EXIF orientation once and strip metadata.
            frame = ImageOps.exif_transpose(src)
            if "A" in frame.getbands():
                rgb = Image.new("RGB", frame.size, "white")
                rgb.paste(frame, mask=frame.getchannel("A"))
            else:
                rgb = frame.convert("RGB")
            rgb.info.clear()
            out = BytesIO()
            rgb.save(out, format="PNG", compress_level=3)
            if out.tell() > MAX_BODY * 3 // 4:
                raise WebPError("WebP expands beyond the 32 MiB request limit. Reduce the image size.")
            return base64.b64encode(out.getbuffer()).decode("ascii"), 3 * pixels
    except WebPError:
        raise
    except (OSError, ValueError, SyntaxError, binascii.Error, Image.DecompressionBombError) as exc:
        raise WebPError("Invalid WebP image. Please resend a valid WebP, PNG or JPEG.") from exc


def normalize_webp(request):
    """Visit only message content, including nested Anthropic tool results."""
    remaining = MAX_RGB
    converted = 0

    def convert(data):
        nonlocal remaining, converted
        result, size = _png(data, remaining)
        remaining -= size
        converted += len(result)
        if converted > MAX_BODY:
            raise WebPError("Converted images exceed the 32 MiB request limit.")
        return result

    def visit(part):
        if isinstance(part, list):
            for child in part:
                visit(child)
        elif isinstance(part, dict):
            kind = part.get("type")
            if kind == "image":
                src = part.get("source")
                if isinstance(src, dict) and src.get("type") == "base64":
                    media = str(src.get("media_type", "")).partition(";")[0].strip().lower()
                    if media == "image/webp" and isinstance(src.get("data"), str):
                        src["data"] = convert(src["data"])
                        src["media_type"] = "image/png"
            elif kind in ("image_url", "input_image"):
                holder, key = part, "image_url"
                if isinstance(part.get(key), dict):
                    holder, key = part[key], "url"
                url = holder.get(key)
                if isinstance(url, str) and url[:15].lower() == "data:image/webp":
                    header, sep, encoded = url.partition(",")
                    fields = header.lower().split(";")
                    if sep and fields[0] == "data:image/webp" and "base64" in fields[1:]:
                        holder[key] = "data:image/png;base64," + convert(encoded)
            elif "content" in part:
                visit(part["content"])

    for field in ("messages", "input", "system"):
        visit(request.get(field))
    return bool(converted)
