"""In-memory codec fixtures and request-shape regression tests."""
import base64
import copy
from io import BytesIO
import unittest
from unittest.mock import patch

from PIL import Image
import webp_input as webp


def fixture(animated=False):
    dst = BytesIO()
    im = Image.new("RGBA", (224, 224), (255, 0, 0, 255))
    im.putpixel((0, 0), (0, 0, 0, 0))
    options = dict(save_all=True, append_images=[Image.new("RGB", im.size, "blue")]) if animated else {}
    im.save(dst, "WEBP", lossless=True, **options)
    return base64.b64encode(dst.getvalue()).decode("ascii")


def block(data):
    return dict(type="image", source=dict(type="base64", media_type="image/webp", data=data))


class WebPInput(unittest.TestCase):
    def verify(self, value):
        with Image.open(BytesIO(base64.b64decode(value))) as im:
            self.assertEqual((im.format, im.mode, im.size), ("PNG", "RGB", (224, 224)))
            self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(im.getpixel((100, 100)), (255, 0, 0))

    def test_tool_result_and_mixed_history(self):
        first, second = block(fixture()), block(fixture(True))
        req = dict(messages=[dict(role="user", content=[first]),
                             dict(role="user", content=[dict(type="tool_result", content=[second])])])
        self.assertTrue(webp.normalize_webp(req))
        for part in (first, second):
            self.assertEqual(part["source"]["media_type"], "image/png")
            self.verify(part["source"]["data"])
        self.assertFalse(webp.normalize_webp(req))

    def test_openai_forms_and_detail(self):
        url = "data:image/WEBP;base64," + fixture()
        parts = [dict(type="input_image", image_url=url),
                 dict(type="image_url", image_url=dict(url=url, detail="high"))]
        self.assertTrue(webp.normalize_webp(dict(input=[dict(type="message", content=parts)])))
        self.assertEqual(parts[1]["image_url"]["detail"], "high")
        for uri in (parts[0]["image_url"], parts[1]["image_url"]["url"]):
            self.assertTrue(uri.startswith("data:image/png;base64,"))
            self.verify(uri.partition(",")[2])

    def test_passthrough(self):
        req = dict(messages=[dict(content=[dict(type="text", text="data:image/webp;base64,foo"),
                    dict(type="image_url", image_url="https://example.invalid/file.webp"),
                    dict(type="image_url", image_url="data:image/png;base64,foo")])],
                   tools=[block("not an image")])
        original = copy.deepcopy(req)
        self.assertFalse(webp.normalize_webp(req))
        self.assertEqual(req, original)

    def test_invalid_and_size_limits(self):
        for bad in ("!bad", "", fixture()[:20]):
            with self.assertRaises(webp.WebPError):
                webp.normalize_webp(dict(messages=[block(bad)]))
        with patch.object(webp, "MAX_PIXELS", 10), self.assertRaises(webp.WebPError):
            webp.normalize_webp(dict(messages=[block(fixture())]))
        with patch.object(webp, "MAX_RGB", 224*224*3), self.assertRaises(webp.WebPError):
            webp.normalize_webp(dict(messages=[block(fixture()), block(fixture())]))
        with patch.object(webp, "MAX_BODY", 40), self.assertRaises(webp.WebPError):
            webp.normalize_webp(dict(messages=[block(fixture())]))


if __name__ == "__main__":
    unittest.main()
