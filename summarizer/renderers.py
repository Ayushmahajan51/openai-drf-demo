from rest_framework.renderers import BaseRenderer


class PlainTextRenderer(BaseRenderer):
    """Render a str response as text/plain.

    DRF error responses are dicts like {"detail": "..."}; those are rendered
    as just the detail message so every response from this API is plain text.
    """

    media_type = "text/plain"
    format = "txt"
    charset = "utf-8"

    def render(self, data, accepted_media_type=None, renderer_context=None) -> bytes:
        if data is None:
            return b""
        if isinstance(data, dict) and "detail" in data:
            data = data["detail"]
        return str(data).encode(self.charset)
