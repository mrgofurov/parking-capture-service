import httpx

from app.camera import backend_sync
from app.camera.backend_sync import by_code, fetch_backend_cameras, mask_url


def test_mask_url_hides_password():
    assert mask_url("rtsp://admin:s3cr%40t@192.168.1.64:554/Streaming/Channels/102") == \
        "rtsp://admin:***@192.168.1.64:554/Streaming/Channels/102"
    assert mask_url("rtsp://192.168.1.64:554/x") == "rtsp://192.168.1.64:554/x"
    assert mask_url("") == ""


def test_by_code_skips_cameras_without_stream():
    cams = [
        {"code": "cam-entry", "rtsp_url": "rtsp://a"},
        {"code": "cam-exit", "rtsp_url": ""},
    ]
    assert list(by_code(cams)) == ["cam-entry"]
    assert by_code(None) == {}


def test_fetch_sends_token_and_handles_errors(monkeypatch):
    seen = {}

    def fake_get(url, headers=None, timeout=None):
        seen["url"], seen["headers"] = url, headers
        return httpx.Response(200, json={"data": [{"code": "cam-entry", "rtsp_url": "rtsp://a"}, {"rtsp_url": "rtsp://no-code"}]})

    monkeypatch.setattr(backend_sync.httpx, "get", fake_get)
    cams = fetch_backend_cameras("http://backend:8085/", "tok")
    assert seen["url"] == "http://backend:8085/api/v1/anpr/capture-cameras"
    assert seen["headers"] == {"Authorization": "Bearer tok"}
    assert [c["code"] for c in cams] == ["cam-entry"]

    monkeypatch.setattr(backend_sync.httpx, "get", lambda *a, **k: httpx.Response(401, json={}))
    assert fetch_backend_cameras("http://backend:8085", "bad") is None

    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(backend_sync.httpx, "get", boom)
    assert fetch_backend_cameras("http://backend:8085", None) is None
