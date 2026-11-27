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


def test_sync_loop_follows_direction_and_name(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from app.camera import manager as mgr

    sm = SimpleNamespace(direction="EXIT")
    pipeline = SimpleNamespace(camera_name="Chiqish", camera_direction="EXIT", state_machine=sm,
                               source_url="rtsp://cam/102")
    m = mgr.CameraManager.__new__(mgr.CameraManager)
    m.cfg = SimpleNamespace(camera_sync_seconds=0, backend_url="", backend_token="")
    m.pipelines = {"cam-exit": pipeline}
    cams = [{"code": "cam-exit", "name": "Kirish (test)", "direction": "ENTRY", "rtsp_url": "rtsp://cam/102"}]
    monkeypatch.setattr(mgr, "fetch_backend_cameras", lambda *a, **k: cams)

    async def one_round():
        task = asyncio.create_task(m.sync_loop())
        await asyncio.sleep(0.05)
        task.cancel()

    asyncio.run(one_round())
    assert pipeline.camera_direction == "ENTRY" and sm.direction == "ENTRY"
    assert pipeline.camera_name == "Kirish (test)"
