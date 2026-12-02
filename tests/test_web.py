from pathlib import Path

from fastapi.testclient import TestClient

from ppe_detection.web import create_app

BINARY = {"Content-Type": "application/octet-stream"}


def test_inference_route_handles_busy_slot_and_missing_model(workspace, photo):
    app = create_app(None, workspace=workspace, store_path=Path(workspace.settings["store"]))
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/training.html").status_code == 200
        assert client.get("/api/status").json() == {
            "ready": False,
            "preview": False,
            "paused": False,
        }
        with workspace.lock():
            assert client.post("/api/predict", content=photo, headers=BINARY).status_code == 423
        assert client.post("/api/predict", content=photo, headers=BINARY).status_code == 503
        assert client.post("/api/predict", content=b"bad", headers=BINARY).status_code == 422


def test_schedule_route_rejects_invalid_settings_and_persists_valid_choices(workspace):
    app = create_app(None, workspace=workspace, store_path=Path(workspace.settings["store"]))
    update = {
        "weekday": 2,
        "hour": 7,
        "minute": 15,
        "timezone": "Asia/Yekaterinburg",
        "minimum": 101,
    }
    with TestClient(app, base_url="http://localhost") as client:
        assert (
            client.put("/api/schedule", json={**update, "timezone": "Missing/Zone"}).status_code
            == 422
        )
        assert client.put("/api/schedule", json=update).status_code == 200

    fresh_app = create_app(None, workspace=workspace, store_path=Path(workspace.settings["store"]))
    with TestClient(fresh_app, base_url="http://localhost") as client:
        assert client.get("/api/schedule").json()["schedule"] == update
