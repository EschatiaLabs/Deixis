"""The answer endpoint over the Gradio HTTP API, with FAKE_MODEL=1 on CPU."""

import base64
import io
import json

import pytest
from app import app
from deixis_prompt import parse_task_answer
from starlette.testclient import TestClient


def png_data_uri() -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 30, 30)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def call_answer(client: TestClient, task: str, model: str = "deixis-0.8b", temperature: float = 0.0, seed=None) -> dict[str, str]:
    return call(client, "answer", [{"url": png_data_uri()}, "click the button", task, model, temperature, seed])


def call(client: TestClient, endpoint: str, data: list) -> dict[str, str]:
    response = client.post(f"/gradio/gradio_api/call/{endpoint}", json={"data": data})
    assert response.status_code == 200, response.text
    event_id = response.json()["event_id"]
    response = client.get(f"/gradio/gradio_api/call/{endpoint}/{event_id}")
    assert response.status_code == 200, response.text
    events: dict[str, str] = {}
    for block in response.text.split("\n\n"):
        event = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = line.removeprefix("data: ")
        if event:
            events[event] = data or ""
    return events


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize("task", ["click", "box", "drag"])
@pytest.mark.parametrize("model", ["deixis-0.8b", "deixis-4b", "deixis-0.8b-screen", "deixis-4b-screen"])
def test_answer_roundtrip(client, task, model):
    events = call_answer(client, task, model)
    assert "complete" in events, events
    (payload,) = json.loads(events["complete"])
    assert set(payload) == {"answer", "raw", "gpu_seconds"}
    assert payload["gpu_seconds"] >= 0
    parsed = parse_task_answer(payload["raw"], task)
    if parsed is None or parsed == "not_found":
        assert payload["answer"] == (None if parsed is None else "not_found")
    elif task == "click":
        assert payload["answer"] == {"x": parsed[0], "y": parsed[1]}
    elif task == "box":
        assert payload["answer"] == list(parsed)
    else:
        assert payload["answer"] == {"start": list(parsed["start"]), "end": list(parsed["end"])}


def test_fake_answers_cycle_through_recorded_answers(client):
    raws = {json.loads(call_answer(client, "click")["complete"])[0]["raw"] for _ in range(6)}
    assert len(raws) > 1


def test_fail_switch(client, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "1")
    events = call_answer(client, "click")
    assert "error" in events
    assert "complete" not in events


def test_unknown_task_rejected(client):
    events = call_answer(client, "hover")
    assert "error" in events


def test_sampled_answer_roundtrip(client):
    events = call_answer(client, "click", temperature=0.7, seed=12345)
    assert "complete" in events, events


def test_warm_endpoint(client):
    events = call(client, "warm", ["deixis-4b"])
    assert "complete" in events, events
    (payload,) = json.loads(events["complete"])
    assert payload["ready"] is True


def test_react_app_served_at_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "<div id=\"root\">" in response.text
