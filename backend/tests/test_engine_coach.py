import json

import httpx2 as httpx
import pytest

from app.coach import Coach
from app.engine import Pulse
from tests.conftest import END


@pytest.fixture(scope="module")
def pulse(artifacts):
    return Pulse(artifacts, end=END)


def test_today_has_a_single_recommendation(pulse):
    for key in pulse.athletes:
        t = pulse.today(key)
        assert sum(o["recommended"] for o in t["options"]) == 1
        assert t["recommendation"]["key"] in {o["key"] for o in t["options"]}
        assert 1 <= t["readiness"]["score"] <= 99
        json.dumps(t)  # plain JSON


def test_illness_warning_means_rest(pulse):
    t = pulse.today("priya")
    assert t["illness"]["flag"]
    assert t["recommendation"]["key"] == "rest"


def test_load_spike_blocks_the_planned_session(pulse):
    t = pulse.today("sam")
    assert t["training"]["acwr"] > 1.5
    assert t["recommendation"]["key"] in {"rest", "easy"}


def test_more_training_means_lower_forecast(pulse):
    a, f = pulse._get("maya")
    easy = pulse.evaluate(a, f, 30, 3)["forecast"]["mid"]
    hard = pulse.evaluate(a, f, 120, 8)["forecast"]["mid"]
    assert hard < easy


def test_template_coach_uses_the_numbers(pulse):
    note = Coach(api_key="").write(pulse.coach_facts("priya"))["note"]
    for heading in ("**Today**", "**Why**", "**Plan**", "**Watch for**"):
        assert heading in note
    assert "doctor" in note


def test_claude_request_shape(pulse):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "**Today**: Rest."}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 800, "output_tokens": 6},
            },
        )

    coach = Coach(api_key="sk-test", model="claude-sonnet-5-5")
    assert coach.mode == "claude"
    coach._client = coach._client.with_options(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    out = coach.write(pulse.coach_facts("sam"))
    assert seen["url"].endswith("/v1/messages")
    assert seen["body"]["model"] == "claude-sonnet-5-5"
    assert "not medical advice" in seen["body"]["system"]
    facts = json.loads(seen["body"]["messages"][0]["content"].removeprefix("Today's data:\n"))
    assert facts["athlete"] == "Sam"
    assert out["note"] == "**Today**: Rest."
