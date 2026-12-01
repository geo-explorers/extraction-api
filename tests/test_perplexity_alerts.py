"""Perplexity billing/quota refusals alert #infra-alerts through the shared
alert module; an invalid-key 401 does not."""

import asyncio
from datetime import datetime, timezone

import pytest

from src.decisions import DecisionError
from src.decisions import perplexity as pplx
from src.infrastructure import gemini_alerts as alerts

KEY = "pplx-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA999999"
QUOTA_BODY = "You exceeded your current quota, add credits at console.perplexity.ai"


@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr(alerts, "_send", out.append)
    monkeypatch.setattr(alerts, "_now", lambda: datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc))
    alerts._active.clear()
    yield out
    alerts._active.clear()


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (401, QUOTA_BODY, "http-401-billing"),
        (402, "payment required: add credits", "http-402-billing"),
        (429, QUOTA_BODY, "http-429-billing"),
        (401, "Invalid API key", None),
        (429, "Too many requests, slow down", None),
        (500, QUOTA_BODY, None),
    ],
)
def test_classification(status, body, expected):
    hit = alerts.perplexity_alert_kind(status, body)
    assert (hit[0] if hit else None) == expected


def test_dedupes_apart_from_gemini_and_recovers(sent):
    kw = dict(provider="perplexity", hit=alerts.perplexity_alert_kind(401, QUOTA_BODY), status=401)
    alerts.report_refusal("primary", KEY, "decisions", None, **kw)
    alerts.report_refusal("primary", KEY, "decisions", None, **kw)
    assert len(sent) == 1 and "Perplexity key refused" in sent[0] and "HTTP status: 401" in sent[0]
    assert "<@U06KCURFZRC>" in sent[0]
    alerts.report_success("other-key-999999", "decisions", provider="gemini")  # wrong provider clears nothing
    assert len(sent) == 1
    alerts.report_success(KEY, "decisions", provider="perplexity")
    assert len(sent) == 2 and "Perplexity key recovered" in sent[1]


class _Resp:
    def __init__(self, status, body):
        self.status_code, self.headers, self.text, self._body = status, {}, "", body

    def json(self):
        return self._body


def _patch(monkeypatch, replies):
    monkeypatch.setattr(pplx.requests, "post", lambda *a, **k: replies.pop(0))


def test_decide_path_alerts_on_quota_401_then_recovers(sent, monkeypatch):
    _patch(monkeypatch, [_Resp(401, {"error": {"message": QUOTA_BODY}}), _Resp(200, {"answers": {}})])
    model = pplx.PerplexityDecisionModel(api_key=KEY)
    with pytest.raises(DecisionError):
        asyncio.run(model._post({}))
    assert len(sent) == 1 and "credits" in sent[0] and KEY not in sent[0] and "(...999999)" in sent[0]
    asyncio.run(model._post({}))
    assert len(sent) == 2 and "recovered" in sent[1]


def test_decide_path_ignores_invalid_key_401(sent, monkeypatch):
    _patch(monkeypatch, [_Resp(401, {"error": {"message": "Invalid API key"}})])
    model = pplx.PerplexityDecisionModel(api_key=KEY)
    with pytest.raises(DecisionError):
        asyncio.run(model._post({}))
    assert sent == []
