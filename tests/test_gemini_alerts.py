"""Which Gemini errors alert Slack, the hourly dedupe, recovery, and that
delivery never raises."""

from datetime import datetime, timedelta, timezone

import pytest
from google.genai import errors

from src.infrastructure import gemini_alerts as alerts
from src.infrastructure import gemini_ladder as ladder

KEY_A, KEY_B = "AIzaSyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA111111", "AIzaSyBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB222222"
MODEL = "gemini-3.1-pro-preview"


def _err(code, message, quota_id=""):
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota_id}]}] if quota_id else []
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "message": message, "status": "X", "details": details}})


class Sent(list):
    clock: dict


@pytest.fixture
def sent(monkeypatch):
    out = Sent()
    monkeypatch.setattr(alerts, "_send", out.append)
    out.clock = {"t": datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)}
    monkeypatch.setattr(alerts, "_now", lambda: out.clock["t"])
    alerts._active.clear()
    yield out
    alerts._active.clear()


@pytest.mark.parametrize(
    "err,expected",
    [
        (_err(402, "prepaid credit used up"), "http-402"),
        (_err(403, "Your account has an outstanding balance"), "http-403-billing"),
        (_err(403, "billing account disabled"), "http-403-billing"),
        (_err(429, "Your project has exceeded its monthly spending cap"), "http-429-spend"),
        (_err(429, "You exceeded your current quota", "GenerateRequestsPerDayPerProjectPerModel"), "per-day-quota"),
    ],
)
def test_billing_refusals_alert(err, expected):
    assert alerts.alert_kind(err)[0] == expected


@pytest.mark.parametrize(
    "err",
    [
        _err(500, "internal error"),
        _err(503, "overloaded"),
        _err(400, "bad request"),
        _err(401, "API key not valid"),
        _err(403, "The caller does not have permission"),
        _err(429, "Resource exhausted, retry shortly", "GenerateRequestsPerMinutePerProjectPerModel"),
        TimeoutError("read timed out"),
    ],
)
def test_ordinary_errors_do_not_alert(err):
    assert alerts.alert_kind(err) is None


def test_first_refusal_alerts_with_details_and_no_full_key(sent):
    alerts.report_refusal("primary", KEY_A, MODEL, _err(402, f"credit used up for {KEY_A}"))
    (msg,) = sent
    assert "<@U06KCURFZRC>" in msg
    assert "primary" in msg and "(...111111)" in msg
    assert MODEL in msg and "HTTP status: 402" in msg and "credit used up" in msg
    assert "2026-12-01 12:00 UTC" in msg
    assert KEY_A not in msg


def test_dedupes_within_the_hour_then_repeats(sent):
    err = _err(402, "credit used up")
    alerts.report_refusal("primary", KEY_A, MODEL, err)
    sent.clock["t"] += timedelta(minutes=59)
    alerts.report_refusal("primary", KEY_A, MODEL, err)
    assert len(sent) == 1
    sent.clock["t"] += timedelta(minutes=2)
    alerts.report_refusal("primary", KEY_A, MODEL, err)
    assert len(sent) == 2
    assert "still refused" in sent[1] and "First seen: 2026-12-01 12:00 UTC" in sent[1]


def test_each_key_and_reason_alerts_separately(sent):
    alerts.report_refusal("primary", KEY_A, MODEL, _err(402, "credit"))
    alerts.report_refusal("fallback", KEY_B, MODEL, _err(402, "credit"))
    alerts.report_refusal("primary", KEY_A, MODEL, _err(429, "monthly spending cap"))
    assert len(sent) == 3


def test_ordinary_error_sends_nothing(sent):
    alerts.report_refusal("primary", KEY_A, MODEL, _err(500, "boom"))
    assert sent == []


def test_recovery_sends_once_and_re_arms(sent):
    alerts.report_refusal("primary", KEY_A, MODEL, _err(402, "credit"))
    alerts.report_success(KEY_B, MODEL)  # another key answering clears nothing
    assert len(sent) == 1
    alerts.report_success(KEY_A, MODEL)
    alerts.report_success(KEY_A, MODEL)
    assert len(sent) == 2 and "recovered" in sent[1] and "...111111" in sent[1]
    alerts.report_refusal("primary", KEY_A, MODEL, _err(402, "credit"))
    assert len(sent) == 3 and "still" not in sent[2]


def test_daily_quota_recovers_only_for_its_model(sent):
    err = _err(429, "quota", "GenerateRequestsPerDayPerProjectPerModel")
    alerts.report_refusal("primary", KEY_A, MODEL, err, "model")
    alerts.report_success(KEY_A, "gemini-3.8-flash")
    assert len(sent) == 1
    alerts.report_success(KEY_A, MODEL)
    assert len(sent) == 2 and "recovered" in sent[1]


def test_unset_webhook_warns_once_and_sends_nothing(monkeypatch):
    monkeypatch.setattr(alerts.settings, "infra_alerts_slack_webhook_url", None)
    monkeypatch.setattr(alerts, "_warned_unset", False)
    warnings = []
    monkeypatch.setattr(alerts.logger, "warning", warnings.append)
    monkeypatch.setattr(alerts, "_post", lambda *a: pytest.fail("posted without a webhook"))
    alerts._send("a")
    alerts._send("b")
    assert len(warnings) == 1


def test_post_failure_never_raises(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(alerts.requests, "post", boom)
    alerts._post("https://hooks.invalid/x", "hi")


def test_ladder_alerts_on_refusal_and_recovery(sent, monkeypatch):
    monkeypatch.setattr(ladder.settings, "gemini_api_key", KEY_A)
    monkeypatch.setattr(ladder.settings, "gemini_fallback_api_key", KEY_B)
    ladder._skips.clear()

    def call(key):
        if key == KEY_A:
            raise _err(402, "credit used up")
        return "ok"

    assert ladder.run(MODEL, call) == "ok"
    assert len(sent) == 1 and "primary" in sent[0]
    ladder._skips.clear()
    assert ladder.run(MODEL, lambda key: "ok") == "ok"
    assert len(sent) == 2 and "recovered" in sent[1]
    ladder._skips.clear()
