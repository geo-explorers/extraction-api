"""Slack alerts for provider keys (Gemini, Perplexity) refused over billing or quota.

Without this, a refused key fails claim extraction for hours unnoticed
(20 Oct, 12 Nov, 25 Nov). The ladder (gemini_ladder.py) calls
`report_refusal` when a key ends a rung and `report_success` when a key answers.

- Which refusals alert: HTTP 402; 403 whose text names billing, a balance,
  payment or quota; 429 that names a spending cap, credits/billing, or a
  per-day quota. Anything else (5xx, timeouts, per-minute 429, an invalid key,
  a bad request) never alerts.
- Dedupe: one alert on the first refusal per (key, reason), then at most one
  per ALERT_INTERVAL while it persists. State is per process, so several
  processes can each post once; that is accepted.
- Recovery: one message when a key that was alerting answers again. A
  per-day quota entry clears when that model answers on the key; any other
  entry clears when any model answers on the key.
- Perplexity (decisions/perplexity.py) uses the same machinery with
  provider="perplexity": 401/402/429 alert only when the body names quota,
  credits, billing or a balance, so an invalid-key 401 does not.
- Delivery: INFRA_ALERTS_SLACK_WEBHOOK_URL, posted from a daemon thread with a
  short timeout. Nothing here raises into or waits on the extraction path.
  With the variable unset, one warning is logged and nothing is sent.
"""

import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, Tuple

import requests

from src.config.settings import settings
from src.infrastructure.logger import get_logger

logger = get_logger(__name__)

# <@...> is Slack's mention syntax; Yaniv owns Gemini billing.
OWNER_MENTION = "<@U06KCURFZRC>"
ALERT_INTERVAL = timedelta(hours=1)
POST_TIMEOUT_SECONDS = 3
_REASON_MAX_CHARS = 300

_BILLING_WORDS = ("billing", "balance", "payment", "prepay", "credit", "spending cap", "spend cap", "outstanding")

_lock = threading.Lock()


@dataclass
class _Alert:
    provider: str
    label: str
    suffix: str
    scope_model: Optional[str]  # set for per-day quota entries, which are per model
    first_seen: datetime
    last_sent: datetime


# (provider, key suffix, reason kind) -> alert state. The suffix is the key's last 6 chars.
_active: Dict[Tuple[str, str, str], _Alert] = {}
_warned_unset = False


def alert_kind(err: Exception, scope: Optional[str] = None) -> Optional[Tuple[str, str]]:
    """(reason kind, reason text) when `err` is a billing/quota refusal, else None.

    `scope` is the ladder's classification ("model" for a per-day quota).
    """
    code = getattr(err, "code", None)
    text = " ".join(str(err).split())
    low = text.lower()
    if code == 402:
        return "http-402", text
    if code == 403 and any(w in low for w in _BILLING_WORDS + ("quota",)):
        return "http-403-billing", text
    if code == 429:
        if scope == "model" or "perday" in low.replace("_", "").replace(" ", ""):
            return "per-day-quota", text
        if any(w in low for w in _BILLING_WORDS):
            return "http-429-spend", text
    return None


def perplexity_alert_kind(status: int, body: str) -> Optional[Tuple[str, str]]:
    """(reason kind, reason text) for a Perplexity billing/quota refusal, else None."""
    text = " ".join(str(body).split())
    low = text.lower()
    if status in (401, 402, 429) and any(w in low for w in _BILLING_WORDS + ("quota",)):
        return f"http-{status}-billing", text
    return None


def _redact(text: str, key: str) -> str:
    return text.replace(key, "<key>")[:_REASON_MAX_CHARS]


def _post(webhook: str, text: str) -> None:
    try:
        requests.post(webhook, json={"text": text}, timeout=POST_TIMEOUT_SECONDS)
    except Exception as exc:  # never raise out of the sender thread
        logger.warning(f"Gemini alert: Slack post failed: {type(exc).__name__}")


def _send(text: str) -> None:
    """Fire and forget. Tests replace this."""
    global _warned_unset
    webhook = (settings.infra_alerts_slack_webhook_url or "").strip()
    if not webhook:
        if not _warned_unset:
            _warned_unset = True
            logger.warning("INFRA_ALERTS_SLACK_WEBHOOK_URL is not set; Gemini billing alerts are disabled")
        return
    threading.Thread(target=_post, args=(webhook, text), daemon=True).start()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def report_refusal(
    label: str,
    key: str,
    model: str,
    err: Optional[Exception],
    scope: Optional[str] = None,
    provider: str = "gemini",
    hit: Optional[Tuple[str, str]] = None,
    status: Optional[int] = None,
) -> None:
    """Alert on a billing/quota refusal, deduped per provider, key and reason. Never raises.

    Gemini callers pass the error; the Perplexity path passes its own `hit`
    (from perplexity_alert_kind) and HTTP `status`.
    """
    try:
        if hit is None:
            hit = alert_kind(err, scope)
        if hit is None:
            return
        kind, text = hit
        suffix = key[-6:]
        now = _now()
        status = status or getattr(err, "code", None) or "?"
        with _lock:
            # A per-day quota is per model, so the model is part of its reason.
            dedupe = (provider, suffix, f"{kind}:{model}" if kind == "per-day-quota" else kind)
            alert = _active.get(dedupe)
            if alert is not None and now - alert.last_sent < ALERT_INTERVAL:
                return
            if alert is None:
                alert = _active[dedupe] = _Alert(
                    provider, label, suffix, model if kind == "per-day-quota" else None, now, now
                )
                lead = f"{provider.capitalize()} key refused"
            else:
                alert.last_sent = now
                lead = f"{provider.capitalize()} key still refused"
        _send(
            f"{OWNER_MENTION} {lead} (billing/quota): the {label} key (...{suffix})\n"
            f"Model: {model}\nHTTP status: {status}\nReason: {_redact(text, key)}\n"
            f"First seen: {alert.first_seen:%Y-%m-%d %H:%M} UTC\n"
            + ("Highlight scoring (and so moment reels) is failing until this is fixed."
               if provider == "perplexity" else "Claim extraction is failing until this is fixed.")
        )
    except Exception as exc:
        logger.warning(f"Gemini alert: report_refusal failed: {type(exc).__name__}")


def report_success(key: str, model: str, provider: str = "gemini") -> None:
    """Send one recovery message for each alerting entry this success clears. Never raises."""
    if not _active:
        return
    try:
        suffix = key[-6:]
        with _lock:
            cleared = [
                k for k, a in _active.items()
                if a.provider == provider and a.suffix == suffix and (a.scope_model is None or a.scope_model == model)
            ]
            alerts = [_active.pop(k) for k in cleared]
        for a in alerts:
            _send(
                f"{a.provider.capitalize()} key recovered: the {a.label} key (...{a.suffix}) answered {model} again "
                f"(first refused {a.first_seen:%Y-%m-%d %H:%M} UTC)."
            )
    except Exception as exc:
        logger.warning(f"Gemini alert: report_success failed: {type(exc).__name__}")
