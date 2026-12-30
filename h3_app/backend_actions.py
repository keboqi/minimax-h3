"""Interactive maintenance, separate from generation and automatic reclaim."""

from urllib.parse import urlsplit

from .errors import H3Error
from .jobs import JOBS


def endpoint_label(url: str) -> str:
    """Only publish the origin. Proxy paths and query strings can contain credentials."""
    try:
        parsed = urlsplit(url)
        if not parsed.hostname or parsed.scheme not in {"http", "https"}:
            return ""
        return f"{parsed.scheme}://{parsed.netloc.rsplit('@', 1)[-1]}"
    except ValueError:
        return ""


def _result(backend, action, outcome, affected=(), busy=()):
    reason = {
        "busy": "work is in progress",
        "unowned": "process is not managed locally",
        "unavailable": "could not verify the operation",
        "idle": "already idle",
        "partial_busy": "some models are busy",
        "ok": "completed",
    }[outcome]
    detail = f" ({', '.join(busy)})" if busy else ""
    return dict(
        outcome=outcome,
        affected=list(affected),
        busy=list(busy),
        reason=reason,
        message=f"{backend} {action}: {reason}{detail}.",
    )


def backend_action(backend, resolve, action, target=None):
    """Resolve after acquisition so a stale manager cannot receive the request."""

    def result(outcome, affected=(), busy=()):
        return _result(backend, action, outcome, affected, busy)

    with JOBS.try_backend_action() as acquired:
        if not acquired:
            return result("busy")
        manager = resolve()
        if manager is None:
            return result("idle")
        if backend == "Tela":
            return result(manager.idle_action(action))
        if manager.settings.endpoint_url or not manager.running():
            return result("unowned")
        if action == "stop":
            return result(manager.stop_idle())
        if action == "unload" and not target:
            details = manager.release_details(unload=True)
            if details is None:
                return result("unavailable")
            busy = details.get("busy", [])
            return result("partial_busy" if busy else "ok", details.get("unloaded", []), busy)
        if action == "wake" and not target:
            raise H3Error("Specify a model id to wake.")
        info = manager.health_info(timeout=1.0)
        if not info:
            return result("unavailable")
        models = info.get("models", {})
        busy = [
            mid
            for mid, state in models.items()
            if (not target or mid == target) and (state.get("active_requests") or state.get("active_leases"))
        ]
        if busy:
            return result("busy", busy=busy)
        if action == "sleep":
            ok = manager.sleep_model(target) if target else manager.sleep_all()
        elif action == "wake":
            ok = manager.wake_model(target)
        elif action == "unload":
            ok = manager.unload_model(target)
        else:
            raise H3Error(f"Unsupported h3-serve action: {action!r}")
        affected = [target] if target else [mid for mid, state in models.items() if state.get("state") == "ready"]
        return result("ok" if ok else "unavailable", affected if ok else [])
