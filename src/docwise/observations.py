"""Request-local observations. Never store model prompts, responses or reasoning here."""
from contextvars import ContextVar
from functools import wraps
from time import perf_counter

_events = ContextVar("docwise_events", default=None)


def record(stage, **details):
    events = _events.get()
    if events is not None:
        events.append(dict(stage=stage, **details))


def observe_chat(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        events = []
        token = _events.set(events)
        start = perf_counter()
        try:
            result = fn(*args, **kwargs)
            result["observations"] = events
            result["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
            return result
        finally:
            _events.reset(token)
    return wrapped


def generate(provider, purpose, chunks, *args, **kwargs):
    start = perf_counter()
    from docwise.generation.prompts import _sanitize
    event = dict(provider=provider.name, model=provider.model, live=provider.is_live,
                 images=len(kwargs.get("images") or []),
                 inputs=[r.debug() | {"text": r.chunk.text if purpose == "Section summary" else _sanitize(r.chunk.text)[:2500]} for r in chunks])
    try:
        response = provider.generate(*args, **kwargs)
    except Exception:
        event["failed"] = True
        raise
    finally:
        record(purpose, ms=round((perf_counter()-start)*1000, 2), **event)
    return response
