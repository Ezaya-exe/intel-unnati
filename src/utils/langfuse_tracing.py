"""Optional Langfuse request tracing helpers.

Tracing is enabled only when both Langfuse API keys are configured. The SDK is
loaded lazily so the application continues to work without the optional package.
"""
from __future__ import annotations

import inspect
import logging
import os
import sys
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable

logger = logging.getLogger(__name__)


@contextmanager
def langfuse_observation(name: str, request_input: dict[str, Any]):
    """Yield a Langfuse span, degrading to no-op if monitoring is unavailable."""
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        yield None
        return
    try:
        from langfuse import get_client

        observation = get_client().start_as_current_observation(
            as_type="span", name=name, input=request_input
        )
        span = observation.__enter__()
    except Exception as exc:
        logger.warning("Langfuse request tracing unavailable: %s", exc)
        yield None
        return
    try:
        yield span
    except BaseException:
        try:
            observation.__exit__(*sys.exc_info())
        except Exception as trace_error:
            logger.warning("Langfuse failed to close request span: %s", trace_error)
        raise
    else:
        try:
            observation.__exit__(None, None, None)
        except Exception as exc:
            logger.warning("Langfuse failed to export request span: %s", exc)


def trace_rag_request(fn: Callable) -> Callable:
    """Trace a solver request and attach its final answer/metrics when available."""
    signature = inspect.signature(fn)

    def request_input(args, kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        # Langfuse captures educational question text for debugging. Existing
        # provider callbacks already capture the prompt and model response.
        return {
            key: bound.arguments[key]
            for key in ("question", "grade", "subject")
            if key in bound.arguments and bound.arguments[key] is not None
        }

    def annotate(span, value):
        if span is None:
            return
        if isinstance(value, dict):
            output = {
                "answer": value.get("answer"),
                "metadata": value.get("metadata", {}),
                "source_count": len(value.get("citations", [])) or value.get("metadata", {}).get("num_sources", 0),
            }
        elif isinstance(value, str):
            output = {"answer": value}
        else:
            return
        try:
            span.update(output=output)
        except Exception as exc:
            logger.warning("Failed to annotate Langfuse request span: %s", exc)

    if inspect.isgeneratorfunction(fn):
        @wraps(fn)
        def generator_wrapper(*args, **kwargs):
            with langfuse_observation("rag_request", request_input(args, kwargs)) as span:
                try:
                    for item in fn(*args, **kwargs):
                        if isinstance(item, dict) and item.get("type") == "done":
                            annotate(span, item)
                        yield item
                except Exception as exc:
                    try:
                        span.update(level="ERROR", status_message=str(exc))
                    except Exception as trace_error:
                        logger.warning("Failed to record request error in Langfuse: %s", trace_error)
                    raise
        return generator_wrapper

    @wraps(fn)
    def wrapper(*args, **kwargs):
        with langfuse_observation("rag_request", request_input(args, kwargs)) as span:
            try:
                result = fn(*args, **kwargs)
                annotate(span, result)
                return result
            except Exception as exc:
                try:
                    span.update(level="ERROR", status_message=str(exc))
                except Exception as trace_error:
                    logger.warning("Failed to record request error in Langfuse: %s", trace_error)
                raise
    return wrapper
