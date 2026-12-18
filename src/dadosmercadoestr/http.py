"""GET/POST com timeout e retry com backoff exponencial."""

import logging

import requests
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from .log import event, redact

TIMEOUT = 90
ATTEMPTS = 5
HEADERS = {"User-Agent": "dadosmercadoestr/0.1"}


class RetryableError(Exception):
    pass


def _is_retryable(exc: BaseException) -> bool:
    return isinstance(
        exc, (requests.ConnectionError, requests.Timeout, RetryableError)
    )


def _log_retry(state) -> None:
    event(
        "http_retry",
        logging.WARNING,
        attempt=state.attempt_number,
        error=redact(str(state.outcome.exception()))[:300],
    )


def request(method: str, url: str, *, parse="json", empty_status=(), **kwargs):
    """Retorna JSON (parse='json') ou texto. Status em `empty_status` → None."""
    retrying = Retrying(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(ATTEMPTS),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        before_sleep=_log_retry,
        reraise=True,
    )
    for attempt in retrying:
        with attempt:
            resp = requests.request(
                method, url, timeout=TIMEOUT, headers=HEADERS, **kwargs
            )
            if resp.status_code in empty_status:
                return None
            if resp.status_code == 429 or resp.status_code >= 500:
                raise RetryableError(f"HTTP {resp.status_code} em {url}")
            resp.raise_for_status()
            if parse != "json":
                return resp.text
            try:
                return resp.json()
            except ValueError as exc:  # algumas APIs devolvem HTML com 200
                raise RetryableError(f"JSON inválido em {url}") from exc
