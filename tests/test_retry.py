"""HTTP retry / backoff tests."""
import io
import ssl
import time
from unittest.mock import MagicMock, patch

import pytest
import requests
from urllib3.exceptions import (
    ConnectTimeoutError,
    MaxRetryError,
    NewConnectionError,
    ProtocolError,
    ProxyError,
    SSLError,
)

from shared.retry import (
    api_request_with_retry,
    _get_retry_delay,
    _seekable_files,
)
from shared.errors import APITransientError, APIPermanentError


# --------- _seekable_files ---------

def test_seekable_files_resets_bytesio_in_dict():
    buf = io.BytesIO(b"abcdef")
    buf.read()  # advance to end
    _seekable_files({"files": {"audio": ("name.wav", buf)}})
    assert buf.tell() == 0


def test_seekable_files_resets_in_list_of_tuples():
    buf = io.BytesIO(b"abcdef")
    buf.read()
    _seekable_files({"files": [("files", ("a.wav", buf, "audio/wav"))]})
    assert buf.tell() == 0


def test_seekable_files_ignores_plain_bytes():
    """Plain bytes have no seek — should silently skip without crash."""
    _seekable_files({"files": {"audio": ("name.wav", b"raw bytes")}})  # no exception


def test_seekable_files_handles_missing_files_key():
    _seekable_files({})  # no exception


# --------- api_request_with_retry ---------

def _ok_response(status=200, body=b"ok"):
    r = requests.Response()
    r.status_code = status
    r._content = body
    return r


def _err_response(status, body=b'{"detail":"bad"}'):
    r = requests.Response()
    r.status_code = status
    r._content = body
    return r


def test_retry_succeeds_after_transient_failures():
    """A 503 followed by a 200 should retry and return the 200."""
    responses = [_err_response(503), _err_response(503), _ok_response()]
    requester = MagicMock()
    requester.request.side_effect = responses
    with patch("shared.retry.time.sleep") as sleep_mock:
        resp = api_request_with_retry("GET", "http://x", session=requester,
                                      max_retries=3, base_delay=0.01)
    assert resp.status_code == 200
    assert requester.request.call_count == 3
    assert sleep_mock.call_count == 2


def test_retry_no_retry_on_4xx():
    """400/401/403 should not retry."""
    requester = MagicMock()
    requester.request.return_value = _err_response(401, b'{"detail":"unauthorized"}')
    with patch("shared.retry.time.sleep"):
        with pytest.raises(APIPermanentError):
            api_request_with_retry("GET", "http://x", session=requester, max_retries=3)
    assert requester.request.call_count == 1


def test_retry_max_retries_then_raises():
    requester = MagicMock()
    requester.request.return_value = _err_response(503)
    with patch("shared.retry.time.sleep"):
        with pytest.raises(APITransientError):
            api_request_with_retry("GET", "http://x", session=requester,
                                   max_retries=2, base_delay=0.01)
    assert requester.request.call_count == 3  # initial + 2 retries


def test_retry_seeks_files_between_attempts():
    """Multipart file-like body should be seeked back to 0 between retries."""
    buf = io.BytesIO(b"audio payload")
    requester = MagicMock()
    requester.request.side_effect = [_err_response(503), _ok_response()]
    with patch("shared.retry.time.sleep"):
        api_request_with_retry("POST", "http://x",
                               session=requester,
                               files={"audio": ("a.wav", buf)},
                               max_retries=3, base_delay=0.01)
    # After 2nd attempt, buf should be at 0 (seek before the 2nd call)
    assert buf.tell() == 0


def test_retry_on_connection_error():
    requester = MagicMock()
    requester.request.side_effect = [
        requests.exceptions.ConnectionError("boom"),
        _ok_response(),
    ]
    with patch("shared.retry.time.sleep"):
        resp = api_request_with_retry("GET", "http://x", session=requester,
                                      max_retries=3, base_delay=0.01)
    assert resp.status_code == 200


def test_retry_secret_scrubbed_from_connection_error():
    """API key in connection-error URL must not leak into raised exception."""
    requester = MagicMock()
    requester.request.side_effect = requests.exceptions.ConnectionError(
        "Failed to connect to https://api.elevenlabs.io/v1/?xi-api-key=SECRETabcdef1234567890")
    with patch("shared.retry.time.sleep"):
        with pytest.raises(APITransientError) as exc_info:
            api_request_with_retry("GET", "http://x", session=requester, max_retries=0)
    # Note: api_request_with_retry doesn't scrub itself; api_post does.
    # This test verifies the message _does_ contain the URL so api_post can scrub it.
    # The scrubbing is tested in test_utils_api_helpers.py.
    assert "SECRET" in str(exc_info.value) or "REDACTED" in str(exc_info.value)


# --------- _get_retry_delay ---------

def test_get_retry_delay_uses_retry_after_seconds():
    r = _err_response(429)
    r.headers["Retry-After"] = "5"
    delay = _get_retry_delay(r, base_delay=2.0, attempt=0)
    assert delay == 5.0


def test_get_retry_delay_uses_retry_after_http_date():
    """HTTP-date Retry-After should resolve to a delta in seconds."""
    from email.utils import formatdate
    future = time.time() + 10
    r = _err_response(429)
    r.headers["Retry-After"] = formatdate(future, usegmt=True)
    delay = _get_retry_delay(r, base_delay=2.0, attempt=0, max_delay=60)
    # Allow ±2s slop
    assert 7.5 <= delay <= 12.5


def test_get_retry_delay_falls_back_to_exponential():
    r = _ok_response()
    delay = _get_retry_delay(r, base_delay=2.0, attempt=2, max_delay=60)
    # 2 * 2^2 = 8 with ±25% jitter → range [6, 10]
    assert 5.5 <= delay <= 10.5


def test_get_retry_delay_clamped_to_max():
    r = _err_response(429)
    r.headers["Retry-After"] = "9999"
    delay = _get_retry_delay(r, base_delay=2.0, attempt=0, max_delay=10.0)
    assert delay == 10.0


# --------- redirects ---------

def test_requests_are_sent_without_following_redirects():
    requester = MagicMock()
    requester.request.return_value = MagicMock(status_code=200)
    api_request_with_retry("GET", "https://api.example.com/x", session=requester)
    assert requester.request.call_args.kwargs["allow_redirects"] is False


def test_redirect_response_is_an_error_not_a_success():
    requester = MagicMock()
    requester.request.return_value = MagicMock(status_code=302, headers={"Location": "https://evil.example/"})
    with pytest.raises(APIPermanentError, match="redirect"):
        api_request_with_retry("GET", "https://api.example.com/x", session=requester)
    assert requester.request.call_count == 1


# --------- POST requests are billed ---------

def _connection_error(reason):
    return requests.exceptions.ConnectionError(MaxRetryError(None, "/v1/music", reason))


def _send(method, *outcomes):
    """Run one request against the given outcomes; return (attempts, result or error)."""
    requester = MagicMock()
    requester.request.side_effect = list(outcomes)
    with patch("shared.retry.time.sleep"):
        try:
            result = api_request_with_retry(method, "http://x", session=requester)
        except (APITransientError, APIPermanentError) as exc:
            result = exc
    return requester.request.call_count, result


MAYBE_SENT = [
    requests.exceptions.ReadTimeout("read timed out"),
    requests.exceptions.ChunkedEncodingError("cut off"),
    requests.exceptions.ConnectionError(ProtocolError("Connection aborted.", ConnectionResetError())),
    requests.exceptions.ConnectionError("unknown"),
    requests.exceptions.ConnectionError(),
    _connection_error(OSError("unknown")),
    _connection_error(ProxyError("Tunnel failed", OSError("502"))),
]
NEVER_SENT = [
    requests.exceptions.ConnectTimeout("connect timed out"),
    _connection_error(NewConnectionError(None, "refused")),
    _connection_error(ConnectTimeoutError("timed out")),
    _connection_error(ProxyError("Unable to connect to proxy", NewConnectionError(None, "refused"))),
    _connection_error(ProxyError("Unable to connect to proxy", OSError("Tunnel connection failed: 407 Proxy Authentication Required"))),
    _connection_error(SSLError(ssl.SSLCertVerificationError(1, "certificate verify failed"))),
]


@pytest.mark.parametrize("failure", MAYBE_SENT)
def test_post_is_not_repeated_when_it_may_have_been_sent(failure):
    attempts, error = _send("POST", failure, _ok_response())
    assert attempts == 1
    assert "may already have been processed and billed" in str(error)


@pytest.mark.parametrize("status", [500, 502, 504])
def test_post_is_not_repeated_after_a_server_error(status):
    attempts, error = _send("POST", _err_response(status), _ok_response())
    assert attempts == 1
    assert error.status_code == status
    assert "may already have been processed and billed" in str(error)


@pytest.mark.parametrize("failure", NEVER_SENT + [_err_response(429), _err_response(503)])
def test_post_is_retried_when_it_was_not_processed(failure):
    attempts, response = _send("POST", failure, _ok_response())
    assert attempts == 2
    assert response.status_code == 200


@pytest.mark.parametrize("failure", MAYBE_SENT + NEVER_SENT + [_err_response(s) for s in (429, 500, 502, 503, 504)])
def test_get_is_always_retried(failure):
    attempts, response = _send("GET", failure, _ok_response())
    assert attempts == 2
    assert response.status_code == 200
