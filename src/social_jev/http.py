"""Shared HTTP transport for inference."""

from http import HTTPStatus
from urllib.parse import urlsplit
from urllib.request import getproxies_environment, proxy_bypass

import aiohttp

from .exceptions import EXCEPTION_HEADER, REMOTE_EXCEPTIONS


class HttpClient:
    """An HTTP connection pool shared by one inference client on its event loop."""

    def __init__(
        self,
        endpoint: str,
        *,
        headers: dict[str, str] | None = None,
        use_environment_proxy: bool = False,
    ):
        self.endpoint = endpoint.rstrip("/") + "/"
        self.headers = headers
        self.proxy = None
        # aiohttp's trust_env also reads credentials from .netrc for the destination.
        if use_environment_proxy:
            proxies = getproxies_environment()
            destination = urlsplit(self.endpoint)
            if destination.scheme in proxies and not proxy_bypass(destination.netloc):
                self.proxy = proxies.get(destination.scheme)
        self.session: aiohttp.ClientSession | None = None

    async def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        timeout: float | None = None,
        expected_status: int | None = None,
    ) -> bytes:
        # The first request runs on the loop that will reuse these connections.
        """Return the response bytes or raise the SocialJev error identified by the server."""
        if self.session is None:
            self.session = aiohttp.ClientSession(base_url=self.endpoint)

        headers = dict(self.headers or {})
        if body is not None:
            headers["Content-Type"] = "application/json"
        async with self.session.request(
            method,
            path,
            proxy=self.proxy,
            data=body,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=timeout),
            allow_redirects=False,
        ) as response:
            # Redirects could send the API key or a state to a different host.
            success = HTTPStatus.OK <= response.status < HTTPStatus.MULTIPLE_CHOICES
            if not success or (expected_status is not None and response.status != expected_status):
                exception_name = response.headers.get(EXCEPTION_HEADER, "")
                if exception_name in REMOTE_EXCEPTIONS:
                    raise REMOTE_EXCEPTIONS[exception_name](await response.text())
                raise aiohttp.ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=response.reason or "",
                    headers=response.headers,
                )
            return await response.read()

    async def close(self) -> None:
        """Close the session on the event loop that opened it."""
        if self.session is not None:
            await self.session.close()
