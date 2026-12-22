"""Shared HTTP transport for inference."""

from http import HTTPStatus

import aiohttp

from .submission import Submission


def http_batches(inputs, submissions, *, tokenized: bool):
    """Both endpoints accept complete inputs. Only /pooling knows the token count."""
    batch = []
    token_count = 0
    for prompt in inputs:
        prompt_tokens = len(prompt) if tokenized else 0
        if (
            batch
            and tokenized
            and token_count + prompt_tokens > submissions.config.max_outstanding_tokens
        ):
            yield [Submission(payload=batch, prompt_count=len(batch), token_count=token_count)]
            batch = []
            token_count = 0
        batch.append(prompt)
        token_count += prompt_tokens
        if len(batch) == submissions.prompts_per_request:
            yield [Submission(payload=batch, prompt_count=len(batch), token_count=token_count)]
            batch = []
            token_count = 0
    if batch:
        yield [Submission(payload=batch, prompt_count=len(batch), token_count=token_count)]


class HttpClient:
    """One connection pool per inference client, owned by its event loop."""

    def __init__(
        self, endpoint: str, *, headers: dict[str, str] | None = None, trust_env: bool = False
    ):
        self.endpoint = endpoint.rstrip("/") + "/"
        self.headers = headers
        self.trust_env = trust_env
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
        if self.session is None:
            self.session = aiohttp.ClientSession(
                base_url=self.endpoint, headers=self.headers, trust_env=self.trust_env
            )

        async with self.session.request(
            method,
            path,
            data=body,
            headers={"Content-Type": "application/json"} if body is not None else None,
            timeout=aiohttp.ClientTimeout(total=timeout),
            allow_redirects=False,
        ) as response:
            # Redirects could send the API key or a state to a different host.
            success = HTTPStatus.OK <= response.status < HTTPStatus.MULTIPLE_CHOICES
            if not success or (expected_status is not None and response.status != expected_status):
                raise aiohttp.ClientResponseError(
                    response.request_info,
                    response.history,
                    status=response.status,
                    message=response.reason or "",
                    headers=response.headers,
                )
            return await response.read()

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()
