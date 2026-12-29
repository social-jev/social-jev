"""Exceptions shared by local and remote inference."""


class SocialJevError(Exception):
    """The common base class for errors reported by SocialJev.

    Concurrent failures of different types are reported together. Print
    the exception to see each failure.

    Examples:
        >>> from social_jev.exceptions import SocialJevError
        >>> try:  # doctest: +SKIP
        ...     results = model.query(requests)
        ... except SocialJevError as error:
        ...     print(error)
    """


class InvalidRequestError(SocialJevError, ValueError):
    """A problem with a request or label, such as a prompt exceeding the model limit.

    Examples:
        >>> from social_jev.exceptions import InvalidRequestError
        >>> try:  # doctest: +SKIP
        ...     answers = model.query(request)
        ... except InvalidRequestError as error:
        ...     print(request.queries, error)
    """


class ConfigurationError(SocialJevError, ValueError):
    """An incompatible combination of model, scoring or provider settings.

    Examples:
        >>> from social_jev import SocialJev
        >>> from social_jev.exceptions import ConfigurationError
        >>> try:
        ...     SocialJev.from_pretrained("checkpoint", backend="transformers", serve=True)
        ... except ConfigurationError as error:
        ...     print(error)
        Choose transformers offline, vllm offline, or vllm with serve=True
    """


class InferenceError(SocialJevError, RuntimeError):
    """A failure to produce the requested scores, including use of a stopped engine.

    Examples:
        >>> from social_jev.exceptions import InferenceError
        >>> try:  # doctest: +SKIP
        ...     results = await model.aquery(requests)
        ... except InferenceError as error:
        ...     print(error)
    """


class DeploymentError(SocialJevError, RuntimeError):
    """A failure to start, reach or shut down a model deployment.

    Examples:
        Check the provider after a failed shutdown. The deployment may still be running.

        >>> from social_jev.exceptions import DeploymentError
        >>> try:  # doctest: +SKIP
        ...     model.stop()
        ... except DeploymentError as error:
        ...     print(model.endpoint, error)
    """


EXCEPTION_HEADER = "Social-Jev-Error"

# Only reconstruct exceptions defined here, never arbitrary classes named by a server.
REMOTE_EXCEPTIONS = {
    cls.__name__: cls for cls in (SocialJevError, *SocialJevError.__subclasses__())
}


def format_failures(failures: tuple[Exception, ...], *, remote: bool = False) -> str:
    """List each failure, keeping third-party error details in the server logs for remote calls."""
    lines = []
    for failure in failures:
        detail = (
            "See deployment logs."
            if remote and not isinstance(failure, SocialJevError)
            else str(failure)
        )
        lines.append(f"{type(failure).__name__}: {detail}")
    return "\n".join(lines)


def combine_failures(failures: tuple[Exception, ...]) -> SocialJevError:
    """Keep a common SocialJev error type when possible and include every failure message."""
    first = failures[0]
    message = format_failures(failures)
    if isinstance(first, SocialJevError) and all(
        type(failure) is type(first) for failure in failures
    ):
        return type(first)(message)
    return SocialJevError(message)
