"""Exceptions shared by local and remote inference."""


class SocialJevError(Exception):
    """Base class for failures reported by SocialJev."""


class InvalidRequestError(SocialJevError, ValueError):
    """The request cannot be scored by this model."""


class ConfigurationError(SocialJevError, ValueError):
    """The model, inference or compute provider settings are incompatible."""


class InferenceError(SocialJevError, RuntimeError):
    """The engine could not produce the requested scores."""


class DeploymentError(SocialJevError, RuntimeError):
    """The compute instance or inference server could not start, accept work or stop."""


EXCEPTION_HEADER = "Social-Jev-Error"

# Only reconstruct exceptions defined here, never arbitrary classes named by a server.
REMOTE_EXCEPTIONS = {
    cls.__name__: cls for cls in (SocialJevError, *SocialJevError.__subclasses__())
}


def format_failures(failures: tuple[Exception, ...], *, remote: bool = False) -> str:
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
    first = failures[0]
    message = format_failures(failures)
    if isinstance(first, SocialJevError) and all(
        type(failure) is type(first) for failure in failures
    ):
        return type(first)(message)
    return SocialJevError(message)
