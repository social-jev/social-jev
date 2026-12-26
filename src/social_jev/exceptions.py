"""Exceptions shared by local and remote inference."""

# ruff: noqa: N818 -- public exception names use the Exception suffix.


class SocialJevException(Exception):
    """Base class for failures reported by SocialJev."""


class InvalidRequestException(SocialJevException, ValueError):
    """The request cannot be scored by this model."""


class ConfigurationException(SocialJevException, ValueError):
    """The model or inference settings are incompatible."""


class InferenceException(SocialJevException, RuntimeError):
    """The engine could not produce the requested scores."""


class DeploymentException(SocialJevException, RuntimeError):
    """The inference server could not start, accept work or stop."""


EXCEPTION_HEADER = "X-Social-Jev-Exception"

# Only reconstruct exceptions defined here, never arbitrary classes named by a server.
REMOTE_EXCEPTIONS = {cls.__name__: cls for cls in SocialJevException.__subclasses__()}
