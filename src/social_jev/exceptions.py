"""Exceptions shared by local and remote inference."""


class SocialJevError(Exception):
    """Base class for failures reported by SocialJev."""


class InvalidRequestError(SocialJevError, ValueError):
    """The request cannot be scored by this model."""


class ConfigurationError(SocialJevError, ValueError):
    """The model or inference settings are incompatible."""


class InferenceError(SocialJevError, RuntimeError):
    """The engine could not produce the requested scores."""


class DeploymentError(SocialJevError, RuntimeError):
    """The inference server could not start, accept work or stop."""


EXCEPTION_HEADER = "X-Social-Jev-Exception"

# Only reconstruct exceptions defined here, never arbitrary classes named by a server.
REMOTE_EXCEPTIONS = {cls.__name__: cls for cls in SocialJevError.__subclasses__()}
