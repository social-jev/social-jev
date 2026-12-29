"""Document classification, evaluation and training with SocialJev."""

from .data import Processor
from .model import SocialJev, SocialJevSpec
from .types import EvaluationResult, OptimizationResult, Query, QueryResult, Request

__all__ = [
    "EvaluationResult",
    "OptimizationResult",
    "Processor",
    "Query",
    "QueryResult",
    "Request",
    "SocialJev",
    "SocialJevSpec",
]
