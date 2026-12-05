"""Common interface for the compared methods (B0 rules, B1 TF-IDF, later B2 encoder; B3/B4 live in ``llm``).

Every method answers the same two things for the same passages: a yes/no decision per passage
(``PassageDecision``) and records in the shared ``Requirement`` schema, each checked by the same validator.
"""

from .base import MethodResult, PassageDecision, detector_records

__all__ = ["MethodResult", "PassageDecision", "detector_records"]
