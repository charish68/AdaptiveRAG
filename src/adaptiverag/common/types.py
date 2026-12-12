"""Shared records used across retrieval, gating, and evaluation."""

from dataclasses import dataclass, field
from enum import Enum


class Decision(str, Enum):
    """Action chosen before an answer is shown to the user.

    ANSWER means the evidence gate judged the retrieved chunks sufficient.
    RETRIEVE_MORE means one additional retrieval round is allowed.
    ABSTAIN means the system will not emit an unsupported answer.
    """

    ANSWER = "ANSWER"
    RETRIEVE_MORE = "RETRIEVE_MORE"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class Chunk:
    """One indexed piece of a source document."""

    chunk_id: str
    text: str
    source: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentSpec:
    """One arm of the comparison study."""

    id: str
    retrieval: bool
    adaptive: bool
