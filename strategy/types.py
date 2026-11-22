"""The vocabulary the strategy layer speaks.

These three types are what every producer in this package returns and what the
tool layer passes around. `Candidate` in particular used to be declared twice
— once in the generator and once in the structured sweep — which meant two
structurally identical classes flowed into the same validator.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Candidate:
    """A proposed input, with the reasoning that produced it.

    `reasoning` is kept for the cycle report and for memory: when a candidate
    is accepted we want to know which idea earned it.
    """

    data: bytes
    reasoning: str = ""


@dataclass
class Hypothesis:
    """A guess about why some code is unreached, and how to reach it."""

    functions: list[str] = field(default_factory=list)
    reasoning: str = ""
    hint: str = ""
    feature: str = ""
    precondition: str = ""

    def render(self) -> str:
        fns = ", ".join(self.functions) if self.functions else "(unspecified)"
        parts = []
        if self.feature:
            parts.append(f"FEATURE: {self.feature}")
        parts.append(f"functions: {fns}")
        if self.precondition:
            parts.append(f"precondition: {self.precondition}")
        parts.append(f"inputs: {self.hint} ({self.reasoning})")
        return "\n    ".join(parts)


@dataclass
class AttackSurface:
    """A wholly new input class to try once mutation has plateaued."""

    name: str = ""
    entry_point: str = ""
    rationale: str = ""
    input_description: str = ""
    feature: str = ""
    precondition: str = ""
