"""Prompt structures used by graph nodes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplate:
    """Simple, reusable prompt template model."""

    system: str
    user: str

    def render(self, message: str) -> dict[str, str]:
        return {
            "system": self.system,
            "user": self.user.format(message=message),
        }


ROUTER_PROMPT = PromptTemplate(
    system="You are a routing agent.",
    user="Classify the request and determine whether human input is needed: {message}",
)

WORKER_PROMPT = PromptTemplate(
    system="You are a synthesis agent.",
    user="Produce a concise response for: {message}",
)
