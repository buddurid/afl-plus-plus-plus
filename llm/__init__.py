"""The LLM layer: one hardened client, and JSON recovery for its output.

Every provider call in the codebase goes through `LLM`. Nothing above this
package constructs an OpenAI client directly, so retry policy, the model
fallback chain and timeout handling have exactly one home.
"""

from .client import LLM, get_llm
from .errors import LLMError
from .json_parse import balanced_slices, extract_json

# Historic alias: the extractor was private when it lived in agent/llm.py.
_extract_json = extract_json

__all__ = [
    "LLM", "get_llm", "LLMError",
    "extract_json", "balanced_slices", "_extract_json",
]
