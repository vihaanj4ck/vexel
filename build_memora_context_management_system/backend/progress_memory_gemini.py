"""Gemini adapter for Progress Memory.

The only place the memory feature names a vendor. The engine in
``progress_memory`` depends on the ``ProgressAnalyzer`` interface; replacing
this module (or monkeypatching ``api.progress_analyzer_factory``) swaps the
analyzer provider without touching memory logic.
"""

from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.progress_memory import (
    LLMProgressAnalyzer,
    ProgressAnalyzer,
)
from build_memora_context_management_system.backend.provider import (
    analyzer_llm_provider,
)


def gemini_progress_analyzer(config: Settings) -> ProgressAnalyzer:
    return LLMProgressAnalyzer(analyzer_llm_provider(config), json_mode=True)
