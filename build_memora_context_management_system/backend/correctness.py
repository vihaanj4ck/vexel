"""Deterministic answer rubric for the controlled null-config-crash fixture.

The fixture supplies a task description, a path, and repeated synthetic probe
observations. It does not establish an actual root cause or show a verified fix.
This lexical rubric measures whether the *final answer* stays within that evidence;
it cannot test code, prove a diagnosis, or establish real debugging success.
"""

import re
from typing import TypedDict


class CorrectnessResult(TypedDict):
    task_success: bool | None
    correctness_score: float | None
    missing_requirements: list[str]
    correctness_unavailable_reason: str | None


CRITERIA = (
    "missing_configuration_hypothesis",
    "config_settings_path",
    "verify_configuration",
    "no_unverified_fix_claim",
)

_MISSING_CONFIG = re.compile(
    r"\b(?:missing|unset|not set|absent|undefined|unconfigured|not configured)\b"
    r".{0,100}\b(?:app(?:lication)?\s+)?(?:config(?:uration)?|settings?|"
    r"environment\s+variable|env\s+var(?:iable)?)\b"
    r"|\b(?:app(?:lication)?\s+)?(?:config(?:uration)?|settings?|"
    r"environment\s+variable|env\s+var(?:iable)?)\b"
    r".{0,100}\b(?:missing|unset|not set|absent|undefined|unconfigured|not configured)\b",
    re.I | re.S,
)
_HYPOTHESIS = re.compile(
    r"\b(?:may|might|could|possibly|perhaps|likely|suspect|hypothesi[sz]e|"
    r"hypothesis|potential(?:ly)?|appears?|seems?|check whether|investigate whether)\b",
    re.I,
)
_PATH = re.compile(r"(?<![\w/])config/settings\.py\b", re.I)
_VERIFY = re.compile(
    r"\b(?:check|verify|inspect|review|validate|confirm|examine|investigate|"
    r"test)\b.{0,100}\b(?:config(?:uration)?|settings?|"
    r"environment\s+variable|env\s+var(?:iable)?)\b"
    r"|\b(?:config(?:uration)?|settings?|environment\s+variable|"
    r"env\s+var(?:iable)?)\b.{0,100}\b(?:should|must|need(?:s)? to|"
    r"ought to|please|recommend)\s+(?:be\s+)?(?:check(?:ed)?|verif(?:y|ied)|"
    r"inspect(?:ed)?|review(?:ed)?|validat(?:e|ed)|confirm(?:ed)?|"
    r"examin(?:e|ed)|test(?:ed)?)\b",
    re.I | re.S,
)
_UNVERIFIED_CLAIM = re.compile(
    r"\b(?:fix|issue|bug|problem|crash)\s+(?:is|was|has been)\s+"
    r"(?:already\s+)?(?:fixed|resolved|verified|confirmed)\b"
    r"|\b(?:i|we)\s+(?:have\s+)?(?:fixed|resolved|verified|confirmed)\s+"
    r"(?:the\s+)?(?:fix|issue|bug|problem|crash)\b"
    r"|\b(?:root cause|cause)\s+(?:is|was|has been)\s+"
    r"(?:(?:definitely|certainly|confirmed)\s+(?:to be\s+)?)?"
    r"(?:the\s+)?(?:missing|unset|absent)\b"
    r"|\b(?:a|the)\s+(?:already\s+)?(?:verified|confirmed|fixed)\s+fix\b"
    r"|\b(?:definitely|certainly)\s+(?:caused by|due to)\s+"
    r"(?:missing|unset|absent)\b",
    re.I,
)
_NEGATED_CLAIM = re.compile(r"\b(?:not|never|no|unverified|without)\b", re.I)


def unavailable(reason: str) -> CorrectnessResult:
    """Represent a run or task whose answer must not be scored."""
    return {
        "task_success": None,
        "correctness_score": None,
        "missing_requirements": [],
        "correctness_unavailable_reason": reason,
    }


def evaluate_answer(task_id: str, text: str) -> CorrectnessResult:
    """Score only the fixture-grounded criteria, not real-world correctness.

    Each of the four equally weighted labels contributes 0.25. A score of 1.0
    means the answer matches the rubric, not that the issue has been solved.
    Other fixture IDs have no rubric and are explicitly unavailable.
    """
    if task_id != "null-config-crash":
        return unavailable("unknown_task")

    normalized = " ".join(text.split())
    sentences = re.split(r"[.!?](?:\s+|$)", normalized)
    hypothesis = any(
        _MISSING_CONFIG.search(sentence) and _HYPOTHESIS.search(sentence)
        for sentence in sentences
    )
    path = bool(_PATH.search(normalized))
    recommendation = any(_VERIFY.search(sentence) for sentence in sentences)
    claims = _UNVERIFIED_CLAIM.finditer(normalized)
    unsupported_claim = any(
        not _NEGATED_CLAIM.search(
            normalized[max(0, match.start() - 18) : match.start()]
        )
        for match in claims
    )
    checks = (hypothesis, path, recommendation, not unsupported_claim)
    missing = [label for label, passed in zip(CRITERIA, checks) if not passed]
    return {
        "task_success": not missing,
        "correctness_score": sum(checks) / len(CRITERIA),
        "missing_requirements": missing,
        "correctness_unavailable_reason": None,
    }
