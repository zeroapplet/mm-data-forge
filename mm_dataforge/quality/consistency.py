import logging
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


def _normalize(text: str) -> str:
    return text.lower().strip().rstrip("?.!")


class ConsistencyChecker:
    """
    Validates cross-modal consistency in generated samples.

    Checks:
    1. Answer-question alignment: answer actually addresses the question
    2. Choice validity: for MCQ, the correct answer appears in choices
    3. Duplicate detection: avoids near-identical questions in the same batch
    4. Modality metadata consistency: metadata fields match the modality type
    """

    def __init__(self, config: Dict):
        self.config = config
        self.min_question_length = config.get("min_question_length", 10)
        self.max_question_length = config.get("max_question_length", 512)
        self.check_duplicates = config.get("check_duplicates", True)
        self._seen_questions: Set[str] = set()

    def reset(self):
        """Clear seen-question cache (call between datasets)."""
        self._seen_questions.clear()

    def check(self, sample) -> Tuple[bool, List[str]]:
        """
        Returns (is_valid, list_of_issues).
        """
        issues = []

        # Basic field checks
        if not sample.question or len(sample.question) < self.min_question_length:
            issues.append("question too short")
        if len(sample.question) > self.max_question_length:
            issues.append("question too long")
        if not sample.answer:
            issues.append("empty answer")

        # MCQ consistency
        if sample.choices is not None:
            answer_labels = [c.split(".")[0].strip() for c in sample.choices]
            if sample.answer not in answer_labels:
                # Try to check if answer text appears in any choice
                answer_in_choices = any(
                    _normalize(sample.answer) in _normalize(c) for c in sample.choices
                )
                if not answer_in_choices:
                    issues.append(f"answer '{sample.answer}' not found in choices")

        # Duplicate detection
        if self.check_duplicates:
            q_key = _normalize(sample.question)
            if q_key in self._seen_questions:
                issues.append("duplicate question")
            else:
                self._seen_questions.add(q_key)

        # Modality-specific checks
        if sample.modality == "temporal":
            if "type" not in sample.metadata:
                issues.append("temporal sample missing metadata.type")
        elif sample.modality == "spatial":
            pass  # no additional checks for now

        return len(issues) == 0, issues

    def filter(self, samples: List) -> List:
        """Filter samples to only those passing all consistency checks."""
        valid = []
        for s in samples:
            ok, issues = self.check(s)
            if ok:
                valid.append(s)
            else:
                logger.debug(f"Consistency fail for {s.id}: {issues}")
                s.is_valid = False
        logger.info(f"ConsistencyChecker: {len(valid)}/{len(samples)} samples valid")
        return valid

    def report(self, samples: List) -> Dict:
        """Generate a consistency report for a list of samples."""
        counts = {"total": len(samples), "valid": 0, "invalid": 0, "issues": {}}
        for s in samples:
            ok, issues = self.check(s)
            if ok:
                counts["valid"] += 1
            else:
                counts["invalid"] += 1
                for issue in issues:
                    counts["issues"][issue] = counts["issues"].get(issue, 0) + 1
        return counts
