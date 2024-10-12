import abc
import uuid
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Sample:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    modality: str = ""
    question: str = ""
    answer: str = ""
    choices: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    quality_score: float = -1.0
    is_valid: bool = True

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "modality": self.modality,
            "question": self.question,
            "answer": self.answer,
            "choices": self.choices,
            "metadata": self.metadata,
            "quality_score": self.quality_score,
        }


class BaseGenerator(abc.ABC):
    """Base class for all modality-specific dataset generators."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.modality = config.get("modality", "unknown")
        self._generated = 0

    @abc.abstractmethod
    def generate_one(self, source: Any) -> Sample:
        """Generate a single sample from a source asset."""
        ...

    def generate_batch(self, sources: List[Any], n: Optional[int] = None) -> List[Sample]:
        n = n or len(sources)
        samples = []
        for src in sources[:n]:
            try:
                s = self.generate_one(src)
                samples.append(s)
                self._generated += 1
            except Exception as e:
                logger.warning(f"Failed to generate sample from {src}: {e}")
        return samples

    @property
    def stats(self) -> Dict:
        return {"modality": self.modality, "generated": self._generated}

    def _format_mcq(self, question: str, correct: str, distractors: List[str]) -> Sample:
        import random
        choices = [correct] + distractors
        random.shuffle(choices)
        answer_idx = choices.index(correct)
        answer_label = "ABCD"[answer_idx]
        formatted_choices = [f"{l}. {c}" for l, c in zip("ABCD", choices)]
        return Sample(
            modality=self.modality,
            question=question,
            answer=answer_label,
            choices=formatted_choices,
        )
