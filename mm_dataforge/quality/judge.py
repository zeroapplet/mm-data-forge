import json
import logging
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator of multimodal reasoning dataset quality.
You will be given a QA sample and must evaluate it on:
1. Clarity (0-3): Is the question unambiguous and clearly worded?
2. Answerability (0-3): Is the answer verifiable from the provided context?
3. Difficulty (0-3): Does the question require genuine reasoning, not trivial lookup?
4. Correctness (0-1): Is the provided answer actually correct?

Respond in JSON: {"clarity": int, "answerability": int, "difficulty": int, "correctness": int, "reason": str}
"""

JUDGE_USER_TEMPLATE = """Sample to evaluate:
Question: {question}
Answer: {answer}
Choices: {choices}
Modality: {modality}
Metadata: {metadata}

Provide your evaluation as JSON."""


class LLMJudge:
    """
    Uses an LLM to score the quality of generated QA samples.

    Supports OpenAI-compatible and Anthropic APIs.
    Scores are aggregated into a single quality_score in [0, 1].
    """

    def __init__(self, config: Dict):
        self.provider = config.get("provider", "openai")
        self.model = config.get("model", "gpt-4o-mini")
        self.threshold = config.get("threshold", 0.6)
        self.max_retries = config.get("max_retries", 3)
        self.retry_delay = config.get("retry_delay", 2.0)
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        if self.provider == "openai":
            import openai
            self._client = openai.OpenAI()
        elif self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic()
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
        return self._client

    def _call_api(self, question: str, answer: str, choices, modality: str, metadata: Dict) -> Dict:
        user_msg = JUDGE_USER_TEMPLATE.format(
            question=question, answer=answer,
            choices=choices or "N/A", modality=modality,
            metadata=json.dumps(metadata, ensure_ascii=False)[:300],
        )
        client = self._get_client()
        for attempt in range(self.max_retries):
            try:
                if self.provider == "openai":
                    resp = client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                            {"role": "user", "content": user_msg},
                        ],
                        response_format={"type": "json_object"},
                        temperature=0.0,
                    )
                    return json.loads(resp.choices[0].message.content)
                elif self.provider == "anthropic":
                    resp = client.messages.create(
                        model=self.model,
                        max_tokens=256,
                        system=JUDGE_SYSTEM_PROMPT,
                        messages=[{"role": "user", "content": user_msg}],
                    )
                    text = resp.content[0].text
                    start = text.find("{")
                    return json.loads(text[start:text.rfind("}") + 1])
            except Exception as e:
                logger.warning(f"Judge API call failed (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (attempt + 1))
        raise RuntimeError("Judge API failed after all retries")

    @staticmethod
    def _aggregate_scores(scores: Dict) -> float:
        clarity = scores.get("clarity", 0) / 3.0
        answerability = scores.get("answerability", 0) / 3.0
        difficulty = scores.get("difficulty", 0) / 3.0
        correctness = float(scores.get("correctness", 0))
        # correctness is a hard gate: wrong answers get near-zero score
        if correctness < 0.5:
            return 0.1 * (clarity + answerability + difficulty) / 3.0
        return 0.4 * correctness + 0.2 * clarity + 0.2 * answerability + 0.2 * difficulty

    def score(self, sample) -> float:
        """Score a single Sample. Returns quality score in [0, 1]."""
        try:
            raw = self._call_api(
                sample.question, sample.answer, sample.choices,
                sample.modality, sample.metadata,
            )
            return self._aggregate_scores(raw)
        except Exception as e:
            logger.error(f"Scoring failed for sample {sample.id}: {e}")
            return -1.0

    def filter(self, samples: List, threshold: Optional[float] = None) -> List:
        """Score and filter samples above threshold."""
        cutoff = threshold or self.threshold
        passed = []
        for s in samples:
            score = self.score(s)
            s.quality_score = score
            if score >= cutoff:
                passed.append(s)
            else:
                logger.debug(f"Filtered out sample {s.id} (score={score:.3f})")
        logger.info(f"LLMJudge: {len(passed)}/{len(samples)} samples passed (threshold={cutoff})")
        return passed
