import random
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseGenerator, Sample

EVENT_TYPES = [
    "a person walks into the scene",
    "an object falls",
    "two objects collide",
    "a person picks up an object",
    "a vehicle passes by",
    "someone sits down",
    "an action is completed",
    "a light turns on/off",
]

TEMPORAL_RELATIONS = ["before", "after", "at the same time as", "during"]

ORDER_TEMPLATES = [
    "What happens first: {e1} or {e2}?",
    "Which event occurs before the other: {e1} or {e2}?",
    "Does {e1} happen before or after {e2}?",
]

DURATION_TEMPLATES = [
    "Approximately how long does {event} last?",
    "What is the duration of {event}?",
]


class TemporalReasoningGenerator(BaseGenerator):
    """
    Generates temporal reasoning QA from annotated video clips.

    Source format:
      {
        'events': [{'label': str, 'start': float, 'end': float}],
        'duration': float,  # video duration in seconds
        'fps': int,
      }
    """

    def __init__(self, config: Dict):
        super().__init__(config)
        self.modality = "temporal"
        self.question_types = config.get("question_types", ["ordering", "duration", "localization"])

    def generate_one(self, source: Any) -> Sample:
        events = source.get("events", [])
        duration = source.get("duration", 60.0)

        if len(events) < 2:
            raise ValueError("Need at least 2 events for temporal reasoning")

        qtype = random.choice(self.question_types)
        if qtype == "ordering":
            return self._ordering_question(events)
        elif qtype == "duration":
            return self._duration_question(events)
        elif qtype == "localization":
            return self._localization_question(events, duration)
        else:
            return self._ordering_question(events)

    def _ordering_question(self, events: List[Dict]) -> Sample:
        e1, e2 = random.sample(events, 2)
        correct = e1["label"] if e1["start"] < e2["start"] else e2["label"]
        template = random.choice(ORDER_TEMPLATES)
        question = template.format(e1=e1["label"], e2=e2["label"])
        distractors = [e2["label"] if correct == e1["label"] else e1["label"],
                       "They happen simultaneously", "Cannot be determined"]
        return self._format_mcq(question, correct, distractors[:3])

    def _duration_question(self, events: List[Dict]) -> Sample:
        event = random.choice(events)
        dur = event["end"] - event["start"]
        template = random.choice(DURATION_TEMPLATES)
        question = template.format(event=event["label"])
        # Generate plausible distractors
        offsets = [-dur * 0.5, dur * 0.5, dur * 1.5]
        distractors = [f"{max(0.1, dur + o):.1f}s" for o in offsets]
        correct = f"{dur:.1f}s"
        return self._format_mcq(question, correct, distractors)

    def _localization_question(self, events: List[Dict], duration: float) -> Sample:
        event = random.choice(events)
        midpoint = (event["start"] + event["end"]) / 2
        rel_pos = midpoint / duration
        if rel_pos < 0.33:
            answer = "early in the video"
        elif rel_pos < 0.66:
            answer = "in the middle of the video"
        else:
            answer = "late in the video"
        question = f"When does '{event['label']}' occur?"
        distractors = ["early in the video", "in the middle of the video", "late in the video"]
        distractors = [d for d in distractors if d != answer]
        return self._format_mcq(question, answer, distractors)

    @staticmethod
    def make_synthetic_source(n_events: int = 4, duration: float = 120.0) -> Dict:
        events = []
        cursor = 0.0
        for i in range(n_events):
            gap = random.uniform(1.0, 10.0)
            start = cursor + gap
            end = start + random.uniform(2.0, 15.0)
            events.append({
                "label": random.choice(EVENT_TYPES),
                "start": round(start, 2),
                "end": round(min(end, duration - 0.1), 2),
            })
            cursor = end
            if cursor >= duration:
                break
        return {"events": events, "duration": duration, "fps": 30}
