import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base import BaseGenerator, Sample

SOUND_EVENTS = [
    "dog barking", "car engine", "rain on window", "keyboard typing",
    "crowd noise", "bird chirping", "phone ringing", "music playing",
    "door slamming", "children laughing", "alarm beeping",
]

EMOTION_LABELS = ["happy", "sad", "angry", "fearful", "neutral", "surprised"]

PITCH_LABELS = ["very low", "low", "medium", "high", "very high"]

VOLUME_LABELS = ["very quiet", "quiet", "moderate", "loud", "very loud"]


class AudioReasoningGenerator(BaseGenerator):
    """
    Generates audio-based reasoning QA.

    Source format:
      {
        'events': [{'label': str, 'start': float, 'end': float, 'confidence': float}],
        'transcript': str,             # optional ASR transcript
        'emotion': str,                # optional speaker emotion
        'duration': float,
        'sample_rate': int,
      }
    """

    def __init__(self, config: Dict):
        super().__init__(config)
        self.modality = "audio"
        self.question_types = config.get(
            "question_types", ["event_detection", "emotion", "transcription", "ordering"]
        )

    def generate_one(self, source: Any) -> Sample:
        qtype = random.choice(self.question_types)
        if qtype == "event_detection":
            return self._event_detection(source)
        elif qtype == "emotion":
            return self._emotion_recognition(source)
        elif qtype == "transcription":
            return self._transcription_qa(source)
        elif qtype == "ordering":
            return self._audio_ordering(source)
        return self._event_detection(source)

    def _event_detection(self, source: Dict) -> Sample:
        events = source.get("events", [])
        if not events:
            raise ValueError("No audio events in source")
        target = random.choice(events)
        if random.random() < 0.5:
            question = f"Is there {target['label']} in this audio clip?"
            answer = "yes"
        else:
            absent = random.choice([e for e in SOUND_EVENTS if e != target["label"]])
            question = f"Is there {absent} in this audio clip?"
            answer = "no"
        return Sample(
            modality=self.modality,
            question=question,
            answer=answer,
            metadata={"type": "event_detection", "events": [e["label"] for e in events]},
        )

    def _emotion_recognition(self, source: Dict) -> Sample:
        emotion = source.get("emotion")
        if not emotion:
            emotion = random.choice(EMOTION_LABELS)
        question = "What emotion does the speaker express in this audio?"
        distractors = random.sample([e for e in EMOTION_LABELS if e != emotion], 3)
        return self._format_mcq(question, emotion, distractors)

    def _transcription_qa(self, source: Dict) -> Sample:
        transcript = source.get("transcript", "")
        if not transcript:
            raise ValueError("No transcript in source")
        words = transcript.split()
        if len(words) < 4:
            raise ValueError("Transcript too short")
        # Ask about a specific word position
        idx = random.randint(0, len(words) - 1)
        question = f"What is the {idx + 1}th word spoken in the audio?"
        correct = words[idx]
        distractors = random.sample([w for w in words if w != correct][:5], min(3, len(words) - 1))
        if len(distractors) < 3:
            distractors += ["[inaudible]", "the", "and"][:3 - len(distractors)]
        return self._format_mcq(question, correct, distractors[:3])

    def _audio_ordering(self, source: Dict) -> Sample:
        events = source.get("events", [])
        if len(events) < 2:
            raise ValueError("Need at least 2 events")
        e1, e2 = random.sample(events, 2)
        first = e1 if e1["start"] < e2["start"] else e2
        second = e2 if first is e1 else e1
        question = f"Which sound appears first: '{e1['label']}' or '{e2['label']}'?"
        return self._format_mcq(
            question, first["label"],
            [second["label"], "They appear simultaneously", "Cannot be determined"],
        )

    @staticmethod
    def make_synthetic_source(n_events: int = 3) -> Dict:
        events = []
        cursor = 0.0
        for _ in range(n_events):
            start = cursor + random.uniform(0.5, 3.0)
            end = start + random.uniform(1.0, 5.0)
            events.append({
                "label": random.choice(SOUND_EVENTS),
                "start": round(start, 2),
                "end": round(end, 2),
                "confidence": round(random.uniform(0.7, 1.0), 3),
            })
            cursor = end
        return {
            "events": events,
            "transcript": "this is a synthetic transcript for testing purposes",
            "emotion": random.choice(EMOTION_LABELS),
            "duration": cursor + random.uniform(1.0, 5.0),
            "sample_rate": 16000,
        }
