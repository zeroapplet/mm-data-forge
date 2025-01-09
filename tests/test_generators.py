import pytest
from mm_dataforge.generators import (
    SpatialReasoningGenerator,
    TemporalReasoningGenerator,
    AudioReasoningGenerator,
)
from mm_dataforge.generators.base import Sample


def test_spatial_binary():
    gen = SpatialReasoningGenerator({"question_types": ["binary"]})
    src = SpatialReasoningGenerator.make_synthetic_source(3)
    s = gen.generate_one(src)
    assert isinstance(s, Sample)
    assert s.modality == "spatial"
    assert s.answer in ("yes", "no")


def test_spatial_mcq():
    gen = SpatialReasoningGenerator({"question_types": ["mcq"]})
    src = SpatialReasoningGenerator.make_synthetic_source(3)
    s = gen.generate_one(src)
    assert s.choices is not None
    assert len(s.choices) == 4
    assert s.answer in "ABCD"


def test_spatial_counting():
    gen = SpatialReasoningGenerator({"question_types": ["counting"]})
    src = SpatialReasoningGenerator.make_synthetic_source(5)
    s = gen.generate_one(src)
    assert s.answer.isdigit()


def test_temporal_ordering():
    gen = TemporalReasoningGenerator({"question_types": ["ordering"]})
    src = TemporalReasoningGenerator.make_synthetic_source(3)
    s = gen.generate_one(src)
    assert s.choices is not None


def test_temporal_duration():
    gen = TemporalReasoningGenerator({"question_types": ["duration"]})
    src = TemporalReasoningGenerator.make_synthetic_source(3)
    s = gen.generate_one(src)
    assert "s" in s.answer  # duration format


def test_audio_event_detection():
    gen = AudioReasoningGenerator({"question_types": ["event_detection"]})
    src = AudioReasoningGenerator.make_synthetic_source(3)
    s = gen.generate_one(src)
    assert s.answer in ("yes", "no")


def test_audio_emotion():
    gen = AudioReasoningGenerator({"question_types": ["emotion"]})
    src = AudioReasoningGenerator.make_synthetic_source(2)
    s = gen.generate_one(src)
    assert s.choices is not None
    assert len(s.choices) == 4


def test_batch_generation():
    gen = SpatialReasoningGenerator({})
    sources = [SpatialReasoningGenerator.make_synthetic_source() for _ in range(10)]
    samples = gen.generate_batch(sources)
    assert len(samples) == 10


def test_stats():
    gen = SpatialReasoningGenerator({})
    assert gen.stats["generated"] == 0
    src = SpatialReasoningGenerator.make_synthetic_source()
    gen.generate_one(src)
    assert gen.stats["generated"] == 1
