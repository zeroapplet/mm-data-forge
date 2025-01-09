import pytest
from mm_dataforge.generators.base import Sample
from mm_dataforge.quality.consistency import ConsistencyChecker


def make_sample(**kwargs) -> Sample:
    defaults = dict(
        modality="spatial",
        question="Is the red circle to the left of the blue square?",
        answer="yes",
    )
    defaults.update(kwargs)
    return Sample(**defaults)


def test_consistency_basic_pass():
    checker = ConsistencyChecker({})
    s = make_sample()
    ok, issues = checker.check(s)
    assert ok, issues


def test_consistency_short_question():
    checker = ConsistencyChecker({})
    s = make_sample(question="Hi?")
    ok, issues = checker.check(s)
    assert not ok
    assert "question too short" in issues


def test_consistency_empty_answer():
    checker = ConsistencyChecker({})
    s = make_sample(answer="")
    ok, issues = checker.check(s)
    assert not ok
    assert "empty answer" in issues


def test_consistency_duplicate():
    checker = ConsistencyChecker({"check_duplicates": True})
    s1 = make_sample()
    s2 = make_sample()
    ok1, _ = checker.check(s1)
    ok2, issues = checker.check(s2)
    assert ok1
    assert not ok2
    assert "duplicate question" in issues


def test_consistency_mcq_answer_in_choices():
    checker = ConsistencyChecker({})
    s = make_sample(
        question="What spatial relationship exists between objects?",
        answer="A",
        choices=["A. above", "B. below", "C. left", "D. right"],
    )
    ok, issues = checker.check(s)
    assert ok, issues


def test_consistency_mcq_answer_missing():
    checker = ConsistencyChecker({})
    s = make_sample(
        question="What spatial relationship exists between the two shapes?",
        answer="Z",
        choices=["A. above", "B. below", "C. left", "D. right"],
    )
    ok, issues = checker.check(s)
    assert not ok


def test_consistency_filter():
    checker = ConsistencyChecker({})
    samples = [
        make_sample(question="Is the red circle above the blue square now?"),
        make_sample(question="Hi?"),  # too short
    ]
    valid = checker.filter(samples)
    assert len(valid) == 1


def test_consistency_report():
    checker = ConsistencyChecker({})
    samples = [
        make_sample(question="Is the red square above the green circle here?"),
        make_sample(question="No"),  # short
    ]
    report = checker.report(samples)
    assert report["total"] == 2
    assert report["invalid"] >= 1
