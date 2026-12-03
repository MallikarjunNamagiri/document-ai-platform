"""A high similarity score means similar wording, not the same answer: "clause 6.2" and "clause 6.3"
score 99.7% with the real embedding model. The cache must not reuse an answer across such differences."""
import json

import pytest

from src.core import cache


class FakeRedis:
    def __init__(self, entries: dict):
        self.entries = entries

    def hgetall(self, key):
        return {q: json.dumps({"query": q, "answer": a, "vector": v}) for q, (a, v) in self.entries.items()}


class SameDirectionEmbeddings:
    """Every new question scores 100% against a stored [1, 0], so only the wording rules can reject it."""

    def embed_query(self, text):
        return [1.0, 0.0]


@pytest.fixture
def lookup(monkeypatch):
    monkeypatch.setattr(cache, "get_embeddings", lambda: SameDirectionEmbeddings())

    def run(question: str, entries: dict):
        monkeypatch.setattr(cache, "redis_client", FakeRedis(entries))
        hit = cache.check_semantic_cache(question, "doc", 0.88)
        return None if hit is None else hit["response"]

    return run


def stored(question: str):
    return {question: ("saved answer", [1.0, 0.0])}


@pytest.mark.parametrize(
    "saved, asked",
    [
        ("What are the requirements in clause 6.2?", "What are the requirements in clause 6.3?"),
        ("What does clause 9.2 require?", "What does clause 9.3 require?"),
        ("What does clause 6 require?", "What does the clause require?"),
        ("What must the risk treatment plan include?", "What must the risk treatment plan not include?"),
        ("Which controls are mandatory?", "Which controls aren't mandatory?"),
        ("Can the scope be changed?", "Why can the scope never be changed?"),
        ("Which controls must be included in the statement?", "Which controls must be excluded from the statement?"),
    ],
)
def test_a_similar_question_with_a_different_meaning_is_not_a_hit(lookup, saved, asked):
    assert lookup(asked, stored(saved)) is None
    assert lookup(saved, stored(asked)) is None


@pytest.mark.parametrize(
    "saved, asked",
    [
        (
            "What are the objectives requirements in ISO 27001 clause 6.2?",
            "According to ISO 27001 clause 6.2, what requirements must objectives meet?",
        ),
        ("What must the plan not include?", "Which things mustn't the plan include?"),
        ("Who approves the plan?", "Who is it that approves the plan?"),
        ("Do we keep a note of decisions?", "Is a note of decisions kept?"),
    ],
)
def test_a_reworded_question_with_the_same_specifics_is_still_a_hit(lookup, saved, asked):
    assert lookup(asked, stored(saved)) == "saved answer"


def test_a_rejected_closest_match_does_not_hide_a_valid_one(lookup):
    entries = {
        "What does clause 6.3 require?": ("answer for 6.3", [1.0, 0.0]),
        "What is required by clause 6.2?": ("answer for 6.2", [0.95, 0.31]),
    }

    assert lookup("What does clause 6.2 require?", entries) == "answer for 6.2"
