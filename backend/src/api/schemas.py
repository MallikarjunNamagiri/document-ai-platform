from pydantic import BaseModel, Field, field_validator
from typing import List

MAX_HISTORY_TURNS = 20
MAX_TURN_CHARS = 4000


class ChatTurn(BaseModel):
    role: str = Field(max_length=20)
    content: str

    @field_validator("content")
    @classmethod
    def _trim(cls, value: str) -> str:
        # Long earlier answers are cut, not rejected: history only feeds the question-rewriting step.
        return value[:MAX_TURN_CHARS]


class QueryRequest(BaseModel):
    # The tighter question limit (MAX_QUESTION_CHARS, a friendly 400) is applied in the endpoint; this one only
    # stops absurd payloads from being parsed at all.
    question: str = Field(max_length=10000)
    document_hash: str = Field(min_length=1, max_length=128)
    chat_history: List[ChatTurn] = Field(default_factory=list)

    @field_validator("chat_history", mode="before")
    @classmethod
    def _recent_turns(cls, value):
        # Only the most recent turns matter; a long conversation must not make the request fail.
        if isinstance(value, list):
            return value[-MAX_HISTORY_TURNS:]
        return value

class DocumentInfo(BaseModel):
    name: str
    hash: str
    chunk_count: int
