"""Durable single-user practice, with revision control and an atomic command journal."""

import hashlib
import json
from typing import Literal
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import Field, model_validator
from sqlalchemy import JSON, Column, Integer, MetaData, String, Table, insert, select, update

from .schemas import ErrorOut, StrictModel


MCP_TOOLS = []
QUESTIONS = [
    {"id": "vlan", "question": "Which boundary does a VLAN define?",
     "options": ["A logical Layer 2 broadcast domain", "An encryption tunnel",
                 "An Internet routing protocol", "A DNS record"],
     "correct": 0, "explanation": "A VLAN is a logical Layer 2 broadcast domain."},
    {"id": "subnet", "question": "How many ordinary host addresses fit in a /26?",
     "options": ["64", "62", "26", "32"], "correct": 1,
     "explanation": "2^(32-26) - 2 = 62 ordinary host addresses."},
    {"id": "dhcp", "question": "Which service can supply a host's IPv4 settings?",
     "options": ["NTP", "DNS", "DHCP", "SSH"], "correct": 2,
     "explanation": "DHCP can lease IPv4 configuration; DNS resolves names."},
]
QUESTION_HASH = hashlib.sha256(json.dumps(QUESTIONS, sort_keys=True).encode()).hexdigest()
metadata = MetaData()
sessions = Table("practice_sessions", metadata,
                 Column("id", String(36), primary_key=True),
                 Column("revision", Integer, nullable=False),
                 Column("state", JSON, nullable=False))
commands = Table("practice_commands", metadata,
                 Column("session_id", String(36), primary_key=True),
                 Column("key", String(80), primary_key=True),
                 Column("payload_sha256", String(64), nullable=False),
                 Column("response", JSON, nullable=False))


def initialize(store):
    metadata.create_all(store.engine)


class Empty(StrictModel):
    pass


class PracticeQuestion(StrictModel):
    id: str
    question: str
    options: list[str]


class SessionOut(StrictModel):
    id: str
    revision: int
    status: Literal["active", "paused", "complete"]
    cursor: int
    score: int
    total: int
    question: PracticeQuestion | None
    last_feedback: str | None
    replayed: bool
    corpus_sha256: str
    question_set_sha256: str


class Action(StrictModel):
    kind: Literal["answer", "pause", "resume"]
    expected_revision: int = Field(strict=True, ge=0)
    idempotency_key: str = Field(pattern=r"^[A-Za-z0-9_-]{8,80}$")
    answer: int | None = Field(default=None, strict=True, ge=0, le=3)

    @model_validator(mode="after")
    def valid_answer(self):
        if (self.kind == "answer") != (self.answer is not None):
            raise ValueError("Only answer actions require an answer option")
        return self


def view(identifier, revision, state, replayed=False):
    if state["question_set_sha256"] != QUESTION_HASH:
        raise HTTPException(409, "QUESTION_SET_CHANGED")
    question = QUESTIONS[state["cursor"]] if state["cursor"] < len(QUESTIONS) else None
    return {
        "id": identifier, "revision": revision, "status": state["status"],
        "cursor": state["cursor"], "score": state["score"], "total": len(QUESTIONS),
        "question": {k: v for k, v in question.items() if k in ("id", "question", "options")}
        if question is not None else None,
        "last_feedback": state["last_feedback"], "replayed": replayed,
        "corpus_sha256": state["corpus_sha256"], "question_set_sha256": QUESTION_HASH}


def register(app, database, compare_handler, feature_tools):
    errors = {404: {"model": ErrorOut}, 409: {"model": ErrorOut}, 503: {"model": ErrorOut}}

    @app.post("/sessions", response_model=SessionOut, responses=errors)
    def create(request: Empty):
        store = database()
        identifier = str(uuid4())
        state = {"status": "active", "cursor": 0, "score": 0, "last_feedback": None,
                 "question_set_sha256": QUESTION_HASH,
                 "corpus_sha256": store.snapshot()["metadata"]["corpus_sha256"]}
        with store.engine.begin() as connection:
            connection.execute(insert(sessions).values(id=identifier, revision=0, state=state))
        return view(identifier, 0, state)

    @app.get("/sessions/{session_id}", response_model=SessionOut, responses=errors)
    def get(session_id: UUID):
        with database().engine.connect() as connection:
            row = connection.execute(
                select(sessions).where(sessions.c.id == str(session_id))).mappings().first()
        if row is None:
            raise HTTPException(404, "SESSION_NOT_FOUND")
        return view(row["id"], row["revision"], row["state"])

    @app.post("/sessions/{session_id}/actions", response_model=SessionOut, responses=errors)
    def apply(session_id: UUID, request: Action):
        store = database()
        identifier = str(session_id)
        payload_hash = hashlib.sha256(json.dumps(
            request.model_dump(exclude={"idempotency_key"}), sort_keys=True).encode()).hexdigest()
        with store.engine.begin() as connection:
            row = connection.execute(select(sessions).where(
                sessions.c.id == identifier).with_for_update()).mappings().first()
            if row is None:
                raise HTTPException(404, "SESSION_NOT_FOUND")
            previous = connection.execute(select(commands).where(
                commands.c.session_id == identifier,
                commands.c.key == request.idempotency_key)).mappings().first()
            if previous is not None:
                if previous["payload_sha256"] != payload_hash:
                    raise HTTPException(409, "IDEMPOTENCY_KEY_REUSED")
                return {**previous["response"], "replayed": True}
            if row["revision"] != request.expected_revision:
                raise HTTPException(409, "STALE_REVISION")
            state = dict(row["state"])
            if state["question_set_sha256"] != QUESTION_HASH:
                raise HTTPException(409, "QUESTION_SET_CHANGED")
            if request.kind == "pause" and state["status"] == "active":
                state["status"] = "paused"
            elif request.kind == "resume" and state["status"] == "paused":
                state["status"] = "active"
            elif request.kind == "answer" and state["status"] == "active":
                question = QUESTIONS[state["cursor"]]
                state["score"] += int(request.answer == question["correct"])
                state["cursor"] += 1
                state["last_feedback"] = (
                    ("Correct. " if request.answer == question["correct"] else "Not yet. ")
                    + question["explanation"])
                if state["cursor"] == len(QUESTIONS):
                    state["status"] = "complete"
            else:
                raise HTTPException(409, "ILLEGAL_TRANSITION")
            revision = row["revision"] + 1
            result = connection.execute(update(sessions).where(
                sessions.c.id == identifier, sessions.c.revision == row["revision"]
            ).values(revision=revision, state=state))
            if result.rowcount != 1:
                raise HTTPException(409, "STALE_REVISION")
            response = view(identifier, revision, state)
            connection.execute(insert(commands).values(
                session_id=identifier, key=request.idempotency_key,
                payload_sha256=payload_hash, response=response))
        return response
