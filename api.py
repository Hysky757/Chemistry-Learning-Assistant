import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import BOOKS_PATH, MAX_TOKENS, VECTOR_STORE_PATH
from core.history import (
    HISTORY_PATH,
    create_conversation,
    delete_chat,
    find_or_create_user,
    get_user_conversations,
    load_history,
    save_chat,
)

app = FastAPI(
    title="Chemistry RAG API",
    version="1.0.0",
    description=(
        "API for user login, per-user chat conversations, chat history, and "
        "Chemistry RAG question answering. Swagger docs are available at /docs."
    ),
)


class LoginRequest(BaseModel):
    first_name: str = Field(..., min_length=1, description="User first name")
    last_name: str = Field(..., min_length=1, description="User last name")


class LoginResponse(BaseModel):
    user_id: str
    first_name: str
    last_name: str
    conversation_id: str


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str


class ConversationListResponse(BaseModel):
    user_id: str
    conversations: List[ConversationSummary]


class CreateConversationResponse(BaseModel):
    user_id: str
    conversation_id: str


class MessageRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Chemistry question")
    include_passages: bool = Field(
        default=True,
        description="Include retrieved passages in response",
    )
    top_k: int = Field(default=10, ge=1, le=20, description="Number of passages")
    max_tokens: int = Field(
        default=MAX_TOKENS,
        ge=128,
        le=4096,
        description="LLM max output tokens",
    )


class ChatMessage(BaseModel):
    role: str
    content: str


class HistoryItem(BaseModel):
    book: str
    question: str
    answer: str


class HistoryResponse(BaseModel):
    user_id: str
    conversation_id: str
    items: List[HistoryItem]
    messages: List[ChatMessage]


class ChatResponse(BaseModel):
    user_id: str
    conversation_id: str
    question: str
    answer: str
    passages: Optional[List[Dict[str, Any]]] = None


_rag_lock = threading.Lock()
_rag_index = None
_rag_chunks = None


def _normalize_name(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail=f"{field_name} is required")
    return cleaned


def _users_file_path() -> Path:
    return Path(HISTORY_PATH) / "users.json"


def _conversation_file_path(user_id: str, conversation_id: str) -> Path:
    return Path(HISTORY_PATH) / user_id / f"{conversation_id}.json"


def _load_users_map() -> Dict[str, Dict[str, str]]:
    users_file = _users_file_path()
    if not users_file.exists():
        return {}
    try:
        with users_file.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail="users.json is corrupted") from exc
    return data if isinstance(data, dict) else {}


def _ensure_user_exists(user_id: str) -> None:
    users = _load_users_map()
    if user_id not in users:
        raise HTTPException(status_code=404, detail="User not found")


def _ensure_conversation_ownership(user_id: str, conversation_id: str) -> None:
    convo_path = _conversation_file_path(user_id, conversation_id)
    if not convo_path.exists():
        raise HTTPException(status_code=404, detail="Conversation not found for user")


def _materialize_conversation(user_id: str, conversation_id: str) -> None:
    user_folder = Path(HISTORY_PATH) / user_id
    user_folder.mkdir(parents=True, exist_ok=True)
    convo_path = _conversation_file_path(user_id, conversation_id)
    if not convo_path.exists():
        convo_path.write_text("[]", encoding="utf-8")


def _serialize_conversations(
    user_id: str,
    conversations: List[Tuple[str, Optional[str]]],
) -> List[ConversationSummary]:
    def _mtime(conv_id: str) -> float:
        path = _conversation_file_path(user_id, conv_id)
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    ordered = sorted(conversations, key=lambda item: _mtime(item[0]), reverse=True)
    return [
        ConversationSummary(
            conversation_id=conv_id,
            title=(first_question or "New conversation"),
        )
        for conv_id, first_question in ordered
    ]


def _serialize_history(rows: List[Tuple[str, str, str]]) -> Tuple[List[HistoryItem], List[ChatMessage]]:
    items: List[HistoryItem] = []
    messages: List[ChatMessage] = []
    for book, question, answer in rows:
        items.append(HistoryItem(book=book, question=question, answer=answer))
        messages.append(ChatMessage(role="user", content=question))
        messages.append(ChatMessage(role="assistant", content=answer))
    return items, messages


def _chunk_book_text(raw_text: Any) -> List[Dict[str, Any]]:
    from core.splitter import chunk_text_with_metadata

    # The current splitter expects an iterable of page/passages, while loader returns a full string.
    passages = [raw_text] if isinstance(raw_text, str) else raw_text
    chunks = chunk_text_with_metadata(passages)
    return [chunk for chunk in chunks if str(chunk.get("text", "")).strip()]


def _build_or_load_rag():
    global _rag_index, _rag_chunks
    if _rag_index is not None and _rag_chunks is not None:
        return _rag_index, _rag_chunks

    with _rag_lock:
        if _rag_index is not None and _rag_chunks is not None:
            return _rag_index, _rag_chunks

        from core.embedder import embed_chunks, load_faiss, save_faiss_index
        from core.loader import load_book

        vector_folder = os.path.join(VECTOR_STORE_PATH, "chemistry_books")
        index_file = os.path.join(vector_folder, "index.faiss")
        chunks_file = os.path.join(vector_folder, "chunks.pkl")

        if not (os.path.exists(index_file) and os.path.exists(chunks_file)):
            books = load_book(BOOKS_PATH)
            if not books:
                raise RuntimeError("No PDF books found in books directory")

            all_chunks: List[Dict[str, Any]] = []
            for book_name, raw_text in books.items():
                chunks = _chunk_book_text(raw_text)
                for chunk in chunks:
                    chunk["book"] = book_name
                all_chunks.extend(chunks)

            if not all_chunks:
                raise RuntimeError("No text chunks were created from the books")

            embeddings = embed_chunks(all_chunks)
            save_faiss_index(embeddings, all_chunks, vector_folder)

        _rag_index, _rag_chunks = load_faiss(vector_folder)
        return _rag_index, _rag_chunks


def _run_chat_pipeline(question: str, top_k: int, max_tokens: int) -> Tuple[str, List[Dict[str, Any]]]:
    index, chunks = _build_or_load_rag()
    if not chunks:
        raise RuntimeError("RAG index is empty")

    from core.llm import generate_answer
    from core.retriever import retrieve

    effective_top_k = max(1, min(int(top_k), len(chunks)))
    passages = retrieve(question, index, chunks, top_k=effective_top_k)
    answer = generate_answer(passages, question, max_tokens=max_tokens)
    return answer, passages


@app.get("/", tags=["system"])
def root() -> Dict[str, str]:
    return {
        "message": "Chemistry RAG API is running",
        "docs": "/docs",
        "books_path": BOOKS_PATH,
        "history_path": HISTORY_PATH,
        "vector_store": os.path.join(VECTOR_STORE_PATH, "chemistry_books"),
    }


@app.get("/health", tags=["system"])
def health() -> Dict[str, Any]:
    vector_folder = os.path.join(VECTOR_STORE_PATH, "chemistry_books")
    return {
        "status": "ok",
        "books_path": BOOKS_PATH,
        "history_path": HISTORY_PATH,
        "vector_folder": vector_folder,
        "vector_index_exists": os.path.exists(os.path.join(vector_folder, "index.faiss")),
        "vector_chunks_exists": os.path.exists(os.path.join(vector_folder, "chunks.pkl")),
        "rag_loaded": _rag_index is not None and _rag_chunks is not None,
    }


@app.post("/auth/login", response_model=LoginResponse, tags=["auth"])
def login(payload: LoginRequest) -> LoginResponse:
    first_name = _normalize_name(payload.first_name, "first_name")
    last_name = _normalize_name(payload.last_name, "last_name")

    user_id = find_or_create_user(first_name, last_name)
    conversation_id = create_conversation(user_id)
    _materialize_conversation(user_id, conversation_id)

    return LoginResponse(
        user_id=user_id,
        first_name=first_name,
        last_name=last_name,
        conversation_id=conversation_id,
    )


@app.get(
    "/users/{user_id}/conversations",
    response_model=ConversationListResponse,
    tags=["conversations"],
)
def list_conversations(user_id: str) -> ConversationListResponse:
    _ensure_user_exists(user_id)
    conversations = get_user_conversations(user_id)
    return ConversationListResponse(
        user_id=user_id,
        conversations=_serialize_conversations(user_id, conversations),
    )


@app.post(
    "/users/{user_id}/conversations",
    response_model=CreateConversationResponse,
    tags=["conversations"],
)
def new_conversation(user_id: str) -> CreateConversationResponse:
    _ensure_user_exists(user_id)
    conversation_id = create_conversation(user_id)
    _materialize_conversation(user_id, conversation_id)
    return CreateConversationResponse(user_id=user_id, conversation_id=conversation_id)


@app.get(
    "/users/{user_id}/conversations/{conversation_id}/history",
    response_model=HistoryResponse,
    tags=["history"],
)
def conversation_history(user_id: str, conversation_id: str) -> HistoryResponse:
    _ensure_user_exists(user_id)
    _ensure_conversation_ownership(user_id, conversation_id)
    rows = load_history(user_id, conversation_id)
    items, messages = _serialize_history(rows)
    return HistoryResponse(
        user_id=user_id,
        conversation_id=conversation_id,
        items=items,
        messages=messages,
    )


@app.delete("/users/{user_id}/conversations/{conversation_id}", tags=["conversations"])
def remove_conversation(user_id: str, conversation_id: str) -> Dict[str, str]:
    _ensure_user_exists(user_id)
    _ensure_conversation_ownership(user_id, conversation_id)
    delete_chat(user_id, conversation_id)
    return {"status": "deleted", "conversation_id": conversation_id}


@app.post(
    "/users/{user_id}/conversations/{conversation_id}/messages",
    response_model=ChatResponse,
    tags=["chat"],
)
def send_message(user_id: str, conversation_id: str, payload: MessageRequest) -> ChatResponse:
    _ensure_user_exists(user_id)
    _ensure_conversation_ownership(user_id, conversation_id)

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is required")

    try:
        answer, passages = _run_chat_pipeline(
            question=question,
            top_k=payload.top_k,
            max_tokens=payload.max_tokens,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Chat pipeline failed: {exc}") from exc

    save_chat(
        user_id=user_id,
        book="chemistry_books",
        question=question,
        answer=answer,
        conversation_id=conversation_id,
    )

    return ChatResponse(
        user_id=user_id,
        conversation_id=conversation_id,
        question=question,
        answer=answer,
        passages=passages if payload.include_passages else None,
    )


@app.post("/rag/warmup", tags=["system"])
def warmup_rag() -> Dict[str, Any]:
    try:
        index, chunks = _build_or_load_rag()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG warmup failed: {exc}") from exc
    return {
        "status": "ready",
        "chunks": len(chunks),
        "index_type": type(index).__name__,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8003, reload=True)
