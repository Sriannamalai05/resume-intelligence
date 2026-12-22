from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Conversation, ConversationMessage

router = APIRouter(prefix="/api/conversations", tags=["conversation history"])


class CreateConversation(BaseModel):
    title: str = Field(default="New conversation", min_length=1, max_length=255)


class AddMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=20000)
    context: dict = Field(default_factory=dict)


def _serialize_conversation(item: Conversation) -> dict:
    return {
        "id": item.id,
        "title": item.title,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
        "message_count": len(item.messages),
    }


@router.get("")
def list_conversations(
    q: str = Query(default="", max_length=200),
    limit: int = Query(default=100, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict:
    statement = select(Conversation)
    term = q.strip()
    if term:
        statement = statement.where(
            Conversation.title.ilike(f"%{term}%")
            | Conversation.messages.any(ConversationMessage.content.ilike(f"%{term}%"))
        )
    items = db.scalars(statement.order_by(Conversation.updated_at.desc()).limit(limit)).unique().all()
    return {"conversations": [_serialize_conversation(item) for item in items]}


@router.post("", status_code=201)
def create_conversation(request: CreateConversation, db: Session = Depends(get_db)) -> dict:
    item = Conversation(title=request.title.strip() or "New conversation")
    db.add(item)
    db.commit()
    db.refresh(item)
    return _serialize_conversation(item)


@router.get("/{conversation_id}")
def get_conversation(conversation_id: str, db: Session = Depends(get_db)) -> dict:
    try:
        canonical_id = str(UUID(conversation_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    item = db.get(Conversation, canonical_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {
        **_serialize_conversation(item),
        "messages": [
            {"id": message.id, "role": message.role, "content": message.content,
             "context": message.context_data or {}, "created_at": message.created_at}
            for message in item.messages
        ],
    }


@router.post("/{conversation_id}/messages", status_code=201)
def add_message(conversation_id: str, request: AddMessage, db: Session = Depends(get_db)) -> dict:
    try:
        canonical_id = str(UUID(conversation_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Conversation not found") from exc
    item = db.get(Conversation, canonical_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    sequence = (db.scalar(select(func.max(ConversationMessage.sequence)).where(
        ConversationMessage.conversation_id == item.id
    )) or 0) + 1
    message = ConversationMessage(
        conversation_id=item.id,
        sequence=sequence,
        role=request.role,
        content=request.content,
        context_data=request.context,
    )
    item.updated_at = datetime.now(timezone.utc)
    db.add(message)
    db.commit()
    db.refresh(message)
    return {"id": message.id, "sequence": message.sequence, "created_at": message.created_at}
