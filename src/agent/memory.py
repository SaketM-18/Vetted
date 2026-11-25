import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
from src.db.connection import get_db_connection, check_db_health

logger = logging.getLogger(__name__)

# In-memory storage fallback for local development
_LOCAL_SESSION_MEMORY: Dict[str, List[Dict[str, Any]]] = {}


def add_message(
    session_id: str,
    role: str,
    content: Optional[str] = None,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    tool_call_id: Optional[str] = None
) -> None:
    """Persists a chat turn into PostgreSQL or in-memory fallback."""
    msg_record = {
        "role": role,
        "content": content,
        "tool_calls": tool_calls,
        "tool_call_id": tool_call_id,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    if check_db_health():
        try:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    # Ensure session exists
                    cur.execute(
                        """
                        INSERT INTO chat_sessions (session_id)
                        VALUES (%s)
                        ON CONFLICT (session_id) DO NOTHING;
                        """,
                        (session_id,)
                    )
                    # Insert message
                    cur.execute(
                        """
                        INSERT INTO messages (session_id, role, content, tool_calls, tool_call_id)
                        VALUES (%s, %s, %s, %s, %s);
                        """,
                        (
                            session_id,
                            role,
                            content,
                            json.dumps(tool_calls) if tool_calls else None,
                            tool_call_id
                        )
                    )
                conn.commit()
            return
        except Exception as e:
            logger.warning(f"Database message save failed ({e}), using memory fallback.")

    if session_id not in _LOCAL_SESSION_MEMORY:
        _LOCAL_SESSION_MEMORY[session_id] = []
    _LOCAL_SESSION_MEMORY[session_id].append(msg_record)


def get_messages(session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Retrieves conversation history for a given session."""
    if check_db_health():
        try:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT role, content, tool_calls, tool_call_id, created_at
                        FROM messages
                        WHERE session_id = %s
                        ORDER BY created_at ASC
                        LIMIT %s;
                        """,
                        (session_id, limit)
                    )
                    rows = cur.fetchall()
                    history = []
                    for r in rows:
                        history.append({
                            "role": r["role"],
                            "content": r["content"],
                            "tool_calls": r["tool_calls"],
                            "tool_call_id": r["tool_call_id"]
                        })
                    return history
        except Exception as e:
            logger.warning(f"Database message read failed ({e}), using memory fallback.")

    return _LOCAL_SESSION_MEMORY.get(session_id, [])[-limit:]


def clear_session(session_id: str) -> None:
    """Clears history for a session in PostgreSQL and local memory."""
    if session_id in _LOCAL_SESSION_MEMORY:
        del _LOCAL_SESSION_MEMORY[session_id]
    if check_db_health():
        try:
            with get_db_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM messages WHERE session_id = %s;", (session_id,))
                conn.commit()
        except Exception as e:
            logger.warning(f"Database session clear failed ({e}).")
