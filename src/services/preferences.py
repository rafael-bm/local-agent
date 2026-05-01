"""Persistent key-value user preferences backed by Postgres."""

from __future__ import annotations

import os
from typing import Optional

import psycopg2
from psycopg2.extras import execute_values

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://agent:agent@localhost:5432/agent_memory",
)

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS user_preferences (
    user_id  TEXT NOT NULL,
    key      TEXT NOT NULL,
    value    TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, key)
);
"""


def _connect():
    conn = psycopg2.connect(DB_URL)
    conn.autocommit = True
    return conn


def _ensure_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(_CREATE_TABLE)


def save_preference(user_id: str, key: str, value: str) -> str:
    """Upsert a single preference for the given user."""
    conn = _connect()
    _ensure_table(conn)
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO user_preferences (user_id, key, value)
            VALUES (%s, %s, %s)
            ON CONFLICT (user_id, key)
            DO UPDATE SET value = EXCLUDED.value;
            """,
            (user_id, key, value),
        )
    conn.close()
    return f"Saved preference {key}={value}"


def get_preference(user_id: str, key: str) -> str:
    """Retrieve a single preference by key."""
    conn = _connect()
    _ensure_table(conn)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT value FROM user_preferences WHERE user_id = %s AND key = %s;",
            (user_id, key),
        )
        row = cur.fetchone()
    conn.close()
    if row:
        return row[0]
    return f"No preference found for key '{key}'."


def get_all_preferences(user_id: str) -> str:
    """Retrieve all preferences for a user as a formatted string."""
    conn = _connect()
    _ensure_table(conn)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT key, value FROM user_preferences WHERE user_id = %s ORDER BY key;",
            (user_id,),
        )
        rows = cur.fetchall()
    conn.close()
    if not rows:
        return "No preferences saved yet."
    return "\n".join(f"  {k} = {v}" for k, v in rows)


def get_all_preferences_dict(user_id: str) -> dict[str, str]:
    """Retrieve all preferences for a user as a dict."""
    conn = _connect()
    _ensure_table(conn)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT key, value FROM user_preferences WHERE user_id = %s ORDER BY key;",
            (user_id,),
        )
        rows = cur.fetchall()
    conn.close()
    return {k: v for k, v in rows}
