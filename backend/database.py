"""数据持久化：会话（sessions）与消息（messages）。

提供两种后端，通过 `create_database` 工厂选择：
- SQLite（默认，零外部依赖，开箱即用）
- PostgreSQL（需安装 psycopg，通过 DSN 连接）

两种实现共享同一接口，便于后续平滑切换。
"""

import sqlite3
import time
from abc import ABC, abstractmethod
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional


class BaseDatabase(ABC):
    """数据库抽象接口。"""

    @abstractmethod
    def create_session(self, title: str = "") -> int:
        ...

    @abstractmethod
    def add_message(self, session_id: int, role: str, content: str) -> int:
        ...

    @abstractmethod
    def get_messages(self, session_id: int) -> List[Dict[str, str]]:
        ...

    @abstractmethod
    def list_sessions(self) -> List[Dict[str, Any]]:
        ...

    @abstractmethod
    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        ...


class SQLiteDatabase(BaseDatabase):
    def __init__(self, db_path: str):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self):
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT DEFAULT '',
                    created_at REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL,
                    FOREIGN KEY (session_id) REFERENCES sessions (id)
                )
                """
            )
            conn.commit()

    def create_session(self, title: str = "") -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "INSERT INTO sessions (title, created_at) VALUES (?, ?)",
                (title, time.time()),
            )
            conn.commit()
            return cur.lastrowid

    def add_message(self, session_id: int, role: str, content: str) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "INSERT INTO messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (session_id, role, content, time.time()),
            )
            conn.commit()
            return cur.lastrowid

    def get_messages(self, session_id: int) -> List[Dict[str, str]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    def list_sessions(self) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, title, created_at FROM sessions ORDER BY id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT id, title, created_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        return dict(row) if row else None


class PostgreSQLDatabase(BaseDatabase):
    """PostgreSQL 后端（兼容 psycopg 3 与 psycopg2）。"""

    def __init__(self, dsn: str):
        self.dsn = dsn
        self._psycopg = self._import_driver()
        self._init_tables()

    @staticmethod
    def _import_driver():
        try:
            import psycopg  # psycopg 3
        except ImportError:
            try:
                import psycopg2  # psycopg 2
            except ImportError:
                raise ImportError(
                    "使用 PostgreSQL 后端需要安装 psycopg："
                    "`pip install psycopg[binary]` 或 `pip install psycopg2-binary`"
                )
            else:
                return psycopg2
        else:
            return psycopg

    def _connect(self):
        return self._psycopg.connect(self.dsn)

    def _init_tables(self):
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        id SERIAL PRIMARY KEY,
                        title TEXT DEFAULT '',
                        created_at DOUBLE PRECISION
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS messages (
                        id SERIAL PRIMARY KEY,
                        session_id INTEGER NOT NULL REFERENCES sessions (id),
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at DOUBLE PRECISION
                    )
                    """
                )
            conn.commit()
        finally:
            conn.close()

    def create_session(self, title: str = "") -> int:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO sessions (title, created_at) VALUES (%s, %s) RETURNING id",
                    (title, time.time()),
                )
                session_id = cur.fetchone()[0]
            conn.commit()
            return session_id
        finally:
            conn.close()

    def add_message(self, session_id: int, role: str, content: str) -> int:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO messages (session_id, role, content, created_at) "
                    "VALUES (%s, %s, %s, %s) RETURNING id",
                    (session_id, role, content, time.time()),
                )
                message_id = cur.fetchone()[0]
            conn.commit()
            return message_id
        finally:
            conn.close()

    def get_messages(self, session_id: int) -> List[Dict[str, str]]:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT role, content FROM messages WHERE session_id = %s ORDER BY id",
                    (session_id,),
                )
                rows = cur.fetchall()
        finally:
            conn.close()
        return [{"role": r[0], "content": r[1]} for r in rows]

    def list_sessions(self) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, title, created_at FROM sessions ORDER BY id DESC"
                )
                rows = cur.fetchall()
        finally:
            conn.close()
        return [{"id": r[0], "title": r[1], "created_at": r[2]} for r in rows]

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, title, created_at FROM sessions WHERE id = %s",
                    (session_id,),
                )
                row = cur.fetchone()
        finally:
            conn.close()
        return {"id": row[0], "title": row[1], "created_at": row[2]} if row else None


def create_database(
    backend: str = "sqlite",
    db_path: str = "granat.db",
    db_url: str = "",
) -> BaseDatabase:
    """根据后端类型创建数据库实例。"""
    backend = (backend or "sqlite").lower()
    if backend == "postgresql":
        if not db_url:
            raise ValueError("使用 PostgreSQL 后端需要设置 GRANAT_DATABASE_URL")
        return PostgreSQLDatabase(db_url)
    if backend in ("sqlite", "sqlite3"):
        return SQLiteDatabase(db_path)
    raise ValueError(f"不支持的数据库后端: {backend}")
