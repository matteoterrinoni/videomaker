"""SQLite database for clip metadata."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ClipRecord:
    id: int | None = None
    source_file: str = ""
    proxy_file: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
    keyframe_path: str = ""
    # Offline metadata
    scene_score: float = 0.0
    avg_brightness: float = 0.0
    motion_score: float = 0.0
    # AI-enriched metadata
    description: str = ""
    tags: str = ""  # comma-separated
    subjects: str = ""
    action: str = ""
    emotion: str = ""
    location: str = ""
    lighting: str = ""
    energy: float = 0.0
    # Embedding reference
    has_embedding: bool = False


SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL,
    proxy_file TEXT DEFAULT '',
    start_time REAL NOT NULL,
    end_time REAL NOT NULL,
    duration REAL NOT NULL,
    keyframe_path TEXT DEFAULT '',
    scene_score REAL DEFAULT 0.0,
    avg_brightness REAL DEFAULT 0.0,
    motion_score REAL DEFAULT 0.0,
    description TEXT DEFAULT '',
    tags TEXT DEFAULT '',
    subjects TEXT DEFAULT '',
    action TEXT DEFAULT '',
    emotion TEXT DEFAULT '',
    location TEXT DEFAULT '',
    lighting TEXT DEFAULT '',
    energy REAL DEFAULT 0.0,
    has_embedding INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_clips_source ON clips(source_file);
CREATE INDEX IF NOT EXISTS idx_clips_tags ON clips(tags);
"""


class ClipDatabase:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def insert_clip(self, clip: ClipRecord) -> int:
        cursor = self.conn.execute(
            """INSERT INTO clips (
                source_file, proxy_file, start_time, end_time, duration,
                keyframe_path, scene_score, avg_brightness, motion_score,
                description, tags, subjects, action, emotion, location,
                lighting, energy, has_embedding
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                clip.source_file, clip.proxy_file, clip.start_time, clip.end_time,
                clip.duration, clip.keyframe_path, clip.scene_score,
                clip.avg_brightness, clip.motion_score, clip.description,
                clip.tags, clip.subjects, clip.action, clip.emotion,
                clip.location, clip.lighting, clip.energy, int(clip.has_embedding),
            ),
        )
        self.conn.commit()
        return cursor.lastrowid

    def update_clip(self, clip_id: int, **kwargs) -> None:
        sets = ", ".join(f"{k} = ?" for k in kwargs)
        values = list(kwargs.values()) + [clip_id]
        self.conn.execute(f"UPDATE clips SET {sets} WHERE id = ?", values)
        self.conn.commit()

    def get_clip(self, clip_id: int) -> ClipRecord | None:
        row = self.conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_clip(row)

    def get_all_clips(self) -> list[ClipRecord]:
        rows = self.conn.execute("SELECT * FROM clips ORDER BY source_file, start_time").fetchall()
        return [self._row_to_clip(r) for r in rows]

    def search_by_tags(self, tags: list[str]) -> list[ClipRecord]:
        conditions = " OR ".join(["tags LIKE ?" for _ in tags])
        params = [f"%{tag}%" for tag in tags]
        rows = self.conn.execute(
            f"SELECT * FROM clips WHERE {conditions}", params
        ).fetchall()
        return [self._row_to_clip(r) for r in rows]

    def get_clips_without_enrichment(self) -> list[ClipRecord]:
        rows = self.conn.execute(
            "SELECT * FROM clips WHERE description = '' ORDER BY source_file, start_time"
        ).fetchall()
        return [self._row_to_clip(r) for r in rows]

    def _row_to_clip(self, row: sqlite3.Row) -> ClipRecord:
        return ClipRecord(**{k: row[k] for k in row.keys()})

    def close(self) -> None:
        self.conn.close()
