"""Durable tournament checkpoints for independently progressing tuning ranks."""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock

_REQUIRED_TABLES = frozenset(
    {"races_v1", "discoveries_v1", "ledger_v1", "warm_declarations_v1"}
)
_WAL_JOURNAL_SIZE_LIMIT_BYTES = 64 << 20
_DEFAULT_LEDGER_MAX_PER_KEY = 0


@dataclass
class RaceCheckpoint:
    measurements: dict[int, float]
    champion: int
    survivors: frozenset[int] | None = None


class RaceCache:
    """Commit one rank's completed batches without a tuning collective."""

    def __init__(
        self,
        path: str | Path,
        *,
        ledger_max_per_key: int = _DEFAULT_LEDGER_MAX_PER_KEY,
    ):
        if type(ledger_max_per_key) is not int or ledger_max_per_key < 0:
            raise ValueError("ledger_max_per_key must be a nonnegative integer")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ledger_max_per_key = ledger_max_per_key
        self._wrote = False
        existed = self.path.is_file() and self.path.stat().st_size > 0
        self.connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            self.connection.execute("PRAGMA busy_timeout=30000")
            self.connection.execute("PRAGMA wal_autocheckpoint=1000")
            self.connection.execute(
                f"PRAGMA journal_size_limit={_WAL_JOURNAL_SIZE_LIMIT_BYTES}"
            )
            self.connection.execute("PRAGMA temp_store=MEMORY")
            self.connection.execute("PRAGMA cache_size=-16384")
            if existed and self._schema_ready():
                wal_mode = True
            else:
                # Serialize WAL/schema initialization across simultaneous rank startups.
                with FileLock(str(self.path) + ".lock", timeout=30):
                    mode_row = self.connection.execute(
                        "PRAGMA journal_mode=WAL"
                    ).fetchone()
                    wal_mode = (
                        mode_row is not None and str(mode_row[0]).lower() == "wal"
                    )
                    self.connection.execute(
                        "CREATE TABLE IF NOT EXISTS races_v1 ("
                        "key TEXT PRIMARY KEY, measured_count INTEGER NOT NULL, "
                        "payload TEXT NOT NULL)"
                    )
                    self.connection.execute(
                        "CREATE TABLE IF NOT EXISTS discoveries_v1 ("
                        "key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
                    )
                    self.connection.execute(
                        "CREATE TABLE IF NOT EXISTS warm_declarations_v1 ("
                        "key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
                    )
                    self.connection.execute(
                        "CREATE TABLE IF NOT EXISTS ledger_v1 ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, "
                        "shard_index INTEGER NOT NULL, shard_count INTEGER NOT NULL, "
                        "session TEXT NOT NULL, wall_time REAL NOT NULL, "
                        "payload TEXT NOT NULL)"
                    )
                    self.connection.execute(
                        "CREATE INDEX IF NOT EXISTS ledger_v1_key ON ledger_v1 (key)"
                    )
            if wal_mode:
                self.connection.execute("PRAGMA synchronous=NORMAL")
        except BaseException:
            self.connection.close()
            raise

    def _schema_ready(self) -> bool:
        try:
            mode_row = self.connection.execute("PRAGMA journal_mode").fetchone()
            if mode_row is None or str(mode_row[0]).lower() != "wal":
                return False
            rows = self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name IN ('races_v1', 'discoveries_v1', 'ledger_v1', 'warm_declarations_v1')"
            ).fetchall()
            if not ({row[0] for row in rows} >= _REQUIRED_TABLES):
                return False
            index_row = self.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='index' "
                "AND name = 'ledger_v1_key'"
            ).fetchone()
            return index_row is not None
        except sqlite3.Error:
            return False

    def load(self, key: str) -> RaceCheckpoint | None:
        row = self.connection.execute(
            "SELECT payload FROM races_v1 WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        payload = json.loads(row[0])
        survivors = payload.get("survivors")
        return RaceCheckpoint(
            dict(payload["measurements"]),
            payload["champion"],
            None if survivors is None else frozenset(survivors),
        )

    def save(self, key: str, checkpoint: RaceCheckpoint):
        record = {
            "measurements": sorted(checkpoint.measurements.items()),
            "champion": checkpoint.champion,
        }
        if checkpoint.survivors is not None:
            record["survivors"] = sorted(checkpoint.survivors)
        payload = json.dumps(
            record,
            separators=(",", ":"),
            allow_nan=False,
        )
        # Concurrent identical exports may have different progress. A slower writer
        # must not replace a checkpoint containing more completed candidates.
        self.connection.execute(
            "INSERT INTO races_v1 (key, measured_count, payload) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET "
            "measured_count=excluded.measured_count, payload=excluded.payload "
            "WHERE excluded.measured_count >= races_v1.measured_count",
            (key, len(checkpoint.measurements), payload),
        )
        self._wrote = True

    def delete(self, key: str):
        self.connection.execute("DELETE FROM races_v1 WHERE key = ?", (key,))
        self._wrote = True

    def discovery_lock(self, key: str):
        directory = self.path.with_suffix(".discovery-locks")
        directory.mkdir(exist_ok=True)
        return FileLock(directory / (key + ".lock"))

    def load_discovery(self, key: str):
        row = self.connection.execute(
            "SELECT payload FROM discoveries_v1 WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else json.loads(row[0])

    def save_discovery(self, key: str, record):
        self.connection.execute(
            "INSERT INTO discoveries_v1 (key, payload) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET payload=excluded.payload",
            (key, json.dumps(record, separators=(",", ":"), allow_nan=False)),
        )
        self._wrote = True

    def load_warm_declaration(self, key: str):
        row = self.connection.execute(
            "SELECT payload FROM warm_declarations_v1 WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else json.loads(row[0])

    def save_warm_declaration(self, key: str, record):
        self.connection.execute(
            "INSERT INTO warm_declarations_v1 (key, payload) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET payload=excluded.payload",
            (key, json.dumps(record, separators=(",", ":"), allow_nan=False)),
        )
        self._wrote = True

    def append_ledger(self, key, *, shard_index, shard_count, session, record):
        """Append one completed race record; append-only unless ledger_max_per_key > 0."""
        payload = json.dumps(record, separators=(",", ":"), allow_nan=False)
        shard_index = int(shard_index)
        self.connection.execute(
            "INSERT INTO ledger_v1 "
            "(key, shard_index, shard_count, session, wall_time, payload) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (key, shard_index, int(shard_count), session, time.time(), payload),
        )
        if self._ledger_max_per_key > 0:
            self.connection.execute(
                "DELETE FROM ledger_v1 WHERE key = ? AND shard_index = ? "
                "AND id NOT IN ("
                "SELECT id FROM ledger_v1 WHERE key = ? AND shard_index = ? "
                "ORDER BY id DESC LIMIT ?"
                ")",
                (key, shard_index, key, shard_index, self._ledger_max_per_key),
            )
        self._wrote = True

    def ledger_records(self, key=None):
        """Return appended race records in insertion order."""
        query = (
            "SELECT id, key, shard_index, shard_count, session, wall_time, payload "
            "FROM ledger_v1"
        )
        parameters = ()
        if key is not None:
            query += " WHERE key = ?"
            parameters = (key,)
        rows = self.connection.execute(query + " ORDER BY id", parameters).fetchall()
        return [
            {
                "id": row[0],
                "key": row[1],
                "shard_index": row[2],
                "shard_count": row[3],
                "session": row[4],
                "wall_time": row[5],
                "record": json.loads(row[6]),
            }
            for row in rows
        ]

    def checkpoint(self, mode: str = "PASSIVE"):
        """Run a WAL checkpoint without blocking concurrent readers."""
        if mode not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
            raise ValueError(f"unsupported WAL checkpoint mode: {mode!r}")
        return self.connection.execute(f"PRAGMA wal_checkpoint({mode})").fetchone()

    def close(self):
        try:
            if self._wrote:
                try:
                    self.connection.execute("PRAGMA wal_checkpoint(PASSIVE)")
                except sqlite3.Error:
                    pass
        finally:
            self.connection.close()
