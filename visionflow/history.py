"""Small SQLite index. Only generated run IDs are used for storage."""

import json
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

KEEP = 8


class History:
    def __init__(self, root: Path):
        self.root = root
        self.db = root / "visionflow.sqlite3"

    def execute(self, sql, *params):
        with closing(sqlite3.connect(self.db, timeout=1)) as db, db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(sql, params)]

    def setup(self):
        self.root.mkdir(exist_ok=True, parents=True)
        self.execute("""CREATE TABLE IF NOT EXISTS runs(
            id TEXT PRIMARY KEY, name TEXT, created TEXT, status TEXT,
            done INTEGER, total INTEGER, error TEXT, settings TEXT)""")
        for row in self.all():
            if row["status"] == "processing":
                self.finish(row["id"], "Processing interrupted. Upload the video again.")
                shutil.rmtree(self.root / row["id"], ignore_errors=True)

    def all(self):
        return self.execute("SELECT * FROM runs ORDER BY created DESC")

    def get(self, key):
        rows = self.execute("SELECT * FROM runs WHERE id=?", key)
        if not rows:
            return None
        row = rows[0]
        row["settings"] = json.loads(row["settings"])
        if row["status"] == "complete":
            row["metrics"] = json.loads((self.root / key / "metrics.json").read_text())
        return row

    def add(self, key, name, total, config):
        self.execute(
            "INSERT INTO runs VALUES(?,?,?,'processing',0,?,NULL,?)",
            key,
            name,
            datetime.now(UTC).isoformat(),
            total,
            config.model_dump_json(),
        )
        for row in self.all()[KEEP:]:
            self.remove(row["id"])

    def progress(self, key, done):
        self.execute("UPDATE runs SET done=? WHERE id=?", done, key)

    def finish(self, key, error=None):
        if error:
            self.execute("UPDATE runs SET status='failed',error=? WHERE id=?", error, key)
        else:
            self.execute("UPDATE runs SET status='complete',done=total WHERE id=?", key)

    def remove(self, key):
        self.execute("DELETE FROM runs WHERE id=?", key)
        shutil.rmtree(self.root / key, ignore_errors=True)
