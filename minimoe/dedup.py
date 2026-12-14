import sqlite3


class DedupStore:
    def __init__(self, path):
        self.conn = sqlite3.connect(path)

        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")

        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                digest BLOB PRIMARY KEY
            ) WITHOUT ROWID
        """)

        self.conn.commit()

    def add(self, digest):
        cursor = self.conn.execute(
            "INSERT OR IGNORE INTO documents VALUES (?)",
            (digest,)
        )
        return cursor.rowcount == 1

    def commit(self):
        self.conn.commit()

    def rollback(self):
        self.conn.rollback()

    def count(self):
        return self.conn.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

    def close(self):
        self.conn.close()
