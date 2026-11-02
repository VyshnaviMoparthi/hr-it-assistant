import os
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id     TEXT PRIMARY KEY,
    customer_id   TEXT NOT NULL,
    customer_name TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    channel       TEXT NOT NULL,
    status        TEXT NOT NULL,
    subject       TEXT NOT NULL,
    description   TEXT NOT NULL,
    category      TEXT,
    priority      TEXT,
    reason        TEXT,
    needs_review  INTEGER NOT NULL DEFAULT 0
)
"""


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(os.environ.get("TICKETS_DB", "tickets.db"))
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def row_to_dict(row: sqlite3.Row) -> dict:
    ticket = dict(row)
    ticket["needs_review"] = bool(ticket["needs_review"])
    return ticket


def save_ticket(conn: sqlite3.Connection, ticket: dict) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO tickets
        VALUES (:ticket_id, :customer_id, :customer_name, :created_at, :channel,
                :status, :subject, :description, :category, :priority, :reason,
                :needs_review)
        """,
        ticket,
    )


def save_triage(conn: sqlite3.Connection, ticket_id: str, result: dict) -> None:
    conn.execute(
        """
        UPDATE tickets
        SET category = :category, priority = :priority, reason = :reason,
            needs_review = :needs_review
        WHERE ticket_id = :ticket_id
        """,
        {**result, "ticket_id": ticket_id},
    )


def get_ticket(conn: sqlite3.Connection, ticket_id: str) -> dict | None:
    row = conn.execute(
        "SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)
    ).fetchone()
    return row_to_dict(row) if row else None


def find_tickets(
    conn: sqlite3.Connection,
    status: str | None = None,
    customer_id: str | None = None,
    category: str | None = None,
    priority: str | None = None,
    terms: list[tuple[str, str | None]] | None = None,
) -> list[dict]:
    """Return tickets matching every filter, oldest first.

    Each entry in `terms` is (text, category): a ticket matches it if the text
    appears in its subject or description, or if it is in that category.
    """
    where, params = [], []
    for column, value in [
        ("status", status),
        ("customer_id", customer_id),
        ("category", category),
        ("priority", priority),
    ]:
        if value:
            where.append(f"{column} = ?")
            params.append(value)
    for text, term_category in terms or []:
        where.append("(lower(subject || ' ' || description) LIKE ? OR category IS ?)")
        params += [f"%{text}%", term_category]

    sql = "SELECT * FROM tickets"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at, ticket_id"
    return [row_to_dict(row) for row in conn.execute(sql, params)]


def list_customers(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    rows = conn.execute("SELECT DISTINCT customer_id, customer_name FROM tickets")
    return [(row["customer_id"], row["customer_name"]) for row in rows]
