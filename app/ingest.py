import csv
import io
import json
from datetime import datetime

STATUSES = {"open", "in_progress", "resolved"}
CHANNELS = {"email", "chat", "phone"}
REQUIRED_FIELDS = (
    "ticket_id",
    "customer_id",
    "customer_name",
    "created_at",
    "channel",
    "status",
    "subject",
    "description",
)


def parse_file(filename: str, content: bytes) -> list:
    """Turn an uploaded CSV or JSON file into raw rows, or raise ValueError."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("File must be UTF-8 encoded.")

    extension = filename.lower().rsplit(".", 1)[-1]
    if extension == "json":
        try:
            rows = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON: {exc}")
        if not isinstance(rows, list):
            raise ValueError("JSON file must contain a list of tickets.")
        return rows
    if extension == "csv":
        try:
            return list(csv.DictReader(io.StringIO(text)))
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV: {exc}")
    raise ValueError("Unsupported file type: upload a .csv or .json file.")


def validate_row(row) -> tuple[dict, list[str]]:
    """Return a cleaned ticket and the list of problems found with it."""
    if not isinstance(row, dict):
        return {}, ["row is not an object"]

    ticket = {
        field: "" if row.get(field) is None else str(row[field]).strip()
        for field in REQUIRED_FIELDS
    }
    errors = [f"missing {field}" for field in REQUIRED_FIELDS if not ticket[field]]

    if ticket["created_at"]:
        try:
            datetime.fromisoformat(ticket["created_at"])
        except ValueError:
            errors.append(f"invalid created_at '{ticket['created_at']}'")
    if ticket["status"] and ticket["status"] not in STATUSES:
        errors.append(f"invalid status '{ticket['status']}'")
    if ticket["channel"] and ticket["channel"] not in CHANNELS:
        errors.append(f"invalid channel '{ticket['channel']}'")
    return ticket, errors


def validate_rows(rows: list) -> tuple[list[dict], list[dict]]:
    """Split rows into valid tickets and rejections; row numbers start at 1."""
    accepted, rejected = [], []
    seen = set()
    for number, row in enumerate(rows, start=1):
        ticket, errors = validate_row(row)
        ticket_id = ticket.get("ticket_id")
        if ticket_id in seen:
            errors.append(f"duplicate ticket_id '{ticket_id}' in file")
        if errors:
            rejected.append(
                {"row": number, "ticket_id": ticket_id or None, "errors": errors}
            )
        else:
            seen.add(ticket_id)
            accepted.append(ticket)
    return accepted, rejected
