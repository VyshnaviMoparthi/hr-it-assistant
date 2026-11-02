import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field

from app.db import find_tickets, get_ticket, list_customers

CANNOT_ANSWER = (
    "I can't answer that from the ticket data, so I won't guess. I can look up a "
    "ticket by ID, count tickets, find tickets about a topic, or tell you which "
    "customer has the most tickets, using status, priority, category and customer."
)

# Words that carry no meaning of their own. Any other word left in a question
# means we didn't understand all of it, and answering could be wrong.
IGNORED_WORDS = set(
    """
    a all an and any are at by can count did do does find for from get give has
    have how i in is it list many me number of on our please priority show tell
    the there ticket tickets to total us was we were what which with you
    """.split()
)
TICKET_WORDS = IGNORED_WORDS | {
    "about", "category", "describe", "details", "explain", "status", "summarize",
    "summary",
}
TOPIC_FILLER = IGNORED_WORDS | {
    "bugs", "complaint", "complaints", "error", "errors", "failure", "failures",
    "issue", "issues", "problem", "problems", "trouble", "troubles",
}

CATEGORY_WORDS = {
    "billing": "billing",
    "login": "login/access",
    "logins": "login/access",
    "signin": "login/access",
    "access": "login/access",
    "bug": "bug",
    "bugs": "bug",
    "feature": "feature request",
    "features": "feature request",
}

TICKET_ID_RE = re.compile(r"\btck-\d+\b")
TOPIC_RE = re.compile(
    r"\b(?:about|regarding|related to|mentioning|mention|mentions|concerning|involving)\b(.*)"
)
PRIORITY_RE = re.compile(r"\b(high|medium|low|urgent)(?:[- ]priority)?\b")
STATUS_RE = re.compile(r"\b(open|in[ _-]progress|resolved|closed)\b")
CATEGORY_RE = re.compile(
    r"\b(billing|login/access|login|access|bugs?|feature requests?)\b"
)


@dataclass
class Filters:
    status: str | None = None
    priority: str | None = None
    category: str | None = None
    customer_id: str | None = None
    customer_name: str | None = None
    terms: list[tuple[str, str | None]] = field(default_factory=list)
    topic: str = ""


def words_in(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text)


def take(pattern: re.Pattern, text: str) -> tuple[str | None, str]:
    """Remove the first match from text and return its first group."""
    match = pattern.search(text)
    if not match:
        return None, text
    return match.group(1), text[: match.start()] + " " + text[match.end() :]


def parse_filters(question: str, customers: list) -> tuple[Filters, list[str]]:
    """Pull filters out of a question and return them with any unknown words."""
    filters = Filters()
    text = question.lower()
    unknown = []

    for customer_id, customer_name in customers:
        for needle in (customer_id.lower(), customer_name.lower()):
            pattern = rf"\b{re.escape(needle)}\b"
            if re.search(pattern, text):
                filters.customer_id = customer_id
                filters.customer_name = customer_name
                text = re.sub(pattern, " ", text)

    topic_match = TOPIC_RE.search(text)
    if topic_match:
        topic, *rest = re.split(r"\b(?:that|which)\b", topic_match.group(1), maxsplit=1)
        text = text[: topic_match.start()] + " " + " ".join(rest)
        for word in words_in(topic):
            if word not in TOPIC_FILLER:
                stem = word[:-1] if len(word) > 3 and word.endswith("s") else word
                filters.terms.append((stem, CATEGORY_WORDS.get(word)))
        filters.topic = " ".join(term for term, _ in filters.terms)
        if not filters.terms:
            unknown.append(topic.strip())

    priority, text = take(PRIORITY_RE, text)
    if priority:
        filters.priority = "high" if priority == "urgent" else priority

    status, text = take(STATUS_RE, text)
    if status:
        status = re.sub(r"[ -]", "_", status)
        filters.status = "resolved" if status == "closed" else status

    category, text = take(CATEGORY_RE, text)
    if category:
        filters.category = (
            category
            if category == "login/access"
            else CATEGORY_WORDS[words_in(category)[0]]
        )

    unknown += [word for word in words_in(text) if word not in IGNORED_WORDS]
    return filters, unknown


def matching_tickets(conn: sqlite3.Connection, filters: Filters) -> list[dict]:
    return find_tickets(
        conn,
        status=filters.status,
        customer_id=filters.customer_id,
        category=filters.category,
        priority=filters.priority,
        terms=filters.terms,
    )


def describe(filters: Filters) -> str:
    """Render filters as a phrase, e.g. 'open high-priority billing tickets'."""
    parts = []
    if filters.status:
        parts.append(filters.status.replace("_", " "))
    if filters.priority:
        parts.append(f"{filters.priority}-priority")
    if filters.category:
        parts.append(filters.category)
    parts.append("tickets")
    if filters.topic:
        parts.append(f"about '{filters.topic}'")
    if filters.customer_name:
        parts.append(f"for {filters.customer_name}")
    return " ".join(parts)


def result(answer: str, ticket_ids: list[str] | None = None) -> dict:
    return {"answer": answer, "ticket_ids": ticket_ids or []}


def ids_of(tickets: list[dict]) -> list[str]:
    return [ticket["ticket_id"] for ticket in tickets]


def answer_ticket_lookup(conn: sqlite3.Connection, text: str, ids: list[str]) -> dict:
    remainder = words_in(TICKET_ID_RE.sub(" ", text))
    if any(word not in TICKET_WORDS for word in remainder):
        return result(CANNOT_ANSWER)

    lines, found = [], []
    for ticket_id in ids:
        ticket = get_ticket(conn, ticket_id)
        if not ticket:
            lines.append(f"I couldn't find a ticket with ID {ticket_id}.")
            continue
        found.append(ticket_id)
        lines.append(
            f"{ticket_id} is a {ticket['priority']}-priority {ticket['category']} "
            f"ticket from {ticket['customer_name']}, received by {ticket['channel']} "
            f"(status: {ticket['status'].replace('_', ' ')}). "
            f"Subject: {ticket['subject']}. Details: {ticket['description']}"
        )
    return result("\n".join(lines), found)


def answer_top_customer(conn: sqlite3.Connection, filters: Filters) -> dict:
    tickets = matching_tickets(conn, filters)
    label = describe(filters)
    if not tickets:
        return result(f"There are no {label}, so no customer leads.")

    counts = Counter(ticket["customer_id"] for ticket in tickets)
    top_count = max(counts.values())
    leaders = {cid for cid, count in counts.items() if count == top_count}
    names = sorted({t["customer_name"] for t in tickets if t["customer_id"] in leaders})
    used = [ticket for ticket in tickets if ticket["customer_id"] in leaders]
    verb = "has" if len(names) == 1 else "tie with"
    return result(f"{' and '.join(names)} {verb} the most {label}: {top_count}.", ids_of(used))


def answer_count(conn: sqlite3.Connection, filters: Filters) -> dict:
    tickets = matching_tickets(conn, filters)
    return result(f"There are {len(tickets)} {describe(filters)}.", ids_of(tickets))


def answer_list(conn: sqlite3.Connection, filters: Filters) -> dict:
    tickets = matching_tickets(conn, filters)
    if not tickets:
        return result(f"No, I found no {describe(filters)}.")
    lines = [f"{t['ticket_id']}: {t['subject']} ({t['status']})" for t in tickets]
    return result(
        f"I found {len(tickets)} {describe(filters)}:\n" + "\n".join(lines),
        ids_of(tickets),
    )


def answer_question(conn: sqlite3.Connection, question: str) -> dict:
    if not find_tickets(conn):
        return result("No tickets have been loaded yet, so I can't answer that.")

    text = question.lower()
    ticket_ids = list(dict.fromkeys(TICKET_ID_RE.findall(text)))
    if ticket_ids:
        return answer_ticket_lookup(conn, text, [tid.upper() for tid in ticket_ids])

    filters, unknown = parse_filters(question, list_customers(conn))
    mentions_tickets = "ticket" in text

    if mentions_tickets and re.search(r"\bcustomers?\b", text) and "most" in unknown:
        if not set(unknown) - {"most", "customer", "customers"}:
            return answer_top_customer(conn, filters)
    if unknown or not mentions_tickets:
        return result(CANNOT_ANSWER)
    if re.search(r"\b(how many|number of|count|total)\b", text):
        return answer_count(conn, filters)
    if re.search(r"\b(are there|any|show|list|find|which|what)\b", text):
        return answer_list(conn, filters)
    return result(CANNOT_ANSWER)
