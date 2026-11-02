from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.triage import triage

DATA = Path(__file__).parent.parent / "data"
client = TestClient(app)


def upload(path: Path):
    with path.open("rb") as file:
        return client.post("/tickets/upload", files={"file": (path.name, file)})


def ask(question: str) -> dict:
    return client.post("/ask", json={"question": question}).json()


@pytest.fixture(autouse=True)
def seeded_db(tmp_path, monkeypatch):
    monkeypatch.setenv("TICKETS_DB", str(tmp_path / "test.db"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert upload(DATA / "tickets.json").status_code == 200


def test_upload_loads_every_sample_ticket():
    assert upload(DATA / "tickets.json").json() == {"loaded": 43, "rejected": []}


def test_upload_rejects_bad_rows_and_keeps_good_ones():
    body = upload(DATA / "tickets_with_errors.csv").json()
    assert body["loaded"] == 1
    assert [row["row"] for row in body["rejected"]] == [2, 3, 4, 5]
    assert body["rejected"][0]["errors"] == ["missing ticket_id"]
    assert "invalid created_at" in body["rejected"][1]["errors"][0]
    assert "invalid status" in body["rejected"][2]["errors"][0]
    assert "duplicate ticket_id" in body["rejected"][3]["errors"][0]


@pytest.mark.parametrize(
    "filename, content",
    [("tickets.json", b"{not json"), ("tickets.json", b"{}"), ("tickets.txt", b"hi")],
)
def test_upload_rejects_unusable_files(filename, content):
    response = client.post("/tickets/upload", files={"file": (filename, content)})
    assert response.status_code == 400


def test_filters_combine():
    tickets = client.get(
        "/tickets", params={"status": "open", "customer_id": "CUST-118"}
    ).json()
    assert tickets
    assert all(
        t["status"] == "open" and t["customer_id"] == "CUST-118" for t in tickets
    )


def test_blank_filters_are_ignored():
    assert len(client.get("/tickets?status=&customer_id=&category=").json()) == 43


def test_category_filter_works_after_upload():
    tickets = client.get("/tickets", params={"category": "login/access"}).json()
    assert "TCK-2041" in [t["ticket_id"] for t in tickets]


def test_invalid_filter_is_an_error():
    assert client.get("/tickets", params={"status": "nope"}).status_code == 400


def test_triage_endpoint():
    body = client.post("/tickets/TCK-2041/triage").json()
    assert body["category"] == "login/access"
    assert body["priority"] == "medium"
    assert "password" in body["reason"]


def test_triage_unknown_ticket_is_404():
    assert client.post("/tickets/TCK-0000/triage").status_code == 404


@pytest.mark.parametrize(
    "subject, description, category, priority",
    [
        ("Charged twice", "Please refund us", "billing", "high"),
        ("Site down", "error on every page", "bug", "high"),
        ("Please add exports", "Would be nice", "feature request", "low"),
        ("Login error", "not urgent", "login/access", "low"),
        ("Hello", "Any update?", "other", "medium"),
        ("Button label typo", "Cosmetic issue", "bug", "low"),
        ("Lost data after sync", "Records have disappeared", "bug", "high"),
        (
            "Typo on the pricing page",
            "'subscription' is misspelled",
            "bug",
            "low",
        ),
    ],
)
def test_triage_rules(subject, description, category, priority):
    result = triage(subject, description)
    assert (result["category"], result["priority"]) == (category, priority)


def test_vague_ticket_needs_review():
    assert triage("Hello", "Any update?")["needs_review"] is True


def test_ask_count():
    body = ask("How many high-priority tickets are open?")
    expected = client.get("/tickets", params={"status": "open"}).json()
    expected = [t["ticket_id"] for t in expected if t["priority"] == "high"]
    assert body["ticket_ids"] == expected
    assert body["answer"].startswith(f"There are {len(expected)} ")


def test_ask_ticket_lookup():
    body = ask("What is TCK-2041 about?")
    assert body["ticket_ids"] == ["TCK-2041"]
    assert "Cannot log in after password reset" in body["answer"]


def test_ask_top_customer():
    body = ask("Which customer has the most open tickets?")
    assert body["answer"].startswith("Northwind Traders has the most open tickets")
    assert "TCK-2041" in body["ticket_ids"]


def test_ask_topic_search_includes_rephrased_tickets():
    body = ask("Are there tickets about login problems?")
    assert {"TCK-2041", "TCK-2026"} <= set(body["ticket_ids"])


def test_ask_missing_ticket():
    body = ask("What is TCK-9999 about?")
    assert body["ticket_ids"] == []
    assert "couldn't find" in body["answer"]


def test_ask_topic_with_no_matches():
    body = ask("Are there tickets about kubernetes?")
    assert body["ticket_ids"] == []
    assert body["answer"].startswith("No,")


@pytest.mark.parametrize(
    "question",
    [
        "What is the refund policy?",
        "Who is assigned to TCK-2041?",
        "How many customers have open tickets?",
        "How many tickets were created in 2024?",
        "How many tickets are not open?",
        "Which customer has the fewest open tickets?",
        "Which customer is angriest about their tickets?",
        "How many tickets does Acme have?",
        "",
    ],
)
def test_ask_refuses_what_the_data_cannot_answer(question):
    body = ask(question)
    assert body["ticket_ids"] == []
    assert "can't answer" in body["answer"]


def test_ask_with_no_data(tmp_path, monkeypatch):
    monkeypatch.setenv("TICKETS_DB", str(tmp_path / "empty.db"))
    body = ask("How many tickets are open?")
    assert "No tickets have been loaded" in body["answer"]
