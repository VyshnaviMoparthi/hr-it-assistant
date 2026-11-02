from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.ask import answer_question
from app.db import connect, find_tickets, get_ticket, save_ticket, save_triage
from app.ingest import STATUSES, parse_file, validate_rows
from app.llm import triage_with_llm
from app.triage import CATEGORIES, triage

app = FastAPI(title="Support Ticket Service")


class Question(BaseModel):
    question: str


@app.post("/tickets/upload")
async def upload_tickets(file: UploadFile = File(...)):
    try:
        rows = parse_file(file.filename or "", await file.read())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    accepted, rejected = validate_rows(rows)
    conn = connect()
    with conn:
        for ticket in accepted:
            result = triage(ticket["subject"], ticket["description"])
            save_ticket(conn, {**ticket, **result})
    conn.close()
    return {"loaded": len(accepted), "rejected": rejected}


@app.get("/tickets")
def list_tickets(status: str = "", customer_id: str = "", category: str = ""):
    if status and status not in STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status. Use one of: {', '.join(sorted(STATUSES))}.",
        )
    if category and category not in CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category. Use one of: {', '.join(CATEGORIES)}.",
        )
    conn = connect()
    tickets = find_tickets(
        conn, status=status, customer_id=customer_id, category=category
    )
    conn.close()
    return tickets


@app.post("/tickets/{ticket_id}/triage")
def triage_ticket(ticket_id: str):
    conn = connect()
    ticket = get_ticket(conn, ticket_id)
    if not ticket:
        conn.close()
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found.")

    result = triage_with_llm(ticket["subject"], ticket["description"])
    with conn:
        save_triage(conn, ticket_id, result)
    conn.close()
    return {"ticket_id": ticket_id, **result}


@app.post("/ask")
def ask(body: Question):
    conn = connect()
    answer = answer_question(conn, body.question)
    conn.close()
    return answer
