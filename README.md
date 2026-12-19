# HR and IT Support Tools

Two small internal services for an HR and IT help desk, kept in one repo because they share the same setup
and data folder:

- **Ticket triage service** (`app/main.py`): loads support tickets, sorts them by category and priority, and
  answers support agents' questions about them.
- **Employee assistant** (`app/assistant.py`): answers employees' HR and IT questions from policy documents
  and their own record, with citations, and opens a support request when it can't answer.

They run separately and don't depend on each other. Both work with no API key; Gemini is optional.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest                 # 106 tests; they never call Gemini or Langfuse
```

## Part 1: Ticket triage service (`app/main.py`)

Loads support tickets, sorts them by category and priority, and answers support agents' plain-English
questions about them.

### Run it

```bash
uvicorn app.main:app --reload
```

Interactive API docs are at http://127.0.0.1:8000/docs.

```bash
curl -F "file=@data/tickets.json" http://127.0.0.1:8000/tickets/upload
curl "http://127.0.0.1:8000/tickets?status=open&category=billing"
curl -X POST http://127.0.0.1:8000/tickets/TCK-2041/triage
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d "{\"question\": \"How many high-priority tickets are open?\"}"
```

### Optional: LLM triage

The service runs fully without a key. To let Gemini handle tickets the rules
can't settle, create a free key at https://aistudio.google.com/apikey and set it
before starting the server:

```bash
export GEMINI_API_KEY=your-key       # Windows PowerShell: $env:GEMINI_API_KEY = "your-key"
```

Set `GEMINI_MODEL` to use a different model (default: `gemini-2.5-flash`).

### API

| Endpoint | Purpose |
|---|---|
| `POST /tickets/upload` | Load a `.csv` or `.json` file; returns the loaded count and rejected rows |
| `GET /tickets?status=&customer_id=&category=` | List tickets; blank filters are ignored |
| `POST /tickets/{ticket_id}/triage` | Re-run triage and return `category`, `priority`, `reason`, `needs_review`, `source` (`rules` or `llm`) |
| `POST /ask` | Answer `{"question": "..."}` with `answer` and `ticket_ids` |

### Sample data

- `data/tickets.json`: 43 generated tickets, including vague descriptions, repeat
  customers and near-duplicates (for example TCK-2041 and TCK-2042).
- `data/tickets_with_errors.csv`: one good row and four bad ones, to show rejection.

### Design decisions

**Triage uses rules first and an LLM only for uncertain tickets.** Rules are free,
instant and deterministic, so the same ticket always gets the same result and the
`reason` shows exactly which keywords decided it. They miss paraphrases and
context, so tickets with no keyword match, or a tie between categories, get
`needs_review: true`. For those tickets only, the triage endpoint asks Gemini,
which keeps cost and free-tier usage low. It also means the service works fine with
no key at all.

**LLM answers are never trusted blindly.** The response is constrained to a schema
and validated again in code. If there's no key, the call fails, or the answer is
invalid, the rules result stands and the ticket stays flagged for a person. Ticket
text is sent as JSON data and the prompt says not to follow instructions in it,
which reduces prompt injection risk but doesn't eliminate it.

**Upload uses rules only.** The `category` filter and questions like "how many
high-priority tickets" both need triage results, so every ticket gets
them up front. Calling an LLM during a bulk upload would be slow and could hit
free-tier rate limits. Calling the triage endpoint saves any LLM result, and
re-uploading a ticket resets it to the rules result.

**`/ask` is a deterministic intent router, not an agent.** The questions it's for
are lookups, counts and aggregates, which SQL answers exactly. An LLM adds cost
and a risk of invented numbers, with little benefit for these questions.

**Honesty comes from refusing unknown words.** The router removes every word it
understands, such as filters, customer names and common words. If anything is
left, it says it can't answer instead of answering part of the question. For
example, "How many tickets were created in 2024?" is refused rather than
returning a total that ignores the date. Topic searches that match nothing say so.

**Rejected rows don't block good ones.** Upload reports each bad row with its
number and reasons, and loads the rest. Files that can't be parsed return `400`.
Re-uploading an existing `ticket_id` replaces that ticket.

**SQLite** needs no setup and keeps the data between restarts. Set `TICKETS_DB`
to change the file location.

### Known limitations

- Triage can't read negation or context: "No error, just slow" matches `error`, and
  "drop down menu" matches the high-priority keyword `down`.
- Customers saying "urgent" raises priority, so it can be overstated.
- `/ask` understands a fixed set of question shapes, so reasonable questions with
  unfamiliar wording are refused. It also needs a customer's full name or ID.
- "Open" means status `open` exactly and doesn't include `in_progress`.
- Topic search matches substrings and categories, so it isn't semantic.
- Near-duplicates are not detected or merged, so they count separately.
- There is no authentication, which any real deployment would need.

### With more time

1. Use the LLM to map unrecognized questions onto the existing database queries.
2. Flag near-duplicates using text similarity.
3. Measure triage accuracy against a hand-labeled set.
4. Let agents correct triage results and keep those corrections through re-uploads.

## Part 2: Employee assistant (`app/assistant.py`)

Answers employees' questions from the policy documents and their own record, and opens a support
request when it can't help.

### Run it

```bash
cp .env.example .env             # add keys if you want them; both are optional
uvicorn app.assistant:api --reload
```

Open http://127.0.0.1:8000 for the chat page, or http://127.0.0.1:8000/docs for the API.

```bash
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
     -H "X-Employee-Id: E101" -d "{\"message\": \"How many leave days do I have left?\"}"
```

- **No Gemini key:** runs in offline mode, using keyword search and fixed rules.
- **No Langfuse keys:** runs with tracing off.
- **Tuning search:** `python -m app.assistant "laptop replacement?" "parking rules?"` prints
  similarity scores. Use them to set `MIN_SIMILARITY`.

### API

| Endpoint | What it does |
|---|---|
| `POST /chat`, `POST /chat/stream` | Ask a question; the stream version sends progress first |
| `GET /requests?status=&team=&limit=20&offset=0` | Your support requests, filtered and paginated |
| `GET /requests/{id}` | One of your requests, e.g. `REQ-0001`; 404 if missing or not yours |
| `GET /policies` | Policy sections the assistant can cite |
| `POST /policies/upload` | Add or replace a `.md`/`.txt` policy (HR and IT admins only) |

```bash
curl -H "X-Employee-Id: E103" -F "file=@holiday_policy.md" http://127.0.0.1:8000/policies/upload
```

A policy needs a `# Title` line, an `Effective: YYYY-MM-DD` line, and `## Section`
headings; each section becomes a citable chunk.

`X-Employee-Id` stands in for single sign-on, and the policies and employee records in
`data/` are mock data. Replace both before using real employee information.
