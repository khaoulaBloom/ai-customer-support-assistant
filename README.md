# AI Customer Support Assistant

A Streamlit-based AI dashboard for customer-support ticket analysis with a custom component UI, local auth (sign up / login / logout), and ticket history.

The app lets users:
- Sign up and log in
- Analyze support messages with AI
- See category, summary, suggested reply, and similar tickets
- Track analyzed tickets in History
- Navigate across Home, Analyze, History, and Settings

---

## 1) Project Structure

```text
ai-customer-support-assistant/
├─ streamlit_dashboard_clone/
│  ├─ app.py                      # Main app (auth, state, component bridge, AI call)
│  ├─ component/index.html        # Custom frontend (all pages + interactions)
│  ├─ styles/*.css                # Split CSS files by section/page
│  ├─ assets/                     # Robot/avatar assets
│  └─ data/users.json             # Local user database (auto-created)
├─ src/
│  ├─ analyze_ticket.py           # Main AI pipeline entry
│  ├─ model.py                    # Classifier model definition
│  ├─ train_classifier.py         # Classifier training script
│  ├─ train_word2vec.py           # Word2Vec training script
│  ├─ summarizer.py               # Ticket summarization logic
│  ├─ response_generator.py       # Suggested reply logic helpers
│  ├─ similarity_search.py        # Similar ticket retrieval helpers
│  └─ ...
├─ data/
│  ├─ raw/twcs.csv
│  └─ processed/*.csv
├─ models/
│  ├─ ticket_classifier.pt
│  └─ word2vec.model
├─ notebooks/
└─ README.md
```

---

## 2) How It Works

### Auth flow
- App opens on auth screen (Login/Sign Up)
- Sign Up creates a local account in `streamlit_dashboard_clone/data/users.json`
- Login only succeeds if the email exists and password matches
- Logout resets auth state and returns to login

### Analyze flow
- User submits message from Analyze page
- Frontend sends event to Streamlit backend
- Backend calls:

```python
from src.analyze_ticket import analyze_ticket
result = analyze_ticket(message)
```

- Result updates UI cards:
  - `category`
  - `summary`
  - `suggested_reply`
  - `similar_tickets`
- A new row is added to History

### History flow
- History is backend-driven from analyzed tickets in session state
- Search, category filter, date filter, and CSV export work in UI

---

## 3) AI Pipeline (src/analyze_ticket.py)

`analyze_ticket(text)` runs:
1. `predict_category(text)`
2. `summarize_ticket(text)`
3. `generate_response(category)`
4. `find_similar_tickets(text, category, top_k=3)`

and returns:

```python
{
  "category": str,
  "summary": str,
  "suggested_reply": str,
  "similar_tickets": list[str]
}
```

---

## 4) Setup

## Prerequisites
- Python 3.11+
- `pip`

## Create environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Install dependencies

`requirements.txt` is currently empty, so install required libs directly:

```bash
pip install streamlit torch pandas numpy scikit-learn gensim
```

If your environment needs extra libs used by your scripts, install them as needed.

---

## 5) Run the App

From project root:

```bash
streamlit run streamlit_dashboard_clone/app.py
```

Open:

```text
http://localhost:8501
```

---

## 6) User Database

Accounts are stored locally in:

```text
streamlit_dashboard_clone/data/users.json
```

Format (example):

```json
[
  {
    "full_name": "Jane Doe",
    "email": "jane@example.com",
    "password_hash": "<sha256>",
    "created_at": "2026-03-15T16:00:00"
  }
]
```

Notes:
- Passwords are SHA-256 hashed (not plain text)
- This is local dev storage, not production auth

---

## 7) UI / Frontend Architecture

The UI is rendered through a Streamlit custom component:
- `streamlit_dashboard_clone/component/index.html`
- CSS is split across `streamlit_dashboard_clone/styles/*.css`

Communication model:
- Frontend emits actions with `setComponentValue(...)`
- Backend receives action in `app.py`, updates state, then `st.rerun()`

Supported actions include:
- `login`
- `signup`
- `logout`
- `switch_auth`
- `navigate`
- `analyze`

---

## 8) Main Pages

- **Auth**: Login and Sign Up
- **Home**: Welcome and quick access cards
- **Analyze Ticket**: Input + AI result cards
- **History**: Table, filters, export
- **Settings**: Settings UI and details panel

---

## 9) Training / Model Files

Pretrained model artifacts expected by analysis pipeline:
- `models/ticket_classifier.pt`
- `models/word2vec.model`

Dataset used by pipeline:
- `data/processed/clean_customer_messages.csv`

If missing, run training scripts in `src/` to regenerate artifacts.

---

## 10) Troubleshooting

### App opens but analyze returns nothing
- Confirm model/data files exist:
  - `models/ticket_classifier.pt`
  - `models/word2vec.model`
  - `data/processed/clean_customer_messages.csv`

### Login always fails
- Create account first via Sign Up
- Check `streamlit_dashboard_clone/data/users.json` exists and has user entry

### UI looks broken
- Hard refresh browser
- Restart Streamlit server
- Confirm CSS files exist in `streamlit_dashboard_clone/styles/`

### Port issue
Run on another port:

```bash
streamlit run streamlit_dashboard_clone/app.py --server.port 8502
```

---

## 11) Development Notes

- Keep frontend structure in `component/index.html`
- Keep style changes in dedicated CSS files
- Keep backend AI logic in `src/` and wiring in `streamlit_dashboard_clone/app.py`
- Avoid mixing fake demo data with backend result paths in production flow

---

## 12) Quick Start (TL;DR)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install streamlit torch pandas numpy scikit-learn gensim
streamlit run streamlit_dashboard_clone/app.py
```

Then:
1. Sign Up
2. Log In
3. Analyze a ticket
4. Check History

