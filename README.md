# Introduction to Clear Ledger - Personal Finance Coach

ClearLedger is a Python and Streamlit application for personal finance analysis. It is being designed to ingest transaction CSV files, normalize and analyze spending behavior, categorize transactions with LLM support, estimate when a spending limit may be hit with a regression model, and provide a grounded multi-turn finance coach chat experience. The current repository stage focuses on project scaffolding and documentation so implementation can proceed with a stable architecture and agreed guardrails.

# Project Structure

Current repository contents:

- `app.py`: root Streamlit entrypoint for the submission.
- `data/app.py`: working Streamlit dashboard and chat interface.
- `data/transactions.csv`: sample transaction dataset.
- `data/users.csv`: sample user profile dataset.
- `data/cards.csv`: sample card metadata dataset.
- `data/mcc_codes.json`: merchant category code lookup data.
- `src/clearledger_backend.py`: backend ingestion, validation, prediction, and recommendation logic.
- `tests/`: pytest coverage for ingestion validation and regression behavior.
- `PROJECT_SPEC.md`: product and engineering specification.
- `README.md`: repository onboarding guide.
- `requirements.txt`: pinned Python dependencies for implementation.

Target structure during implementation:

- `app/`: Streamlit application entrypoints and page orchestration.
- `src/`: ingestion, analytics, categorization, prediction, chat, and utility modules.
- `models/`: trained regression artifacts and metadata.
- `prompts/`: LLM prompt templates and versions.
- `tests/`: automated test coverage.
- `artifacts/`: processed outputs, reports, and caches.
- `config/`: app settings and taxonomy definitions.
- `docs/`: optional supplemental submission notes and screenshots.

# Execution steps (commands to build and run)

From the repository root:

1. Create a virtual environment:
   `python -m venv .venv`
2. Activate the virtual environment on PowerShell:
   `.venv\Scripts\Activate.ps1`
3. Install dependencies:
   `pip install -r requirements.txt`
4. Add Gemini credentials using Streamlit secrets:
   create `.streamlit/secrets.toml` with `GEMINI_API_KEY = "your_api_key_here"`
5. Optionally configure the model:
   add `GEMINI_MODEL_CHAT = "gemini-3.6-flash"` to `.streamlit/secrets.toml`
6. Launch the Streamlit app:
   `streamlit run app.py`
7. Run the unit tests:
   `pytest`

Notes:

- `app.py` is the submission entrypoint and delegates to the dashboard implementation in `data/app.py`.
- If you update `.streamlit/secrets.toml` while Streamlit is already running, restart the app so the new secret values load.

# Output files list

The implementation is expected to generate or maintain the following output classes over time:

- cleaned transaction datasets
- categorized transaction datasets
- user override records for corrected categories
- analytics summary tables
- regression feature tables
- saved model artifacts
- prompt and inference logs
- evaluation reports for categorization and prediction
- optional cached chat-context summaries
- submission PDFs for the dashboard and chat interface

Likely output locations:

- `artifacts/cleaned/`
- `artifacts/categorized/`
- `artifacts/features/`
- `artifacts/models/`
- `artifacts/evaluations/`
- `artifacts/logs/`
- `artifacts/reports/`

# Guardrails definition

The project will follow these guardrails:

- Do not treat LLM responses as a substitute for deterministic calculations when exact totals, aggregates, or dates can be computed directly.
- Do not allow the model to invent new spending categories outside the approved taxonomy.
- Do not present budget-limit predictions as guarantees; label them as estimates derived from historical patterns.
- Do not expose secrets such as API keys in source files, prompts, logs, or screenshots.
- Do not silently overwrite user category corrections; user overrides must take precedence over automated categorization.
- Do not rely on raw transaction text alone when structured signals such as MCC, merchant history, and user corrections are available.
- Do not claim tax, legal, investment, or credit advice capabilities beyond spending analysis and budgeting support.
- Do not generate production assumptions from placeholder files; validate actual repository state before implementation changes.
