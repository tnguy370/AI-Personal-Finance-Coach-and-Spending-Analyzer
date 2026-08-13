# Introduction to Personal Finance Coach & Spending Analyzer

ClearLedger Personal Finance Coach & Spending Analyzer is a Python and Streamlit application that helps an individual upload transaction data, normalize and analyze spending behavior, categorize purchases with a large language model, forecast when a spending cap may be reached, and interact with the system through a grounded multi-turn chat experience. The product is designed as a decision-support tool rather than an autonomous financial planner. The initial release will focus on CSV-based ingestion, transparent analytics, explainable AI assistance, and a workflow that keeps human review in the loop for ambiguous categorization results.

The primary product goals are to reduce manual spending review, surface budget risks early, explain where money is going, and make financial data easier to explore conversationally. The application will be optimized for a single-user workflow, local-first development, and iterative extension as new ingestion sources, models, and coaching behaviors are added.

# Problem Statement

Individuals often have transaction exports from banks or card providers, but those files are inconsistent, noisy, and hard to turn into useful insight. Manual categorization takes time, spending patterns are difficult to summarize across merchants and periods, and most basic dashboards stop at retrospective charts instead of offering forward-looking budget guidance.

ClearLedger addresses these pain points by solving four related problems:

- Convert inconsistent CSV exports into one normalized transaction dataset.
- Categorize spending with a hybrid approach that combines deterministic rules, merchant memory, and LLM-based fallback logic.
- Predict the number of days remaining before a user-defined spending limit is likely to be reached.
- Provide a grounded, multi-turn conversational interface that can answer follow-up questions using the uploaded data and previously established chat context.

The system must prioritize trust, explainability, and reproducibility. Numeric outputs must come from deterministic computations or versioned model predictions, while the LLM should be used for categorization and user-facing explanations rather than hidden arithmetic or unsupported claims.

# Architecture Overview

The application will be organized into five cooperating layers:

- Presentation layer: Streamlit pages and components for upload, review, dashboards, budget setup, and chat.
- Orchestration layer: session state, workflow routing, user actions, caching, and error handling.
- Data layer: CSV ingestion, schema mapping, validation, normalization, enrichment, and persistence.
- Intelligence layer: rule-based categorization, LLM categorization fallback, regression prediction, and grounded chat response generation.
- Observability layer: logs, model metadata, prompt traces, import warnings, and evaluation artifacts.

Primary execution flow:

1. User uploads one or more CSV files.
2. The ingestion pipeline validates structure, maps source columns to the canonical schema, and normalizes types.
3. Transaction enrichment standardizes merchant text, joins MCC descriptions where available, and flags anomalies.
4. The categorization service applies rules first and sends only unresolved rows to the LLM.
5. The analytics engine computes category, merchant, time-series, and budget metrics.
6. The prediction service builds features and estimates days until a selected limit is hit.
7. The chat layer retrieves relevant structured metrics plus recent conversation context and asks the LLM to generate a grounded response.

Architectural principles:

- Deterministic calculations before generative explanation.
- Human review path for low-confidence AI decisions.
- Clear separation between raw data, cleaned data, derived features, and model outputs.
- Minimal hidden state; user-visible assumptions wherever feasible.
- Local development ergonomics with future deployability in mind.

# Folder Structure

The target repository structure for the first implementation phase is:

- `data/`: raw input assets and exploratory datasets. Existing sample files remain here.
- `app/`: future application package for Streamlit entrypoints and page-level orchestration.
- `src/`: reusable business logic modules, including ingestion, normalization, analytics, categorization, prediction, chat orchestration, and utilities.
- `models/`: serialized regression artifacts, feature metadata, and version manifests.
- `prompts/`: versioned prompt templates for categorization, grounded explanation, and multi-turn chat.
- `tests/`: unit and integration tests for ingestion, analytics, prediction, and chat grounding.
- `artifacts/`: generated outputs such as cleaned datasets, logs, evaluation reports, and cached model inputs.
- `config/`: taxonomy definitions, default settings, and environment-aware configuration templates.
- `docs/`: optional future design notes, screenshots, and decision records if documentation grows beyond root-level files.

Near-term root files:

- `PROJECT_SPEC.md`: implementation contract and build blueprint.
- `README.md`: onboarding and execution guide.
- `requirements.txt`: pinned Python dependencies.
- `.env.example`: future configuration template for secrets and runtime flags.

# Dataset Specification

The initial dataset inventory in the repository is:

- `data/transactions.csv`: transaction-level records including identifiers, timestamps, amount strings, merchant location, MCC code, and transaction channel metadata.
- `data/users.csv`: user demographic and financial-profile attributes including income, debt, credit score, card counts, and discretionary spending limits.
- `data/cards.csv`: card-level metadata linked to users, including brand, type, chip status, credit limit, account open date, and security attributes.
- `data/mcc_codes.json`: mapping from merchant category codes to readable merchant category descriptions.

Canonical transaction schema for the application:

- `transaction_id`
- `user_id`
- `card_id`
- `transaction_timestamp`
- `transaction_date`
- `amount_raw`
- `amount_value`
- `currency`
- `transaction_channel`
- `merchant_id`
- `merchant_name_normalized`
- `merchant_city`
- `merchant_state`
- `merchant_zip`
- `mcc_code`
- `mcc_description`
- `category`
- `category_source`
- `category_confidence`
- `is_transfer`
- `is_refund`
- `needs_review`

Expected preprocessing rules:

- Currency strings such as `$4.81` are converted to numeric values.
- Date strings are normalized to timezone-naive or timezone-aware pandas datetimes using one consistent policy.
- Missing or malformed location data is retained as null rather than imputed without evidence.
- MCC descriptions are joined from the JSON mapping and used as a categorization feature, not a final category by themselves.
- Existing user-level monthly discretionary limits may seed budget analysis but should remain separate from user-defined app budgets.

Derived datasets to be produced later:

- cleaned transaction table
- category review table
- analytics summary tables
- regression feature table
- chat context summary objects
- evaluation output tables for categorization and prediction

# Module Specification

Planned functional modules and responsibilities:

- Ingestion module: load CSV files, detect schema, map columns, validate required fields, and emit normalized frames plus import warnings.
- Normalization module: clean monetary values, standardize timestamps, harmonize merchant text, and classify structural transaction types such as expense, income, refund, or transfer.
- Reference-data module: load MCC mappings and any future taxonomy or merchant-rule dictionaries.
- Categorization module: apply merchant-memory rules, keyword heuristics, MCC-supported hints, LLM fallback categorization, and confidence scoring.
- Analytics module: compute totals, category summaries, merchant summaries, trend metrics, recurring spend indicators, and budget-vs-actual comparisons.
- Prediction module: generate period-aware features and run regression inference to estimate days until a selected spending limit is hit.
- Chat module: manage conversation history, retrieve structured finance context, build grounded prompts, and return multi-turn responses.
- Persistence module: save cleaned outputs, user overrides, cached categorizations, model outputs, and optional SQLite-backed state.
- Configuration module: read environment variables, model settings, file paths, and runtime feature flags.
- UI module: render Streamlit screens for upload, review, dashboarding, budgeting, and AI chat.

Cross-cutting expectations:

- All modules should expose deterministic, testable interfaces.
- LLM calls should be isolated behind service boundaries so prompts, models, and retries can be evolved independently.
- Prediction inputs and outputs should carry version metadata for reproducibility.
- User overrides must take precedence over future automated categorizations.

# Environment & Configuration

Target runtime:

- Python 3.11.x
- Streamlit for the web interface
- pandas and NumPy for data handling
- scikit-learn for regression modeling
- Google GenAI SDK for Gemini-backed categorization and chat

Expected configuration variables for later implementation:

- `GEMINI_API_KEY`: API key for Gemini-backed features.
- `GEMINI_MODEL_CHAT`: model used for the finance coach chat experience.
- `APP_ENV`: environment label such as `local`, `dev`, or `prod`.
- `DATA_DIR`: root folder for input data.
- `ARTIFACTS_DIR`: output folder for processed files and reports.
- `CACHE_DIR`: location for intermediate cached outputs.
- `LOG_LEVEL`: application logging verbosity.

Configuration rules:

- Secrets should be loaded from environment variables or Streamlit secrets, not hardcoded in source.
- Model names, thresholds, and prompt versions should be externalized where practical.
- Paths should be configurable to support local development and future deployment packaging.
- All environment-dependent settings should have safe defaults for local development whenever possible.

# Known Constraints & Limitations

The initial version is intentionally constrained:

- Input format is limited to CSV-based datasets and local sample data.
- LLM categorization quality depends on prompt design, merchant normalization quality, and the allowed taxonomy.
- Regression quality depends on having enough historical signal per user and per spending category.
- User demographic and card data may improve insight quality but should not be assumed to perfectly reflect real-world personal finance semantics.
- The source transaction data does not currently include a direct human-labeled spending category column, so supervised category evaluation will require a curated validation subset.
- Streamlit session behavior requires deliberate state handling to avoid losing user context during reruns.
- Multi-turn chat must be grounded in structured calculations to avoid fabricated totals or unsupported advice.
- The application is a budgeting and spending-analysis assistant, not a tax, legal, investment, or credit-decision system.

Operational limitations for v1:

- Single-user workflow
- English-language interface
- No direct bank API integrations
- No authentication or multi-tenant permissions layer
- No guaranteed real-time refresh beyond user-uploaded files

# Evaluation Checklist

The project will be considered ready for the next build phase when the following checks can be satisfied:

- The repository contains a clear project contract, onboarding guide, and pinned dependency list.
- The intended folder structure and module responsibilities are documented and internally consistent.
- The source datasets are identified and mapped to a canonical schema.
- Required environment variables and runtime assumptions are documented.
- Constraints, assumptions, and non-goals are explicit.
- The project scope supports all target capabilities: CSV ingestion, LLM categorization, regression prediction, and multi-turn chat.
- The plan distinguishes deterministic analytics from LLM-generated explanation.
- The design leaves room for model evaluation, logging, and user override workflows.
- Another engineer can begin implementation without needing hidden assumptions from prior conversation.
