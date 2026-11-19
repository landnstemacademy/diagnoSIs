# Team Roles

Four roles to finish the remaining work. Each section describes what the role
owns, what "done" looks like, and which tools to reach for.

---

## Role A — Image Classification

**What you own:** Everything inside `utils/entities.py` where `fetch` returns
`FetchResult.unavailable(...)` for `ConditionEntity`, plus the new module that
actually loads and runs the skin-condition model.

**What's already there:** The `ConditionEntity` stub, `FetchResult`, and
`FetchContext` are wired up — you just need to fill them in.

### Remaining work

- Audit `google/scin` on Hugging Face: check label counts, skin-tone
  distribution, and license before committing to it. Confirm you can filter to
  the short supported-condition list (impetigo, tinea, folliculitis, eczema,
  contact dermatitis) and that evaluation splits by *case*, not by photograph.
- Load a pretrained ViT or EfficientNet checkpoint fine-tuned on SCIN (or the
  Kaggle `subirbiswas19/skin-disease-dataset` if SCIN's label counts are
  insufficient — verify provenance first). Do **not** train from scratch.
- Implement `ConditionEntity.fetch()` to return ranked condition suggestions
  with per-label confidence scores. Never surface a single hard label; always
  include an *uncertain / unsupported* option.
- Strip EXIF metadata from uploaded images before inference. Log that you did
  it; do not log the image bytes.
- Keep image analysis isolated from the environmental layer — results must be
  produced before any pollutant data is shown.
- Write an `image_module.py` (or `utils/image.py`) with a `classify(image:
  PIL.Image) -> list[Suggestion]` interface. `Suggestion` should carry
  condition name, confidence, evidence state, and model/version used.
- If no model passes the license + behavior check, return a clearly labeled
  *classification unavailable* result — the app must still run.

### Tech stack

| Library | Purpose |
|---|---|
| `torch`, `torchvision` | Model loading and inference |
| `transformers` or `open_clip_torch` | Hugging Face checkpoint loading |
| `datasets`, `huggingface_hub` | Pulling SCIN and weights |
| `Pillow` | Image preprocessing and EXIF stripping |
| `pydantic` | `Suggestion` schema validation |

---

## Role B — Data APIs and Knowledge Graph Ingestion

**What you own:** The pipeline that turns external sources into graph edges —
paper ingestion, LLM claim extraction, schema validation, review queue, and the
EPA environmental layer.

**What's already there:** `generate_graph.py` does a one-shot Gemini call that
produces a static JSON file. `KnowledgeGraphService` reads it. The `Entity`
subclasses have stub `fetch()` methods and an `EnvironmentalDataProvider`
protocol waiting for a real implementation.

### Remaining work

**Literature pipeline**
- Query Europe PMC Articles REST API (primary) and NCBI E-Utilities + PMC BioC
  API (fallback) to seed 30–50 papers on skin conditions and environmental
  exposures.
- Extract candidate claims from full text using the Gemini API. The LLM must
  return structured records (subject, predicate, object, exact supporting
  passage, paper ID, section, study type, population, region, exposure route,
  result direction, limitations) — not free-form text.
- Validate every record with `pydantic`: required fields, passage existence,
  entity normalization, duplicate detection.
- Park new claims in a *review queue* (a SQLite table or JSON file) — nothing
  enters the graph until a reviewer approves it.
- Persist the graph incrementally: approved claims append to the versioned JSON;
  do not regenerate the whole file on each run.
- Track retraction/correction metadata from the source APIs; flag affected
  claims for re-review rather than silently deleting them.

**Environmental layer**
- Implement `EnvironmentalDataProvider` (the protocol in `utils/entities.py`)
  backed by:
  - **EPA AQS API** (`dailyData/byBox`) for PM2.5 and ozone — requires an
    email + API key; cache a snapshot for the demo.
  - **EPA TRI Basic Data Files** (CSV) for facility chemical releases.
- Wire the provider into `PollutantEntity.fetch()` and `ChemicalEntity.fetch()`
  so the graph view can pull real observations.
- Preserve source, units, reporting period, and coverage gaps. Never conflate
  measured concentrations with facility-reported releases.

**Done looks like:** One `uv run python ingest_papers.py` command seeds the
review queue; a second command promotes approved claims and writes an updated
graph JSON; `PollutantEntity.fetch()` returns real `EnvironmentalObservation`
records for the demo region.

### Tech stack

| Library | Purpose |
|---|---|
| `requests` | Europe PMC, NCBI, EPA AQS, TRI downloads |
| `defusedxml`, `pypdf` | Safe XML parsing and PDF text extraction |
| `biopython` (`Bio.Entrez`) | NCBI E-Utilities fallback |
| `pyaqsapi` or bare `requests` | EPA AQS geographic queries |
| `pandas` | TRI CSV processing and tabular filtering |
| `pydantic` | Claim schema validation |
| `sqlite3` + FTS5 | Review queue and evidence storage |
| `google-genai` SDK | Structured claim extraction (already in repo) |
| `pyarrow` / Parquet | Environmental observation snapshots |

---

## Role C — UI and Map

**What you own:** `streamlit_app.py`, `components/graph_view.py`, and the case
input/output surfaces that don't exist yet. The graph component and graph filter
sidebar are already built — you're extending around them.

**What's already there:** A minimal `streamlit_app.py` that renders the graph
and nothing else; `graph_view.py` with working filters, legend, and edge
inspector; and the custom `graph_component` Streamlit component for edge click
events.

### Remaining work

**Case input panel (Step 1)**
- Photo uploader (close-up + optional wider shot). Call into Role A's
  `classify()` and show ranked suggestions with confidence and an
  *uncertain/unsupported* fallback. Clinician-entered findings must stay
  separate from model output.
- Body site, symptoms, onset date, location (home / workplace / exposure site),
  and exposure history fields. Location precision should be coarse — county or
  neighborhood — not street address.
- An explicit **Analyze** button; do not trigger analysis on every widget
  interaction.

**Regional map (Step 3)**
- `folium` map embedded via `streamlit-folium` with two toggle-able layers:
  measured air pollutants (AQS) and reported chemical releases (TRI).
- Marker popups must show source, measurement period, units, and a note that
  proximity ≠ personal exposure.
- Respect the `EnvironmentalObservation` model from `utils/models.py` as the
  data contract with Role B.

**Evidence summary and hypothesis cards (Steps 4–5)**
- A cited summary section driven by the relevant subgraph — no free-form LLM
  output without a cited passage.
- Hypothesis cards: each card shows a proposed indirect connection, supporting
  studies, contradictions, missing evidence, and a proposed test. Mark all
  hypotheses clearly.

**Review queue UI**
- A simple table of pending claims (from Role B's queue) with Approve / Reject
  buttons. Only visible to reviewers.

**Export (Step 6)**
- Downloadable Markdown summary, CSV evidence table, and JSON graph. Warn the
  user when an export contains private case data.

**Done looks like:** One synthetic case runs end to end — image upload →
suggestions → map → graph → cited summary → export — with no case data leaking
into the shared graph.

### Tech stack

| Library | Purpose |
|---|---|
| `streamlit` | App shell, widgets, session state |
| `folium`, `streamlit-folium` | Interactive map with layered overlays |
| `pandas` | Evidence tables and CSV export |

---

## Role D — Storage, Security, and Data Separation

**What you own:** The two storage domains (shared evidence vs. private case),
secrets management, access controls, audit logging, and the retention/deletion
policy.

**What's already there:** Nothing — there is no database, no case storage, and
no secrets handling beyond a `.env` file read in `generate_graph.py`.

### Remaining work

**Shared evidence store (public)**
- SQLite database with FTS5 full-text search covering: `papers`, `passages`,
  `entities`, `claims`, `provenance`, `graph_versions`, `environmental_obs`.
- Schema must match the field lists in `Regional_Diagnosis_and_Discovery_Dashboard_Revised.md`
  (§ "Suggested graph records").
- `KnowledgeGraphService` should read from this DB (or coexist with the JSON
  file during the transition).

**Private case store (restricted)**
- Separate SQLite file (or storage directory) for uploaded images, symptoms,
  dates, location, and case-specific outputs.
- Never joined or merged into the shared evidence tables.
- Encrypted at rest for any deployment that handles real volunteer data; for the
  demo, clearly label it as unencrypted and synthetic-only.
- A simple retention policy: define a TTL for uploaded files and case records;
  implement a cleanup script.

**Secrets and configuration**
- Replace the raw `.env` / `os.getenv` pattern with a thin config module
  (`utils/config.py`) that validates required keys at startup and raises a clear
  error if any are missing.
- Document every required environment variable in `README.md` and `.env.example`.
- Confirm the GEMINI_API_KEY, EPA AQS email+key, and any other credentials are
  excluded from Git (`.gitignore` already exists — verify it covers `.env`).

**Audit logging**
- Log: graph updates (who approved what, when), case creation and deletion, and
  export events. Do **not** log raw image bytes, symptoms, or precise location
  strings.
- Structured JSON logs (use `structlog` or the stdlib `logging` with a JSON
  formatter) written to a local file, not stdout.

**Done looks like:** `uv run python -c "from utils.config import settings"` exits
cleanly or prints a clear missing-key error; both DB files exist with the right
schema; a `cleanup_cases.py` script deletes cases older than the configured TTL;
and audit events appear in the log file for every graph update and export.

### Tech stack

| Library | Purpose |
|---|---|
| `sqlite3` + FTS5 | Both storage domains |
| `pydantic-settings` | Typed, validated config from env vars |
| `cryptography` or `sqlcipher3` | Encrypted case store (real volunteer data only) |
| `structlog` | Structured JSON audit logging |
| `pyarrow` / Parquet | Environmental observation snapshots (shared with Role B) |
