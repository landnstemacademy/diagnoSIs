# dAIgnosis

dAIgnosis is a case-centered environmental and skin-infection research dashboard built
with Streamlit. It combines optional case context, a skin-image classifier, a
versioned knowledge graph, public health and environmental records, scientific
literature, and AI-assisted evidence synthesis.

The app is research and decision support software, not a medical diagnosis system.
Photo suggestions and external records require clinician review and do not establish
individual exposure, causation, prevalence, or personal health risk.

## Main features

- **Case intake** captures symptoms, onset, exposure history, clinician findings,
  broad U.S. region, and an optional skin photo.
- **Case evidence review** ranks classifier suggestions and shows related graph
  claims, publications, regional observations, climate context, and attributed
  Wikimedia Commons reference images.
- **Regional map** connects graph evidence to U.S. states and territories and can
  overlay EPA TRI facilities, NWS weather context, and bundled CDC NNDSS
  surveillance snapshots.
- **Evidence network** provides searchable graph filters, evidence-state and entity
  filters, semantic search, source inspection, and Markdown, CSV, or JSON exports.
- **AI Pattern & Discovery Hub** uses Gemini to synthesize cross-source patterns,
  testable hypotheses, proposed graph entities, recent field news, and grounded
  answers from the current evidence dossier.
- **Literature tools** search PubMed and Europe PMC, add manually reviewed claims,
  and augment the knowledge graph with Gemini-extracted relationships.
- **Reading modes** switch between Expert Mode and a sixth-grade Simple Mode.
  Simple Mode uses Gemini for display-only rewriting of app text and public evidence.

## Run locally

This project uses `uv`.

```shell
uv sync
uv run streamlit run streamlit_app.py
```

Streamlit's recursive file watcher is disabled in local configuration because it
can scan the virtual environment and overflow inotify queues. Refresh the browser
after code changes. To enable automatic reload in a smaller workspace, run:

```shell
uv run streamlit run streamlit_app.py --server.fileWatcherType watchdog
```

## Gemini configuration

Simple Mode, AI discovery, grounded research answers, and semantic graph search
require a Gemini API key. Enter the key in the app or set:

```shell
GEMINI_API_KEY=your-key
```

The key can also be stored in a local `.env` file. Supported models are selected
from the app's AI discovery panel.

Gemini requests are used only for display rewriting, embeddings, synthesis, and
grounded answers. User-entered case values that match display text are left
unchanged. Do not enter identifying or sensitive case information.

## Skin-photo classifier

The local app uses the YOLO11s skin-infection classifier in
`models/yolo11s_infection_cls.pt`, when available. It reports ranked suggestions,
not probabilities or diagnoses, and always includes an uncertain/unsupported
option. Uploaded photo bytes are processed locally and are not included in graph
or evidence exports.

Supported condition classes include cellulitis/impetigo, chickenpox, cutaneous
larva migrans, herpes/HPV, nail fungus, shingles, tinea/ringworm, and
warts/molluscum.

To build a training dataset and retrain the classifier:

```shell
uv run --group train python training/build_infection_dataset.py
uv run --group train python training/train_infection_cls.py
```

The browser-based GitHub Pages build does not load the PyTorch classifier runtime.
It keeps the offline knowledge graph and map available, but photo classification
is unavailable there.

## Knowledge graph

The bundled graph is stored in `data/knowledge_graph.json`. It contains conditions,
organisms, chemicals, mechanisms, symptoms, environmental factors, regions,
literature claims, and source metadata.

Graph relationships have evidence states such as reviewed, proposed, and
hypothesis. A dashed or proposed relationship represents limited or contextual
evidence, not proof of individual exposure or causation.

To add bundled public-health surveillance data:

```shell
uv run python generate_graph.py --local
```

This preserves existing evidence and refreshes graph links from bundled local
datasets. Rerun the command to apply updates.

To search and augment literature from the CLI:

```shell
uv run python augment_graph_from_papers.py \
  --query '"flooding" AND "bacterial infection"'
```

Useful options include `--max-results`, `--output`, and `--dry-run`.

## Live and bundled data sources

The local app can retrieve:

- Europe PMC literature
- PubMed publication metadata and abstracts
- EPA Envirofacts TRI facility records
- NWS forecasts
- DuckDuckGo field news
- Wikimedia Commons reusable reference images
- Bundled CDC NNDSS surveillance snapshots

Regional and facility records are contextual observations. TRI facilities are not
ambient concentration measurements, and NWS or climate connections do not establish
personal exposure or causation. NWS results are cached for 15 minutes.

## Repository layout

```text
components/       Streamlit UI panels and interactive visualizations
data/             Bundled knowledge graph and local data assets
models/           Local skin-infection classifier and metrics
training/         Dataset preparation and classifier training
utils/            Graph, API, AI, image, export, and case-analysis services
tests/            Unit and integration tests
streamlit_app.py  Main application entry point
```

## Tests

Run the test suite with:

```shell
uv run pytest
```

Format and lint Python code with:

```shell
uv run ruff check .
uv run ruff format --check .
```
