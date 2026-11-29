# team_1

AI TN Challenge 26/27

## Run locally

```shell
uv run streamlit run streamlit_app.py
```

Streamlit's recursive file watcher is disabled because it scans the large
in-workspace virtual environment and can overflow inotify queues. Refresh the
browser after code changes. To opt into automatic reload in a smaller workspace,
run `uv run streamlit run streamlit_app.py --server.fileWatcherType watchdog`.

## Case-centered workflow

Use **Case intake** to enter optional symptoms, onset, exposure history, clinician
findings, a broad U.S. state, and an optional close-up skin photo. **Analyze case**
runs the skin-photo model when available and retrieves related knowledge-graph,
Europe PMC, EPA TRI, and NWS records. The integrated case-evidence review appears
above the map; the evidence network remains available for source inspection.

The photo model is limited to its supported skin-infection classes. It always
includes an *uncertain / not a supported condition* option, strips photo metadata
before analysis, and reports model scores as suggestions rather than probabilities
or diagnoses. Case-level decision support requires clinician review.

When analyzing, the broad region is sent to the selected public regional sources
and symptom/exposure search terms to Europe PMC. Photo bytes are processed by the
app and are not included in the graph or evidence exports; clinician-entered
findings are not sent to those APIs. Do not enter identifying information. Regional
records do not establish personal exposure, and the entered onset date does not
filter the current sources. EPA TRI reports are facility data, not ambient
concentrations; an ambient-air monitor/AQS feed is not configured.

To retrain the model:

```shell
uv run --group train python training/build_infection_dataset.py
uv run --group train python training/train_infection_cls.py
```

The GitHub Pages demo runs in the browser and can't load the model, so it shows
"classification unavailable" there.

To augment the knowledge graph with nationwide public-health surveillance data
from the bundled dataset:

```shell
uv run python generate_graph.py --local
```

This preserves the existing evidence network and adds measures reported in at
least 40 regions, linked to each reported state or territory. Surveillance links
describe reporting coverage, not causation or prevalence. The map defaults to
**All Mapped Regions** and shows region-linked concepts and graph connections as
schematic offsets around the corresponding state centroid; these are regional
associations, not precise entity locations. Other non-spatial concepts remain in
the adjacent evidence inset.
The Tennessee EPA TRI layer is identified as the pilot when no state is selected;
choosing a state queries that state. The optional NWS overlay fetches one forecast
location per mapped region (or the selected region) and caches results for 15 minutes.
An ambient-air monitor/AQS feed is not configured; TRI facility points are not
ambient pollutant measurements.

## Semantic knowledge-graph search

The graph's nodes and relationships remain in the versioned JSON file so the
GitHub Pages demo can continue to run offline. Local semantic retrieval uses an
embedded `sqlite-vec` index (`data/knowledge_graph_vectors.db`) over graph
claims; the index is rebuildable and is not committed.

In the app, open **Evidence network → Graph filters**, enable **Search by meaning**,
and choose **Build/update semantic index**. This explicit action sends graph
claim text to Gemini (`gemini-embedding-001`) to generate embeddings. Queries
are also sent to Gemini; vectors remain local. Configure `GEMINI_API_KEY` in the
environment or `.env` before launching the app. Without an index, the existing
exact-text search remains available.

The Evidence network popover can export a Markdown summary, filtered evidence CSV,
or the current graph as JSON. These downloads contain graph evidence only, not case
intake details or photos.

When a state or condition filter is active on the map, expand **Related evidence ·
vector database** and compare the filter with the indexed graph claims. This uses
the local semantic index and configured Gemini key. Returned concepts are shown
with dashed orange connections as discovery context; semantic similarity does not
establish a geographic, exposure, or scientific relationship. Build/update the
index in **Evidence network → Graph filters** first if it is missing or stale.

## Scientific literature graph updates

Use the literature augmentation CLI to search PubMed and Europe PMC, extract
candidate relationships from paper abstracts with Gemini, and add them to the
knowledge graph for review. Set `GEMINI_API_KEY` in the environment or `.env`.
Each source is limited to 10 papers per run by default; results are deduplicated
by PMID and DOI. Extracted relationships are always marked `proposed` and
include their paper citation.

```shell
uv run python augment_graph_from_papers.py \
  --query '"flooding" AND "bacterial infection"'
```

Use `--max-results 20` to change the per-source result cap, `--output` to write
to another graph file, or `--dry-run` to analyze without saving changes. Only
paper metadata and abstracts are retrieved; the script does not fetch full text.

## Scientific literature graph updates

Use the literature augmentation CLI to search PubMed and Europe PMC, extract
candidate relationships from paper abstracts with Gemini, and add them to the
knowledge graph for review. Set `GEMINI_API_KEY` in the environment or `.env`.
Each source is limited to 10 papers per run by default; results are deduplicated
by PMID and DOI. Extracted relationships are always marked `proposed` and
include their paper citation.

```shell
uv run python augment_graph_from_papers.py \
  --query '"flooding" AND "bacterial infection"'
```

Use `--max-results 20` to change the per-source result cap, `--output` to write
to another graph file, or `--dry-run` to analyze without saving changes. Only
paper metadata and abstracts are retrieved; the script does not fetch full text.

## GitHub Pages demo

The `main` branch deploys the bundled knowledge-graph demo to GitHub Pages through [stlite](https://stlite.net/).

The Pages build runs Streamlit in the browser. It is an offline demo using `data/knowledge_graph.json`.
