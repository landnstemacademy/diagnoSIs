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

## Photo classification

Step 1 of the app takes a close-up photo and shows ranked skin-infection
suggestions from a fine-tuned YOLO11s-cls model (`models/yolo11s_infection_cls.pt`).
It always includes an *uncertain / not a supported condition* option, strips
photo metadata before analysis, and never stores the photo.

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
**All Mapped Regions** and highlights state markers; relationship arcs are
off by default to keep nationwide coverage legible. The optional NWS overlay
fetches one forecast location per mapped region (or the selected region) and
caches results for 15 minutes.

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
