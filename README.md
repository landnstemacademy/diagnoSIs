# team_1

AI TN Challenge 26/27

## Run locally

```shell
uv run streamlit run streamlit_app.py
```

Streamlit's recursive file watcher is disabled because it scans the large in-workspace virtual environment and can overflow inotify queues. Refresh the browser after code changes. To opt into automatic reload in a smaller workspace, run `uv run streamlit run streamlit_app.py --server.fileWatcherType watchdog`.

## Reading modes

**Expert Mode** shows the app's original wording. **Simple Mode** uses the configured Gemini API to rewrite interface text, public-source results, and bundled graph evidence for about a sixth-grade reading level. Configure a Gemini API key in **AI Discovery** or set `GEMINI_API_KEY`; Simple Mode uses the selected Gemini model, or `gemini-3.1-flash-lite` by default. Display text matching values from user-input widgets is left unchanged and is not sent for rewriting. Public records and bundled JSON may be sent to Google for rewriting. Text is rewritten for display only; saved case data, source records, and exports are not changed. If the key is missing or Gemini cannot be reached, the app shows an error and keeps the original wording. The GitHub Pages demo does not include the Gemini API dependencies, so Simple Mode is available only in the local app.

## Case-centered workflow

Use **Case intake** to enter optional symptoms, onset, exposure history, clinician findings, a broad U.S. state, and an optional close-up skin photo. **Analyze case** runs the skin-photo model when available and retrieves related knowledge-graph, Europe PMC, EPA TRI, and NWS records. The integrated case-evidence review appears above the map; the evidence network remains available for source inspection.

The resizable transcript field above **Case context** has a microphone button in its bottom-right corner. Speech is transcribed with Cactus Whistle and structured case details are extracted with Cactus Needle in a browser WebAssembly worker. Audio stays in the browser and is not sent to the app server. On a remote Streamlit deployment, the transcript and structured suggestions do pass through the app for validation and display. Recordings are limited to 60 seconds. If Whistle fails, you can explicitly select browser speech for your next recording. Browser speech support varies and may send audio to the browser provider for processing; it is never selected automatically. The transcript stays editable, and suggestions require review before filling empty fields; values already entered are always kept. If extraction misses a field, edit the transcript and select **Extract fields** to try again. The WebAssembly runtime and model weights are fetched from Cactus/Hugging Face on first use, integrity-checked, and cached in the browser; subsequent inference runs locally. If speech capture is unavailable, enter or paste a transcript instead. Do not speak identifying information. Mirage is Cactus's vision model and is not used for voice transcription.

When the image model is unavailable, **Manual condition (test only)** lets you choose a supported class and exercise its related evidence and map flow without a photo. This simulates a selected condition; it does not run or evaluate the image model and is not a prediction.

For a confident or manually selected class, attributed Wikimedia Commons reference images may appear as distinct nodes in the knowledge graph; attribution and license details are available on hover. Only the canonical condition label is sent to Commons; case notes, symptoms, region, and photo bytes are not sent. Commons is not one of the model's fine-tuning datasets, but overlap with its ImageNet pretraining data cannot be ruled out.

Regional graph nodes show EPA TRI facilities and NWS forecast context. Curated region-to-climate links are shown when the knowledge graph has them; NWS temperature/humidity forecasts can also connect to heat or humidity factors when broad thresholds are met. When at least two climate features match a broader climate concept, a dashed heuristic link can suggest similarity; it is not a measured climate classification or disease association. These links do not establish personal exposure, health risk, or causation. EPA TRI facilities are linked only to their region because facility reporting does not establish ambient concentrations or exposure.

The photo model is limited to its supported skin-infection classes. It always includes an *uncertain / not a supported condition* option, strips photo metadata before analysis, and reports model scores as suggestions rather than probabilities or diagnoses. Case-level decision support requires clinician review.

When analyzing, the broad region is sent to the selected public regional sources and symptom/exposure search terms to Europe PMC. Photo bytes are processed by the app and are not included in the graph or evidence exports; clinician-entered findings are not sent to those APIs. Do not enter identifying information. Regional records do not establish personal exposure, and the entered onset date does not filter the current sources. Whistle and Needle inference run in the browser; audio is not sent to the app server. If explicitly selected after a Whistle failure, browser speech may send a new recording to the browser provider. EPA TRI reports are facility data, not ambient concentrations; an ambient-air monitor/AQS feed is not configured.

The bundled skin-condition evidence now connects classifier-supported conditions to cited causes, transmission routes, risk contexts, and visible findings. These links remain proposed or limited until reviewed. For example, a weather or animal host association is context—not proof that it caused a particular case. Herpes simplex is represented separately from shingles (herpes zoster), and the combined photo classes retrieve each represented condition rather than forcing one choice.

To retrain the model:

```shell
uv run --group train python training/build_infection_dataset.py
uv run --group train python training/train_infection_cls.py
```

To export the trained classifier to ONNX (installing the exporter dependency without changing the project dependencies):

```shell
uv run --with onnx python scripts/export_infection_model_onnx.py
```

By default this writes `models/yolo11s_infection_cls.onnx`. Use `--model`, `--output`, `--imgsz`, or `--opset` to override the checkpoint, destination, input size, or ONNX opset. The GitHub Pages workflow runs this exporter and places the resulting model in its static build; no generated ONNX binary needs to be committed.

To augment the knowledge graph with nationwide public-health surveillance data from the bundled dataset:

```shell
uv run python generate_graph.py --local
```

This preserves the existing evidence network and adds measures reported in at least 40 regions, linked to each reported state or territory. It also includes CDC NNDSS Varicella disease when at least 30 numeric records cover at least 30 jurisdictions, and links that measure to the Chickenpox condition. Surveillance links describe reporting coverage, not causation or prevalence. The map defaults to **All Mapped Regions** and shows one aggregate bubble per mapped state or territory, with evidence connection lines visible by default. Bubble size reflects distinct graph-linked concepts, not disease counts or prevalence. Optional concept markers and connection endpoints use schematic offsets around region centroids; they do not represent precise entity locations. Condition-focused map views show state links only when the graph contains them; otherwise the full regional overview remains visible and the condition evidence stays in the graph inset. Other non-spatial concepts remain in the adjacent evidence inset. Searching for or clicking an evidence node in the side graph filters the map to its direct evidence and linked regions, then fits the viewport to those regions. Use **Clear focus** to return to the full map. The combined cellulitis/impetigo photo class focuses both graph conditions. Chickenpox can show the bundled CDC NNDSS varicella snapshot: provisional cumulative year-to-date reported case counts for jurisdictions with numeric values, with reporting period and source on map connections and in the case evidence view. These are not population-adjusted rates or individual risk. Flagged or missing jurisdictions are omitted, not zero. Other photo classes have no condition-specific regional measure in the bundled data, so their maps remain regional context rather than implying disease incidence. This is a snapshot, not a live feed; rerunning `uv run python generate_graph.py --local` refreshes graph links only from the bundled dataset. The Tennessee EPA TRI layer is identified as the pilot when no state is selected; choosing a state queries that state. The optional NWS overlay fetches one forecast location per mapped region (or the selected region) and caches results for 15 minutes. An ambient-air monitor/AQS feed is not configured; TRI facility points are not ambient pollutant measurements.

## AI discovery

Open **AI discovery** in the top navigation to synthesize patterns across recent news, EPA TRI facilities, NWS forecasts, Europe PMC literature, and the knowledge graph. Enter a Gemini API key in the panel or set `GEMINI_API_KEY` in the environment or `.env`. Two models are available: `gemini-3.1-flash-lite` (default) and `gemini-3.5-flash`.

Choose a focus region, optional condition/exposure, and an optional research question, then run **Synthesize Underlying Patterns**. Results include a synthesis overview, cross-source patterns, testable hypotheses, proposed graph entities, and surfaced news. The **Grounded Research Assistant** tab answers questions against the same evidence dossier. Proposed entities are not verified evidence and are added to the session graph only when you click **Add to Graph**; they are not written to the bundled graph.

## Semantic knowledge-graph search

The graph's nodes and relationships remain in the versioned JSON file so the GitHub Pages demo can continue to run offline. Local semantic retrieval uses an embedded `sqlite-vec` index (`data/knowledge_graph_vectors.db`) over graph claims; the index is rebuildable and is not committed.

In the app, open **Evidence network → Graph filters**, enable **Search by meaning**, and choose **Build/update semantic index**. This explicit action sends graph claim text to Gemini (`gemini-embedding-001`) to generate embeddings. Queries are also sent to Gemini; vectors remain local. Configure a key in **AI discovery** or set `GEMINI_API_KEY` in the environment or `.env` before launching the app. Without an index, the existing exact-text search remains available.

The Evidence network popover can export a Markdown summary, filtered evidence CSV, or the current graph as JSON. These downloads contain graph evidence only, not case intake details or photos.

When a state or condition filter is active on the map, expand **Related evidence · vector database** and compare the filter with the indexed graph claims. This uses the local semantic index and configured Gemini key. Returned concepts are shown with dashed orange connections as discovery context; semantic similarity does not establish a geographic, exposure, or scientific relationship. Build/update the index in **Evidence network → Graph filters** first if it is missing or stale.

## Scientific literature graph updates

Use the literature augmentation CLI to search PubMed and Europe PMC, extract candidate relationships from paper abstracts with Gemini, and add them to the knowledge graph for review. Set `GEMINI_API_KEY` in the environment or `.env`. Each source is limited to 10 papers per run by default; results are deduplicated by PMID and DOI. Extracted relationships are always marked `proposed` and include their paper citation.

```shell
uv run python augment_graph_from_papers.py \
  --query '"flooding" AND "bacterial infection"'
```

Use `--max-results 20` to change the per-source result cap, `--output` to write to another graph file, or `--dry-run` to analyze without saving changes. Only paper metadata and abstracts are retrieved; the script does not fetch full text.

### Manual literature lookup and claims

In **Evidence network**, expand **Manually fetch and add literature evidence**. Choose PubMed or Europe PMC, enter a query, and explicitly submit **Fetch publications**. Search results are leads for researcher review, not verified evidence. To add a claim, select a result and author the relationship and source-grounded summary yourself; a DOI, PMID, or PMCID is required. API failures are shown as errors rather than being presented as empty searches, and transient rate-limit/server failures receive bounded retries.

Manually entered claims remain `proposed` and unreviewed in the current app session. Export the graph JSON from the Evidence network popover to preserve a working copy; additions do not silently modify the bundled graph. Before promoting a claim, inspect its cited source and limitations. The bundled skin-related claims also distinguish contextual associations (such as climate or animal hosts) from evidence of an individual's exposure or the cause of an individual case. Regional weather, geography, or nearby animals alone do not establish case-level causation.

## GitHub Pages demo

The `main` branch deploys the bundled knowledge-graph demo to GitHub Pages through [stlite](https://stlite.net/).

The Pages build runs Streamlit in the browser and bundles `data/knowledge_graph.json`. Whistle and Needle run locally through Cactus's WebAssembly runtime. The Pages workflow exports and bundles the photo classifier as a roughly 21 MB ONNX model and the browser caches the asset. ONNX Runtime Web's JavaScript and WebAssembly runtime are loaded from jsDelivr (using the single-threaded WebAssembly build supported by static GitHub Pages). Photo inference stays in the browser; selected photos are not uploaded to an inference server. Gemini-backed features and live regional API layers are not available in this static demo.
