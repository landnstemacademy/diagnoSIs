# team_1

AI TN Challenge 26/27

## Run locally

```shell
uv run streamlit run streamlit_app.py
```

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

To replace the graph from the bundled consolidated public-health data:

```shell
uv run python generate_graph.py --local
```

## GitHub Pages demo

The `main` branch deploys the bundled knowledge-graph demo to GitHub Pages through [stlite](https://stlite.net/).

The Pages build runs Streamlit in the browser. It is an offline demo using `data/knowledge_graph.json`.
