# team_1

AI TN Challenge 26/27

## Run locally

```shell
uv run streamlit run streamlit_app.py
```

To replace the graph from the bundled consolidated public-health data:

```shell
uv run python generate_graph.py --local
```

## GitHub Pages demo

The `main` branch deploys the bundled knowledge-graph demo to GitHub Pages through [stlite](https://stlite.net/).

The Pages build runs Streamlit in the browser. It is an offline demo using `data/knowledge_graph.json`.
