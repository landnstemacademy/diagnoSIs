"""Draws the evidence graph, filters, and source details."""

import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass

import streamlit as st
from pyvis.network import Network

from components.graph_component import graph_component
from components.manual_evidence import render_manual_literature_evidence
from utils.exports import evidence_csv, evidence_markdown, graph_json
from utils.graph import GraphEdge, GraphNode, GraphView, KnowledgeGraphService
from utils.language import simplify_display_text
from utils.models import ClaimFilters, EdgeId, EvidenceState, FetchStatus
from utils.text import plain_text

GRAPH_OPTIONS = """
{
  "physics": {
    "enabled": true,
    "barnesHut": {
      "gravitationalConstant": -9000,
      "springLength": 180,
      "avoidOverlap": 0.4
    },
    "stabilization": {
      "enabled": true,
      "iterations": 300,
      "fit": true,
      "updateInterval": 50
    }
  },
  "edges": {
    "smooth": {"enabled": true, "type": "continuous"},
    "font": {"size": 10, "align": "middle"}
  },
  "interaction": {"hover": true, "tooltipDelay": 120},
  "nodes": {"font": {"size": 14, "face": "arial"}}
}
"""

TOOLTIP_STYLE = """
<style>
div.vis-tooltip {
  white-space: normal !important;
  max-width: 320px;
  padding: 8px 10px;
  line-height: 1.35;
  overflow-wrap: anywhere;
}
</style>
"""

FIT_SCRIPT = """
let physicsStopped = false;
function stopPhysics() {
  if (physicsStopped) return;
  physicsStopped = true;
  network.setOptions({ physics: { enabled: false } });
  network.fit({ animation: false });
}
network.once("stabilized", stopPhysics);
network.once("stabilizationIterationsDone", stopPhysics);
"""

CLICK_SCRIPT = """
network.on("selectEdge", function (params) {
  if (!params.edges || params.edges.length === 0) return;
  const selectedEdge = edges.get(params.edges[0]);
  if (!selectedEdge) return;
  window.parent.postMessage(
    { type: "graph:edge-click", edgeId: String(selectedEdge.id) },
    "*"
  );
});
"""


def _edge_label(edge: GraphEdge) -> str:
    return (
        f"{plain_text(edge.source.name)} to {plain_text(edge.target.name)}: "
        f"{plain_text(edge.record.relationship_label)} [{edge.state.label}]"
    )


def _fetch_label(status: FetchStatus) -> str:
    return {
        FetchStatus.OK: "Fetched data available",
        FetchStatus.EMPTY: "Fetched data empty",
        FetchStatus.UNAVAILABLE: "Fetch unavailable",
    }[status]


def _node_tooltip(node: GraphNode) -> str:
    tooltip = f"{plain_text(node.label)} ({node.entity_type.label})"
    tooltip += f". {_fetch_label(node.fetch_status)}"
    if node.fetch_status == FetchStatus.OK:
        tooltip += f": {node.fetch_record_count} record(s)"
    elif node.fetch_message:
        tooltip += f": {plain_text(node.fetch_message)}"
    return tooltip


def _build_network(view: GraphView) -> str:
    net = Network(
        height="480px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#222222",
        cdn_resources="in_line",
    )
    net.set_options(GRAPH_OPTIONS)

    for node in view.nodes:
        net.add_node(
            node.id,
            label=plain_text(simplify_display_text(node.label)),
            title=plain_text(simplify_display_text(_node_tooltip(node))),
            color=node.color,
            shape=node.shape.value,
            size=node.size,
        )

    for edge in view.edges:
        net.add_edge(
            edge.source.id,
            edge.target.id,
            id=edge.record.id,
            label=plain_text(simplify_display_text(edge.label)),
            title=plain_text(
                simplify_display_text(
                    f"{_edge_label(edge)}. Click this connection to read its source."
                )
            ),
            color=edge.state.color,
            dashes=edge.state.is_dashed,
            width=2.5 if edge.state == EvidenceState.REVIEWED_SUPPORT else 1.5,
            arrows="to",
        )

    html = net.generate_html()
    html = html.replace("</head>", f"{TOOLTIP_STYLE}</head>", 1)
    scripts = f"{FIT_SCRIPT}\n{CLICK_SCRIPT}"
    return html.replace("return network;", f"{scripts}\nreturn network;", 1)


def _show_legend() -> None:
    items = [
        f'<span style="color:{state.color}; font-size:18px;">&#9632;</span> '
        f"{state.label}"
        for state in EvidenceState
    ]
    st.markdown(" &nbsp;&nbsp; ".join(items), unsafe_allow_html=True)


def _record_summary(record: object) -> dict[str, object]:
    if isinstance(record, Mapping):
        return dict(record)
    if is_dataclass(record) and not isinstance(record, type):
        return asdict(record)
    return {"value": str(record)}


def _show_node_fetch(node: GraphNode) -> None:
    status_text = _fetch_label(node.fetch_status)
    if node.fetch_status == FetchStatus.OK:
        st.caption(
            f"{status_text}: {node.fetch_record_count} record(s) "
            f"from `{node.fetch_source}`"
        )
        for record in node.fetch_records[:3]:
            summary = _record_summary(record)
            fields = [
                f"**{key.replace('_', ' ').title()}:** {value}"
                for key, value in summary.items()
                if value not in (None, "", [], ())
            ]
            if fields:
                st.caption(" · ".join(fields))
        if node.fetch_record_count > 3:
            st.caption(f"+ {node.fetch_record_count - 3} more record(s)")
    elif node.fetch_status == FetchStatus.EMPTY:
        st.caption(f"{status_text} from `{node.fetch_source}`")
        if node.fetch_message:
            st.caption(node.fetch_message)
    else:
        st.caption(f"{status_text} from `{node.fetch_source}`")
        if node.fetch_message:
            st.caption(node.fetch_message)


def _show_edge(edge: GraphEdge, nodes: tuple[GraphNode, ...]) -> None:
    state = edge.state
    record = edge.record
    st.markdown(
        f"### {plain_text(edge.source.name)} -> {plain_text(edge.target.name)}\n"
        f"{plain_text(record.relationship_label)}"
    )
    st.markdown(
        f'<span style="background:{state.color}; color:#ffffff; '
        f'padding:2px 8px; border-radius:4px;">{state.label}</span>',
        unsafe_allow_html=True,
    )

    if state.shows_warning:
        st.warning(
            "This connection is not a confirmed finding. "
            "Read the source and limits below before relying on it."
        )

    if record.summary:
        st.markdown(plain_text(record.summary))

    if record.source_title and record.source_url:
        st.markdown(
            f"**Source:** [{plain_text(record.source_title)}]({record.source_url})"
        )
    elif record.source_title:
        st.markdown(f"**Source:** {plain_text(record.source_title)}")
    else:
        st.caption("No source recorded.")
    if record.source_citation:
        st.caption(plain_text(record.source_citation))

    if record.supporting_text:
        st.markdown("**Supporting passage**")
        st.info(plain_text(record.supporting_text))

    details = [
        ("Study type", record.study_type),
        ("Population", record.population),
        ("Region", record.region),
        ("Time period", record.time_period),
        ("Exposure route", record.exposure_route),
        ("Result direction", record.result_direction),
        ("Limitations", record.limitations),
    ]
    lines = [
        f"- **{label}:** {plain_text(value)}"
        for label, value in details
        if value
    ]
    if lines:
        st.markdown("**Study details**\n" + "\n".join(lines))

    if record.reviewer or record.review_date:
        st.caption(
            f"Reviewed by {record.reviewer or 'not recorded'} "
            f"on {record.review_date or 'not recorded'}"
        )
    if record.review_notes:
        st.caption(plain_text(record.review_notes))

    with st.expander("Fetched entity data", expanded=False):
        node_map = {node.id: node for node in nodes}
        st.markdown(f"**{edge.source.name}**")
        _show_node_fetch(node_map[edge.source.id])
        st.markdown(f"**{edge.target.name}**")
        _show_node_fetch(node_map[edge.target.id])


def render_knowledge_graph(service: KnowledgeGraphService) -> None:
    """Shows the generated graph and lets the user inspect each connection."""
    try:
        data = service.load()
    except FileNotFoundError:
        st.info(
            "No knowledge graph has been generated yet. Create one with:\n\n"
            "```\nuv run python generate_graph.py\n```"
        )
        return
    except (OSError, ValueError) as error:
        st.error(f"Could not load the knowledge graph: {error}")
        return

    render_manual_literature_evidence(service)

    if not data.nodes or not data.edges:
        st.info(
            "The knowledge graph is empty. Regenerate it with:\n\n"
            "```\nuv run python generate_graph.py\n```"
        )
        return

    available_states = service.available_states(data)
    available_types = service.available_entity_types(data)

    search_default = st.session_state.pop("graph_search_query", None)
    if search_default is not None:
        st.session_state["graph_search_input"] = search_default
    with st.expander("Graph filters", expanded=False):
        search = st.text_input(
            "Search names or passages",
            value=st.session_state.get("graph_search_input", ""),
            key="graph_search_input",
        )
        semantic_search = st.checkbox(
            "Search by meaning (Gemini embeddings)",
            help="Semantic search sends the query to Gemini and uses a local SQLite vector index.",
            key="graph_semantic_search",
        )
        if semantic_search:
            st.caption(
                "Building the index sends graph claim text to Gemini. The resulting vectors "
                "stay in data/knowledge_graph_vectors.db."
            )
            if st.button("Build/update semantic index", key="build_graph_vector_index"):
                try:
                    from utils.ai.config import get_gemini_api_key

                    api_key = get_gemini_api_key()
                    if not api_key:
                        st.error(
                            "Configure a Gemini API key in AI Discovery before building the index."
                        )
                    else:
                        with st.spinner("Embedding graph claims..."):
                            indexed_count = service.build_semantic_index(api_key)
                except ImportError:
                    st.error(
                        "Semantic indexing requires the full local Python app; "
                        "it is unavailable in the offline browser demo."
                    )
                except (RuntimeError, ValueError, sqlite3.Error) as error:
                    st.error(f"Could not build the semantic index: {error}")
                else:
                    if api_key:
                        st.success(f"Indexed {indexed_count} graph claims.")
        states = st.multiselect(
            "Evidence state",
            options=available_states,
            default=available_states,
            format_func=lambda state: state.label,
            key="graph_evidence_states",
        )
        entity_types = st.multiselect(
            "Entity type",
            options=available_types,
            default=available_types,
            format_func=lambda entity_type: entity_type.label,
            key="graph_entity_types",
        )

    filters = ClaimFilters(
        evidence_states=frozenset(states),
        entity_types=frozenset(entity_types),
        search=search,
    )
    filtered = service.filter_edges(data, filters)
    if semantic_search and search.strip():
        try:
            from utils.ai.config import get_gemini_api_key
            from utils.vector_store import VectorIndexNotReadyError
        except ImportError:
            st.error(
                "Semantic search requires the full local Python app; "
                "it is unavailable in the offline browser demo."
            )
            return
        api_key = get_gemini_api_key()
        if not api_key:
            st.error("Configure a Gemini API key in AI Discovery to search by meaning.")
            return
        try:
            matching_ids = service.semantic_search(data, search, api_key)
        except VectorIndexNotReadyError as error:
            st.warning(str(error))
            return
        except (RuntimeError, ValueError, sqlite3.Error) as error:
            st.error(f"Semantic search failed: {error}")
            return
        filtered_by_id = {edge.id: edge for edge in filtered}
        filtered = tuple(
            filtered_by_id[edge_id]
            for edge_id in matching_ids
            if edge_id in filtered_by_id
        )

    with st.expander("Export evidence", expanded=False):
        st.caption(
            "Exports contain the knowledge graph and selected evidence only; "
            "case intake and photos are not included."
        )
        export_cols = st.columns(3)
        export_cols[0].download_button(
            "Markdown summary",
            data=evidence_markdown(data, filtered),
            file_name="evidence-summary.md",
            mime="text/markdown",
            use_container_width=True,
        )
        export_cols[1].download_button(
            "Evidence CSV",
            data=evidence_csv(data, filtered),
            file_name="evidence.csv",
            mime="text/csv",
            use_container_width=True,
        )
        export_cols[2].download_button(
            "Graph JSON",
            data=graph_json(data),
            file_name="knowledge-graph.json",
            mime="application/json",
            use_container_width=True,
        )

    if not filtered:
        st.subheader("Evidence network")
        st.caption(
            "Nodes are conditions, organisms, chemicals, and other study terms. "
            "Solid lines are reviewed evidence; dashed lines are hypotheses."
        )
        st.warning("No connections match the current filters.")
        return

    view = service.build_view(data, filtered)
    st.subheader("Evidence network")
    st.caption(
        f"{len(view.edges)} connections · {len(view.nodes)} entities. "
        "Solid lines are reviewed evidence; dashed lines are hypotheses. "
        "Select a connection below to inspect its source."
    )
    _show_legend()
    click = graph_component(
        _build_network(view),
        height=500,
        key="knowledge_graph",
    )

    if click and click.get("clickedAt") != st.session_state.get("last_graph_click"):
        st.session_state["last_graph_click"] = click.get("clickedAt")
        clicked_edge = click.get("edgeId")
        if isinstance(clicked_edge, str):
            st.session_state["selected_edge"] = clicked_edge

    with st.expander("Inspect a connection", expanded=False):
        labels = {edge.record.id: _edge_label(edge) for edge in view.edges}
        edge_ids = list(labels)
        if st.session_state.get("selected_edge") not in edge_ids:
            st.session_state["selected_edge"] = edge_ids[0]
        selected_id: EdgeId = st.selectbox(
            "Connection",
            options=edge_ids,
            format_func=labels.get,
            label_visibility="collapsed",
            key="selected_edge",
        )
        _show_edge(
            next(edge for edge in view.edges if edge.record.id == selected_id),
            view.nodes,
        )
