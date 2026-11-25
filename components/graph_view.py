"""Draws the evidence graph, filters, and source details."""

from collections.abc import Mapping
from dataclasses import asdict, is_dataclass

import streamlit as st
from pyvis.network import Network

from components.graph_component import graph_component
from utils.graph import GraphEdge, GraphNode, GraphView, KnowledgeGraphService
from utils.models import ClaimFilters, EdgeId, EvidenceState, FetchStatus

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
        f"{edge.source.name} to {edge.target.name}: "
        f"{edge.record.relationship_label} [{edge.state.label}]"
    )


def _fetch_label(status: FetchStatus) -> str:
    return {
        FetchStatus.OK: "Fetched data available",
        FetchStatus.EMPTY: "Fetched data empty",
        FetchStatus.UNAVAILABLE: "Fetch unavailable",
    }[status]


def _node_tooltip(node: GraphNode) -> str:
    tooltip = f"{node.label} ({node.entity_type.label})"
    tooltip += f". {_fetch_label(node.fetch_status)}"
    if node.fetch_status == FetchStatus.OK:
        tooltip += f": {node.fetch_record_count} record(s)"
    elif node.fetch_message:
        tooltip += f": {node.fetch_message}"
    return tooltip


def _build_network(view: GraphView) -> str:
    net = Network(
        height="640px",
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
            label=node.label,
            title=_node_tooltip(node),
            color=node.color,
            shape=node.shape.value,
            size=node.size,
        )

    for edge in view.edges:
        net.add_edge(
            edge.source.id,
            edge.target.id,
            id=edge.record.id,
            label=edge.label,
            title=(f"{_edge_label(edge)}. Click this connection to read its source."),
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
        f"### {edge.source.name} -> {edge.target.name}\n{record.relationship_label}"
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
        st.markdown(record.summary)

    if record.source_title and record.source_url:
        st.markdown(f"**Source:** [{record.source_title}]({record.source_url})")
    elif record.source_title:
        st.markdown(f"**Source:** {record.source_title}")
    else:
        st.caption("No source recorded.")
    if record.source_citation:
        st.caption(record.source_citation)

    if record.supporting_text:
        st.markdown("**Supporting passage**")
        st.info(record.supporting_text)

    details = [
        ("Study type", record.study_type),
        ("Population", record.population),
        ("Region", record.region),
        ("Time period", record.time_period),
        ("Exposure route", record.exposure_route),
        ("Result direction", record.result_direction),
        ("Limitations", record.limitations),
    ]
    lines = [f"- **{label}:** {value}" for label, value in details if value]
    if lines:
        st.markdown("**Study details**\n" + "\n".join(lines))

    if record.reviewer or record.review_date:
        st.caption(
            f"Reviewed by {record.reviewer or 'not recorded'} "
            f"on {record.review_date or 'not recorded'}"
        )
    if record.review_notes:
        st.caption(record.review_notes)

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

    if not data.nodes or not data.edges:
        st.info(
            "The knowledge graph is empty. Regenerate it with:\n\n"
            "```\nuv run python generate_graph.py\n```"
        )
        return

    available_states = service.available_states(data)
    available_types = service.available_entity_types(data)

    st.sidebar.header("Graph filters")
    search_default = st.session_state.pop("graph_search_query", None)
    if search_default is not None:
        st.session_state["graph_search_input"] = search_default
    search = st.sidebar.text_input(
        "Search names or passages",
        value=st.session_state.get("graph_search_input", ""),
        key="graph_search_input",
    )
    states = st.sidebar.multiselect(
        "Evidence state",
        options=available_states,
        default=available_states,
        format_func=lambda state: state.label,
    )
    entity_types = st.sidebar.multiselect(
        "Entity type",
        options=available_types,
        default=available_types,
        format_func=lambda entity_type: entity_type.label,
    )

    filters = ClaimFilters(
        evidence_states=frozenset(states),
        entity_types=frozenset(entity_types),
        search=search,
    )
    filtered = service.filter_edges(data, filters)
    if not filtered:
        st.subheader("Knowledge graph")
        st.caption(
            "Nodes are conditions, organisms, chemicals, and other study terms. "
            "Solid lines are reviewed evidence; dashed lines are hypotheses."
        )
        st.warning("No connections match the current filters.")
        return

    view = service.build_view(data, filtered)
    graph_column, inspector_column = st.columns([2.15, 1], gap="large")

    with graph_column:
        st.subheader("Knowledge graph")
        st.caption(
            "Nodes are conditions, organisms, chemicals, and other study terms. "
            "Solid lines are reviewed evidence; dashed lines are hypotheses."
        )
        st.caption(
            f"{len(view.edges)} connections · {len(view.nodes)} entities. "
            "Click a connection to inspect it on the right."
        )
        _show_legend()
        click = graph_component(
            _build_network(view),
            height=660,
            key="knowledge_graph",
        )

    if click and click.get("clickedAt") != st.session_state.get("last_graph_click"):
        st.session_state["last_graph_click"] = click.get("clickedAt")
        clicked_edge = click.get("edgeId")
        if isinstance(clicked_edge, str):
            st.session_state["selected_edge"] = clicked_edge

    with inspector_column, st.container(border=True):
        st.subheader("Inspect a connection")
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
