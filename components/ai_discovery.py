"""First-class AI Pattern Discovery and multi-source synthesis component."""

from __future__ import annotations

import logging
import re

import requests
import streamlit as st

from utils.ai.config import (
    DEFAULT_GEMINI_MODEL,
    SUPPORTED_GEMINI_MODELS,
    get_gemini_api_key,
    validate_gemini_key,
)
from utils.ai.pattern_engine import (
    GeminiPatternEngine,
    PatternDiscoveryContext,
    PatternDiscoveryResult,
    ProposedGraphEntity,
)
from utils.api.duckduckgo import DuckDuckGoClient
from utils.api.epa import EPAEnvirofactsClient
from utils.api.europe_pmc import EuropePMCClient
from utils.api.nws import NWSWeatherClient
from utils.geo import get_state_centroid
from utils.graph import KnowledgeGraphService
from utils.models import (
    EdgeId,
    EntityType,
    EvidenceState,
    GraphEdgeRecord,
    GraphNodeRecord,
    NodeId,
)
from utils.providers import STATE_ABBRS

logger = logging.getLogger(__name__)


def _to_snake_case(text: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", text.lower())
    return re.sub(r"[\s-]+", "_", cleaned).strip("_")


def _render_key_configuration() -> str | None:
    current_key = get_gemini_api_key()
    selected_model = st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)

    with st.container(border=True):
        status_col, input_col, model_col, btn_col = st.columns([1.2, 2.2, 1.2, 1.0], vertical_alignment="center")

        with status_col:
            if current_key:
                st.success(f"Gemini Active: `{selected_model}`", icon=":material/check_circle:")
            else:
                st.warning("No Gemini Key Configured", icon=":material/key_off:")

        with input_col:
            new_key = st.text_input(
                "Gemini API Key",
                value=current_key or "",
                type="password",
                placeholder="Paste AI Studio API key here...",
                label_visibility="collapsed",
                key="input_gemini_api_key",
            )
            if new_key and new_key != current_key:
                st.session_state["gemini_api_key"] = new_key.strip()
                current_key = new_key.strip()

        with model_col:
            model_choice = st.selectbox(
                "Gemini Model",
                options=SUPPORTED_GEMINI_MODELS,
                index=SUPPORTED_GEMINI_MODELS.index(selected_model) if selected_model in SUPPORTED_GEMINI_MODELS else 0,
                label_visibility="collapsed",
                key="select_gemini_model",
            )
            st.session_state["gemini_model"] = model_choice

        with btn_col:
            if st.button("Verify Key", key="btn_verify_gemini_key", use_container_width=True):
                if not current_key:
                    st.error("Please provide an API key.")
                else:
                    with st.spinner("Testing API key..."):
                        valid, message = validate_gemini_key(current_key, model_choice)
                    if valid:
                        st.toast(message, icon=":material/verified:")
                    else:
                        st.error(message)

        if not current_key:
            st.caption(
                "Free tier available with no credit card required. "
                "Get your key at [Google AI Studio](https://aistudio.google.com/app/apikey)."
            )

    return current_key


def _handle_add_to_graph(service: KnowledgeGraphService, entity: ProposedGraphEntity) -> None:
    src_id = NodeId(_to_snake_case(entity.source_name))
    tgt_id = NodeId(_to_snake_case(entity.target_name))
    edge_id = EdgeId(f"edge_ai_{src_id}_{tgt_id}")

    try:
        src_type = EntityType(entity.source_type.lower())
    except ValueError:
        src_type = EntityType.CONDITION

    try:
        tgt_type = EntityType(entity.target_type.lower())
    except ValueError:
        tgt_type = EntityType.POLLUTANT

    try:
        ev_state = EvidenceState(entity.evidence_state.lower())
    except ValueError:
        ev_state = EvidenceState.PROPOSED

    node1 = GraphNodeRecord(
        id=src_id,
        name=entity.source_name,
        entity_type=src_type,
        description=f"AI-discovered entity: {entity.source_name}",
    )
    node2 = GraphNodeRecord(
        id=tgt_id,
        name=entity.target_name,
        entity_type=tgt_type,
        description=f"AI-discovered entity: {entity.target_name}",
    )
    edge = GraphEdgeRecord(
        id=edge_id,
        source_id=src_id,
        target_id=tgt_id,
        relationship=_to_snake_case(entity.relationship),
        evidence_state=ev_state,
        summary=entity.summary,
        source_citation=entity.citation,
        review_notes="Discovered by Gemini Pattern Engine across live multi-source streams.",
    )

    service.add_nodes_and_edges([node1, node2], [edge], persist=False)
    st.toast(f"Added '{entity.source_name} → {entity.target_name}' to graph!", icon=":material/hub:")


def render_ai_discovery(service: KnowledgeGraphService) -> None:
    st.subheader("AI Pattern & Discovery Hub")
    st.caption(
        "Plug in your free Gemini API key to synthesize underlying patterns across "
        "real-time news (DuckDuckGo), EPA emissions, weather, peer-reviewed literature, and the knowledge graph."
    )

    api_key = _render_key_configuration()

    data = service.load()
    available_regions = sorted({node.name for node in data.nodes if node.entity_type == EntityType.REGION})
    if not available_regions:
        available_regions = ["Tennessee", "Ohio River Valley", "Texas Gulf Coast", "Alabama", "California Central Valley"]

    conditions = sorted({node.name for node in data.nodes if node.entity_type == EntityType.CONDITION})
    pollutants = sorted({node.name for node in data.nodes if node.entity_type in (EntityType.POLLUTANT, EntityType.CHEMICAL)})

    st.markdown("#### Multi-Source Evidence Query")
    q_col1, q_col2, q_col3 = st.columns([1.3, 1.3, 1.4])
    with q_col1:
        selected_region = st.selectbox(
            "Focus Region",
            options=available_regions,
            index=0 if "Tennessee" not in available_regions else available_regions.index("Tennessee"),
            key="ai_focus_region",
        )
    with q_col2:
        selected_condition = st.selectbox(
            "Clinical Condition",
            options=["All Relevant Conditions"] + conditions,
            key="ai_focus_condition",
        )
    with q_col3:
        selected_pollutant = st.selectbox(
            "Pollutant / Exposure Factor",
            options=["All Relevant Exposures"] + pollutants,
            key="ai_focus_pollutant",
        )

    custom_query = st.text_input(
        "Research Hypothesis / Query (Optional)",
        placeholder="e.g. Uncover latent correlations between sulfur dioxide emissions, extreme humidity, and impetigo spikes",
        key="ai_custom_query",
    )

    discover_btn = st.button("Synthesize Underlying Patterns", type="primary", use_container_width=True)

    if discover_btn:
        if not api_key:
            st.error("Please configure and verify your free Gemini API key above to initiate pattern discovery.")
            return

        with st.status("Synthesizing multi-source intelligence...", expanded=True) as status:
            st.write("Querying DuckDuckGo for recent environmental news and outbreak notices...")
            terms = []
            if selected_condition != "All Relevant Conditions":
                terms.append(selected_condition)
            if selected_pollutant != "All Relevant Exposures":
                terms.append(selected_pollutant)
            news_articles = DuckDuckGoClient().search_environmental_alerts(selected_region, terms=terms or None, limit=8)

            state_abbr = STATE_ABBRS.get(selected_region.lower())
            if state_abbr:
                st.write("Querying EPA Envirofacts TRI facilities...")
                epa_records = EPAEnvirofactsClient().fetch_tri_observations(
                    state_abbr, limit=8
                )
            else:
                st.write(
                    "EPA TRI skipped: no state-specific mapping exists for this region."
                )
                epa_records = []

            centroid = get_state_centroid(selected_region)
            if centroid:
                st.write("Querying National Weather Service observations...")
                lat, lon = centroid
                weather_records = NWSWeatherClient().fetch_observations(
                    lat, lon, limit=5
                )
            else:
                st.write(
                    "NWS skipped: no supported regional centroid is available."
                )
                weather_records = []

            st.write("Searching Europe PMC peer-reviewed studies...")
            cond_term = selected_condition if selected_condition != "All Relevant Conditions" else "dermatitis"
            exp_term = selected_pollutant if selected_pollutant != "All Relevant Exposures" else "air pollution"
            try:
                literature_records = EuropePMCClient().search_condition_exposure(
                    cond_term, exp_term, page_size=6
                )
            except (OSError, TypeError, ValueError, requests.RequestException) as error:
                st.warning(f"Europe PMC search failed: {error}")
                literature_records = []

            st.write("Extracting baseline knowledge graph relationships...")
            graph_nodes = [{"id": n.id, "name": n.name, "entity_type": str(n.entity_type)} for n in data.nodes[:25]]
            graph_edges = [{"source_id": e.source_id, "target_id": e.target_id, "relationship": e.relationship} for e in data.edges[:25]]

            context = PatternDiscoveryContext(
                region=selected_region,
                condition=selected_condition if selected_condition != "All Relevant Conditions" else None,
                pollutant=selected_pollutant if selected_pollutant != "All Relevant Exposures" else None,
                research_question=custom_query or None,
                news_articles=tuple(news_articles),
                environmental_observations=tuple(epa_records),
                weather_observations=tuple(weather_records),
                literature_papers=tuple(literature_records),
                graph_context_nodes=tuple(graph_nodes),
                graph_context_edges=tuple(graph_edges),
            )

            st.write("Calling Gemini Pattern Engine to synthesize latent correlations...")
            model = st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)
            engine = GeminiPatternEngine(api_key=api_key, model=model)
            try:
                result = engine.discover_patterns(context)
                st.session_state["ai_pattern_result"] = result
                st.session_state["ai_pattern_context"] = context
                status.update(label="Pattern discovery complete!", state="complete", expanded=False)
            except (RuntimeError, ValueError, OSError) as exc:
                status.update(label="Pattern discovery failed.", state="error")
                st.error(f"Error during pattern discovery: {exc}")
                return

    # Render results if available in session state
    result: PatternDiscoveryResult | None = st.session_state.get("ai_pattern_result")
    active_context: PatternDiscoveryContext | None = st.session_state.get("ai_pattern_context")

    if result and active_context:
        st.divider()
        st.subheader("Synthesis Overview")
        st.info(result.synthesis_overview, icon=":material/psychology:")

        pat_tab, hyp_tab, graph_tab, news_tab, chat_tab = st.tabs([
            "Cross-Source Patterns",
            "Scientific Hypotheses",
            "Proposed Graph Entities",
            "Surfaced Field News",
            "Grounded Research Assistant",
        ])

        with pat_tab:
            st.markdown(f"**Identified {len(result.patterns)} Cross-Stream Correlative Patterns**")
            for idx, pat in enumerate(result.patterns, start=1):
                with st.expander(f"{idx}. {pat.title} — Plausibility: {pat.plausibility.upper()}", expanded=idx == 1):
                    st.markdown(pat.summary)
                    if pat.signals:
                        st.markdown("**Cross-Source Supporting Signals:**")
                        for stream, sig in pat.signals.items():
                            if sig:
                                st.caption(f"- **{stream.replace('_', ' ').capitalize()}**: {sig}")

        with hyp_tab:
            st.markdown(f"**Formulated {len(result.hypotheses)} Testable Hypotheses**")
            for idx, hyp in enumerate(result.hypotheses, start=1):
                with st.container(border=True):
                    hcol1, hcol2 = st.columns([3, 1])
                    hcol1.markdown(f"**Claim {idx}: {hyp.claim}**")
                    hcol2.progress(hyp.confidence, text=f"{hyp.confidence:.0%} Confidence")
                    st.caption(f"**Evidence Level**: `{hyp.evidence_state}`")
                    st.markdown(f"**Biological / Epidemiological Rationale:** {hyp.rationale}")
                    st.markdown(f"**Proposed Testing Protocol:** `{hyp.proposed_test}`")

        with graph_tab:
            st.markdown(f"**AI-Proposed Knowledge Graph Expansions ({len(result.proposed_graph_entities)})**")
            st.caption("Click 'Add to Knowledge Graph' to immediately integrate new connections into your session graph.")
            for idx, prop in enumerate(result.proposed_graph_entities, start=1):
                with st.container(border=True):
                    ecol1, ecol2, ecol3 = st.columns([2.5, 1.5, 1.2], vertical_alignment="center")
                    with ecol1:
                        st.markdown(
                            f"**{prop.source_name}** `[{prop.source_type}]` "
                            f"&nbsp;—*`{prop.relationship}`*→&nbsp; "
                            f"**{prop.target_name}** `[{prop.target_type}]`"
                        )
                        st.caption(prop.summary)
                        if prop.citation:
                            st.caption(f"*Citation: {prop.citation}*")
                    with ecol2:
                        st.badge(f"State: {prop.evidence_state}")
                    with ecol3:
                        if st.button("Add to Graph", key=f"btn_add_graph_{idx}", use_container_width=True):
                            _handle_add_to_graph(service, prop)

        with news_tab:
            st.markdown(f"**Recent Field News & Alerts for {active_context.region} (DuckDuckGo)**")
            if not active_context.news_articles:
                st.caption("No real-time news articles retrieved for the active query.")
            else:
                for art in active_context.news_articles:
                    with st.container(border=True):
                        st.markdown(f"**[{art.title}]({art.url})**")
                        st.caption(f"Source: {art.source} &bull; Date: {art.date}")
                        st.markdown(art.snippet)

        with chat_tab:
            st.markdown("**Grounded Evidence Co-Pilot**")
            st.caption("Ask questions directly against the multi-source evidence dossier synthesized for this session.")

            if "ai_chat_history" not in st.session_state:
                st.session_state["ai_chat_history"] = []

            for msg in st.session_state["ai_chat_history"]:
                role = msg.get("role", "user")
                with st.chat_message(role):
                    st.markdown(msg.get("content", ""))

            user_query = st.chat_input("Ask a question about these patterns, sources, or biological mechanisms...")
            if user_query:
                st.session_state["ai_chat_history"].append({"role": "user", "content": user_query})
                with st.chat_message("user"):
                    st.markdown(user_query)

                with st.chat_message("assistant"), st.spinner("Analyzing evidence dossier..."):
                    model = st.session_state.get("gemini_model", DEFAULT_GEMINI_MODEL)
                    engine = GeminiPatternEngine(api_key=api_key or "", model=model)
                    reply = engine.chat_with_evidence(user_query, st.session_state["ai_chat_history"][:-1], active_context)
                    st.markdown(reply)
                st.session_state["ai_chat_history"].append({"role": "assistant", "content": reply})
