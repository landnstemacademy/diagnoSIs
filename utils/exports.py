"""Export helpers for the public evidence graph and filtered claims."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable

from utils.models import GraphEdgeRecord, KnowledgeGraphData

_EDGE_FIELDS = (
    "source",
    "relationship",
    "target",
    "evidence_state",
    "summary",
    "source_title",
    "source_url",
    "source_citation",
    "supporting_text",
    "study_type",
    "population",
    "region",
    "time_period",
    "exposure_route",
    "result_direction",
    "limitations",
    "reviewer",
    "review_date",
    "review_notes",
)


def graph_json(data: KnowledgeGraphData) -> str:
    """Serialize the current session graph without case-intake values."""
    return json.dumps(
        {
            "title": data.title,
            "description": data.description,
            "generated_at": data.generated_at,
            "model": data.model,
            "nodes": [
                {
                    "id": node.id,
                    "name": node.name,
                    "entity_type": node.entity_type.value,
                    "aliases": list(node.aliases),
                    "description": node.description,
                    "external_ids": dict(node.external_ids),
                }
                for node in data.nodes
            ],
            "edges": [
                {
                    "id": edge.id,
                    "source": edge.source_id,
                    "target": edge.target_id,
                    "relationship": edge.relationship,
                    "evidence_state": edge.evidence_state.value,
                    "summary": edge.summary,
                    "source_title": edge.source_title,
                    "source_url": edge.source_url,
                    "source_citation": edge.source_citation,
                    "supporting_text": edge.supporting_text,
                    "study_type": edge.study_type,
                    "population": edge.population,
                    "region": edge.region,
                    "time_period": edge.time_period,
                    "exposure_route": edge.exposure_route,
                    "result_direction": edge.result_direction,
                    "limitations": edge.limitations,
                    "reviewer": edge.reviewer,
                    "review_date": edge.review_date,
                    "review_notes": edge.review_notes,
                }
                for edge in data.edges
            ],
        },
        indent=2,
    )


def evidence_csv(
    data: KnowledgeGraphData,
    edges: Iterable[GraphEdgeRecord],
) -> str:
    """Serialize evidence claims with their citations and review context."""
    node_names = {node.id: node.name for node in data.nodes}
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=_EDGE_FIELDS)
    writer.writeheader()
    for edge in edges:
        writer.writerow(
            {
                "source": node_names[edge.source_id],
                "relationship": edge.relationship,
                "target": node_names[edge.target_id],
                "evidence_state": edge.evidence_state.value,
                **{field: getattr(edge, field) for field in _EDGE_FIELDS[4:]},
            }
        )
    return output.getvalue()


def evidence_markdown(
    data: KnowledgeGraphData,
    edges: Iterable[GraphEdgeRecord],
) -> str:
    """Create a cited Markdown summary of the selected evidence claims."""
    node_names = {node.id: node.name for node in data.nodes}
    selected_edges = tuple(edges)
    lines = [
        f"# {data.title} — evidence summary",
        "",
        f"Generated from graph snapshot `{data.generated_at}`.",
        "",
        f"{len(selected_edges)} evidence connection(s).",
        "",
    ]
    for edge in selected_edges:
        source = node_names[edge.source_id]
        target = node_names[edge.target_id]
        lines.extend(
            [
                f"## {source} {edge.relationship_label} {target}",
                "",
                f"**Evidence state:** {edge.evidence_state.label}",
            ]
        )
        if edge.summary:
            lines.extend(["", edge.summary])
        citation = edge.source_citation or edge.source_title
        if citation:
            if edge.source_url:
                lines.extend(["", f"**Source:** [{citation}]({edge.source_url})"])
            else:
                lines.extend(["", f"**Source:** {citation}"])
        if edge.supporting_text:
            lines.extend(["", f"> {edge.supporting_text}"])
        if edge.limitations:
            lines.extend(["", f"**Limitations:** {edge.limitations}"])
        lines.append("")
    return "\n".join(lines)
