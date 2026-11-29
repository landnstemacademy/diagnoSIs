"""Entity classes that define colors, shapes, and fetch behavior."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Protocol

import requests

from utils.models import (
    EntityType,
    EnvironmentalObservation,
    FetchStatus,
    GraphNodeRecord,
    NodeId,
    NodeShape,
)


@dataclass(frozen=True, slots=True)
class FetchResult[RecordT]:
    """Result of asking an entity to fetch external data."""

    status: FetchStatus
    source: str
    records: tuple[RecordT, ...] = ()
    message: str | None = None

    @classmethod
    def unavailable(cls, message: str, source: str = "local") -> FetchResult[RecordT]:
        return cls(FetchStatus.UNAVAILABLE, source, (), message)


class LiteratureDataProvider(Protocol):
    """Scientific literature query provider."""

    def fetch_for_entity(
        self, entity_name: str, exposure: str = ""
    ) -> tuple[dict[str, object], ...]: ...


@dataclass(frozen=True, slots=True)
class ProviderRegistry:
    """External data sources."""

    environmental: EnvironmentalDataProvider | None = None
    consolidated_health: ConsolidatedHealthDataProvider | None = None
    literature: LiteratureDataProvider | None = None


def create_default_registry() -> ProviderRegistry:
    from utils.providers import (
        LiveEnvironmentalDataProvider,
        LiveLiteratureDataProvider,
    )

    return ProviderRegistry(
        environmental=LiveEnvironmentalDataProvider(),
        consolidated_health=_DEFAULT_CONSOLIDATED_PROVIDER,
        literature=LiveLiteratureDataProvider(),
    )


def create_local_registry() -> ProviderRegistry:
    return ProviderRegistry(
        environmental=None,
        consolidated_health=_DEFAULT_CONSOLIDATED_PROVIDER,
        literature=None,
    )


@dataclass(frozen=True, slots=True)
class FetchContext:
    """Inputs and providers available while fetching entity data."""

    providers: ProviderRegistry = field(default_factory=create_default_registry)
    region: str | None = None
    start_date: str | None = None
    end_date: str | None = None


class EnvironmentalDataProvider(Protocol):
    """A future air-quality or chemical-release API."""

    def fetch_for(
        self, entity: Entity, context: FetchContext
    ) -> FetchResult[EnvironmentalObservation]: ...


class ConsolidatedHealthDataProvider:
    """Reads normalized public-health records from the bundled JSON dataset."""

    def __init__(self, data_path: Path | str | None = None) -> None:
        if data_path is None:
            data_path = Path(__file__).resolve().parents[1] / "consolidated_health_data.json"
        self.data_path = Path(data_path)
        self._records: tuple[dict[str, object], ...] | None = None
        self._token_index: dict[str, list[dict[str, object]]] | None = None

    def _load_records(self) -> tuple[dict[str, object], ...]:
        if self._records is None:
            try:
                raw = json.loads(self.data_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise FileNotFoundError(
                    f"Could not load consolidated health data from {self.data_path}: {exc}"
                ) from exc
            records = raw.get("records") if isinstance(raw, dict) else None
            if not isinstance(records, list):
                raise ValueError("Consolidated health data must contain a records list")
            self._records = tuple(
                record for record in records if isinstance(record, dict)
            )
        return self._records

    def _ensure_index(self) -> dict[str, list[dict[str, object]]]:
        if self._token_index is None:
            records = self._load_records()
            index: dict[str, list[dict[str, object]]] = {}
            for r in records:
                searchable = f"{r.get('measure', '')} {r.get('category', '')} {r.get('extra', '')} {r.get('state', '')}".lower()
                tokens = set(re.findall(r"[a-z0-9]+", searchable))
                for tok in tokens:
                    if len(tok) >= 3:
                        index.setdefault(tok, []).append(r)
            self._token_index = index
        return self._token_index

    def fetch_for(
        self,
        entity: Entity,
        context: FetchContext,
        fields: tuple[str, ...] = ("measure", "category", "extra"),
    ) -> FetchResult[object]:
        try:
            self._load_records()
            token_index = self._ensure_index()
        except (FileNotFoundError, ValueError) as exc:
            return FetchResult.unavailable(str(exc), "consolidated_health_data.json")

        names = (entity.name, *entity.aliases)
        normalized_names = tuple(_normalize_text(name) for name in names if name)

        candidate_sets: list[list[dict[str, object]]] = []
        for name in normalized_names:
            words = [w for w in re.findall(r"[a-z0-9]+", name) if len(w) >= 3]
            for w in words:
                if w in token_index:
                    candidate_sets.append(token_index[w])

        if not candidate_sets:
            return FetchResult(
                FetchStatus.EMPTY,
                "consolidated_health_data.json",
                (),
                f"No consolidated health records matched {entity.name}.",
            )

        seen_ids: set[int] = set()
        candidates: list[dict[str, object]] = []
        for rec_list in candidate_sets:
            for rec in rec_list:
                rec_id = id(rec)
                if rec_id not in seen_ids:
                    seen_ids.add(rec_id)
                    candidates.append(rec)

        matches: list[dict[str, object]] = []
        for record in candidates:
            if context.region:
                state = _normalize_text(str(record.get("state", "")))
                if state and state != _normalize_text(context.region):
                    continue

            searchable = " ".join(
                str(record.get(field, "")) for field in fields if record.get(field)
            )
            searchable = _normalize_text(searchable)
            if any(
                name and _text_matches(name, searchable)
                for name in normalized_names
            ):
                matches.append(dict(record))

        if not matches:
            return FetchResult(
                FetchStatus.EMPTY,
                "consolidated_health_data.json",
                (),
                f"No consolidated health records matched {entity.name}.",
            )
        return FetchResult(
            FetchStatus.OK,
            "consolidated_health_data.json",
            tuple(matches),
        )


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()


def _text_matches(name: str, text: str) -> bool:
    if not name or not text:
        return False
    if name == text:
        return True
    if len(name) >= 4:
        return name in text or text in name
    return False


_DEFAULT_CONSOLIDATED_PROVIDER = ConsolidatedHealthDataProvider()


def _fetch_consolidated(
    entity: Entity,
    context: FetchContext,
    fields: tuple[str, ...] = ("measure", "category", "extra"),
) -> FetchResult[object]:
    provider = context.providers.consolidated_health
    if provider is None:
        provider = _DEFAULT_CONSOLIDATED_PROVIDER
    try:
        return provider.fetch_for(entity, context, fields)
    except TypeError:
        return provider.fetch_for(entity, context)


@dataclass(frozen=True, slots=True)
class Entity(ABC):
    """Base class for every graph entity."""

    id: NodeId
    name: str
    aliases: tuple[str, ...] = ()
    description: str | None = None
    external_ids: Mapping[str, str] = field(default_factory=dict)

    entity_type: ClassVar[EntityType]
    node_color: ClassVar[str]
    node_shape: ClassVar[NodeShape]

    @abstractmethod
    def fetch(self, context: FetchContext) -> FetchResult[object]:
        """Fetches external data for this entity."""


@dataclass(frozen=True, slots=True)
class ConditionEntity(Entity):
    entity_type = EntityType.CONDITION
    node_color = "#c62828"
    node_shape = NodeShape.DOT

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return _fetch_consolidated(
            self, context, ("measure", "category", "extra")
        )


@dataclass(frozen=True, slots=True)
class PollutantEntity(Entity):
    entity_type = EntityType.POLLUTANT
    node_color = "#6a1b9a"
    node_shape = NodeShape.HEXAGON

    def fetch(self, context: FetchContext) -> FetchResult[EnvironmentalObservation]:
        provider = context.providers.environmental
        if provider is None:
            return FetchResult.unavailable(
                "No environmental data provider is configured yet."
            )
        return provider.fetch_for(self, context)


@dataclass(frozen=True, slots=True)
class ChemicalEntity(Entity):
    entity_type = EntityType.CHEMICAL
    node_color = "#8e24aa"
    node_shape = NodeShape.DIAMOND

    def fetch(self, context: FetchContext) -> FetchResult[EnvironmentalObservation]:
        provider = context.providers.environmental
        if provider is None:
            return FetchResult.unavailable(
                "No chemical release data provider is configured yet."
            )
        return provider.fetch_for(self, context)


@dataclass(frozen=True, slots=True)
class OrganismEntity(Entity):
    entity_type = EntityType.ORGANISM
    node_color = "#00838f"
    node_shape = NodeShape.TRIANGLE

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return _fetch_consolidated(
            self, context, ("measure", "category", "extra")
        )


@dataclass(frozen=True, slots=True)
class MechanismEntity(Entity):
    entity_type = EntityType.MECHANISM
    node_color = "#5d4037"
    node_shape = NodeShape.BOX

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        provider = context.providers.literature
        if provider:
            try:
                records = provider.fetch_for_entity(self.name)
            except (OSError, TypeError, ValueError, requests.RequestException) as error:
                return FetchResult.unavailable(
                    f"Europe PMC lookup failed: {error}", "Europe PMC"
                )
            if records:
                return FetchResult(FetchStatus.OK, "Europe PMC", records)
        return FetchResult.unavailable("No mechanism literature found.")


@dataclass(frozen=True, slots=True)
class EnvironmentalFactorEntity(Entity):
    entity_type = EntityType.ENVIRONMENTAL_FACTOR
    node_color = "#2e7d32"
    node_shape = NodeShape.ELLIPSE

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return _fetch_consolidated(
            self, context, ("measure", "category", "extra")
        )


@dataclass(frozen=True, slots=True)
class ExposureSourceEntity(Entity):
    entity_type = EntityType.EXPOSURE_SOURCE
    node_color = "#ef6c00"
    node_shape = NodeShape.STAR

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return _fetch_consolidated(
            self, context, ("measure", "category", "extra")
        )


@dataclass(frozen=True, slots=True)
class RegionEntity(Entity):
    entity_type = EntityType.REGION
    node_color = "#1565c0"
    node_shape = NodeShape.SQUARE

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return _fetch_consolidated(self, context, ("state",))


@dataclass(frozen=True, slots=True)
class SymptomEntity(Entity):
    entity_type = EntityType.SYMPTOM
    node_color = "#ad1457"
    node_shape = NodeShape.DOT

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return _fetch_consolidated(
            self, context, ("measure", "category", "extra")
        )


ENTITY_CLASSES: Mapping[EntityType, type[Entity]] = {
    entity_class.entity_type: entity_class
    for entity_class in (
        ConditionEntity,
        PollutantEntity,
        ChemicalEntity,
        OrganismEntity,
        MechanismEntity,
        EnvironmentalFactorEntity,
        ExposureSourceEntity,
        RegionEntity,
        SymptomEntity,
    )
}


def entity_from_record(record: GraphNodeRecord) -> Entity:
    """Creates the right entity subclass from a stored node."""
    entity_class = ENTITY_CLASSES.get(record.entity_type)
    if entity_class is None:
        raise ValueError(f"No entity class registered for {record.entity_type}")
    return entity_class(
        id=record.id,
        name=record.name,
        aliases=record.aliases,
        description=record.description,
        external_ids=record.external_ids,
    )
