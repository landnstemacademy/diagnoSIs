"""Entity classes that define colors, shapes, and fetch behavior."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar, Protocol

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


@dataclass(frozen=True, slots=True)
class ProviderRegistry:
    """Optional external data sources."""

    environmental: EnvironmentalDataProvider | None = None


@dataclass(frozen=True, slots=True)
class FetchContext:
    """Inputs and providers available while fetching entity data."""

    providers: ProviderRegistry = field(default_factory=ProviderRegistry)
    region: str | None = None
    start_date: str | None = None
    end_date: str | None = None


class EnvironmentalDataProvider(Protocol):
    """A future air-quality or chemical-release API."""

    def fetch_for(
        self, entity: Entity, context: FetchContext
    ) -> FetchResult[EnvironmentalObservation]: ...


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
        return FetchResult.unavailable("No condition data provider is configured yet.")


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
        return FetchResult.unavailable("No organism data provider is configured yet.")


@dataclass(frozen=True, slots=True)
class MechanismEntity(Entity):
    entity_type = EntityType.MECHANISM
    node_color = "#5d4037"
    node_shape = NodeShape.BOX

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return FetchResult.unavailable("No mechanism data provider is configured yet.")


@dataclass(frozen=True, slots=True)
class EnvironmentalFactorEntity(Entity):
    entity_type = EntityType.ENVIRONMENTAL_FACTOR
    node_color = "#2e7d32"
    node_shape = NodeShape.ELLIPSE

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return FetchResult.unavailable(
            "No environmental factor data provider is configured yet."
        )


@dataclass(frozen=True, slots=True)
class ExposureSourceEntity(Entity):
    entity_type = EntityType.EXPOSURE_SOURCE
    node_color = "#ef6c00"
    node_shape = NodeShape.STAR

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return FetchResult.unavailable(
            "No exposure source data provider is configured yet."
        )


@dataclass(frozen=True, slots=True)
class RegionEntity(Entity):
    entity_type = EntityType.REGION
    node_color = "#1565c0"
    node_shape = NodeShape.SQUARE

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return FetchResult.unavailable("No region data provider is configured yet.")


@dataclass(frozen=True, slots=True)
class SymptomEntity(Entity):
    entity_type = EntityType.SYMPTOM
    node_color = "#ad1457"
    node_shape = NodeShape.DOT

    def fetch(self, context: FetchContext) -> FetchResult[object]:
        return FetchResult.unavailable("No symptom data provider is configured yet.")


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
