"""Local Needle extraction of structured case-context fields."""

from __future__ import annotations

import calendar
import os
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from utils.providers import STATE_ABBRS

BODY_SITE_OPTIONS = (
    "Skin / visible lesion",
    "Face / head",
    "Neck / torso",
    "Upper extremity / hand",
    "Lower extremity / foot",
    "Generalized",
    "Other / not listed",
)
LOCATION_ROLE_OPTIONS = ("Home", "Work", "Possible exposure site")
SYMPTOM_OPTIONS = (
    "Erythema (redness)",
    "Pruritus (itching)",
    "Pain / tenderness",
    "Edema (swelling)",
    "Purulent drainage",
    "Vesicles / blisters",
    "Desquamation (scaling)",
)
REGION_OPTIONS = tuple(
    sorted(
        {name.title() for name in (*STATE_ABBRS, "district of columbia")},
        key=str.casefold,
    )
)
_REGION_ALIASES = {
    name.title(): abbreviation
    for name, abbreviation in STATE_ABBRS.items()
    if abbreviation not in {"IN", "ME", "OR", "HI"}
}
_REGION_ALIASES["District Of Columbia"] = "DC"
_LOCATION_ROLE_PATTERNS = {
    "Home": (r"\bhome\b", r"\bhouse\b", r"\bresidence\b"),
    "Work": (
        r"\bat (?:my )?work\b",
        r"\bworkplace\b",
        r"\boffice\b",
        r"\bjob site\b",
        r"\bon the job\b",
        r"\bat my job\b",
        r"\bworking at\b",
    ),
    "Possible exposure site": (
        r"\bpossible exposure site\b",
        r"\bexposure site\b",
        r"\bsite of exposure\b",
        r"\bexposed at\b",
    ),
}
_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
_NON_CONTENT_WORDS = {
    "a",
    "an",
    "and",
    "ago",
    "at",
    "for",
    "from",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "the",
    "to",
    "was",
    "were",
}

_SYSTEM_PROMPT = """Extract only case details explicitly stated in the transcript.
This is a form-filling task, not a diagnosis. Do not infer missing details or
add information from outside the text. Include only positively stated symptoms,
never symptoms that are denied or negated. Use the closest matching allowed
choice for body_site, region, location_role, and symptoms. Put other positively
stated symptoms in other_symptoms. Copy exposure_history, clinician_findings,
and onset_duration as short phrases from the transcript. Set onset_date only
when the transcript explicitly gives a calendar date; do not calculate a date
from relative timing. Leave unstated fields empty."""

_SYMPTOM_PATTERNS = {
    "Erythema (redness)": (r"\berythema\b", r"\bredness\b", r"\bred\b"),
    "Pruritus (itching)": (r"\bpruritus\b", r"\bitch(?:y|ing)?\b"),
    "Pain / tenderness": (
        r"\bpain(?:ful)?\b",
        r"\btender(?:ness)?\b",
        r"\bache(?:s|d|ing)?\b",
        r"\bhurts?\b",
    ),
    "Edema (swelling)": (
        r"\bedema\b",
        r"\bswell(?:ing|ed)?\b",
        r"\bswollen\b",
        r"\bpuffy\b",
    ),
    "Purulent drainage": (
        r"\bpurulen[ct]\b",
        r"\bpus\b",
        r"\bdrainage\b",
        r"\bdischarge\b",
    ),
    "Vesicles / blisters": (r"\bvesicles?\b", r"\bblisters?\b"),
    "Desquamation (scaling)": (
        r"\bdesquamation\b",
        r"\bscaling\b",
        r"\bpeeling\b",
        r"\bflaking\b",
    ),
}
_BODY_SITE_PATTERNS = {
    "Skin / visible lesion": (r"\bskin\b", r"\blesion\b", r"\brash\b"),
    "Face / head": (r"\bface\b", r"\bhead\b"),
    "Neck / torso": (
        r"\bneck\b",
        r"\btorso\b",
        r"\bchest\b",
        r"\bback\b",
        r"\babdomen\b",
    ),
    "Upper extremity / hand": (
        r"\barm\b",
        r"\bhand\b",
        r"\bwrist\b",
        r"\belbow\b",
    ),
    "Lower extremity / foot": (
        r"\bleg\b",
        r"\bfoot\b",
        r"\bfeet\b",
        r"\bankle\b",
        r"\bknee\b",
    ),
    "Generalized": (r"\bgeneralized\b", r"\bwhole body\b", r"\ball over\b"),
}
_DURATION_PATTERNS = (
    re.compile(
        r"\b(?:(?:started|began|onset|symptoms began)\s+)?"
        r"(?P<qualifier>(?:about|around|approximately|roughly)\s+)?"
        r"(?P<duration>(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s+(?:hours?|days?|weeks?|months?|years?)\s+ago)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:for|the past|past)\s+"
        r"(?P<duration>(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
        r"\s+(?:hours?|days?|weeks?|months?|years?))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:started|began|since)\s+"
        r"(?P<duration>yesterday|today|last night|last week|last month|this morning|"
        r"(?:last|this)\s+(?:monday|tuesday|wednesday|thursday|friday|"
        r"saturday|sunday))\b",
        re.IGNORECASE,
    ),
)
_EXPOSURE_PATTERNS = (
    re.compile(
        r"\b(?:exposure to|exposed to|contact with|working with)\s+"
        r"([^.;!?]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:after|during|while)\s+"
        r"(?P<activity>(?:working|traveling|travelling|visiting|hiking|gardening|"
        r"handling|cleaning|swimming|farming|doing yard work)\b[^.;!?]*)",
        re.IGNORECASE,
    ),
)
_EXPOSURE_TERMS = re.compile(
    r"\b(?:soil|mud|floodwater|flood water|standing water|untreated water|"
    r"tick bites?|mosquito bites?|insect bites?|animal contact|livestock|"
    r"wildlife|chemicals?|pesticides?|mold|travel)\b",
    re.IGNORECASE,
)
_NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|without|denies|denied|negative for|free of)"
    r"(?:\W+\w+){0,3}\W*$"
)
_MONTH_PATTERN = "|".join(month.casefold() for month in calendar.month_name if month)


@dataclass(frozen=True, slots=True)
class CaseContextDraft:
    body_site: str | None = None
    region: str | None = None
    location_role: str | None = None
    symptoms: tuple[str, ...] = ()
    other_symptoms: tuple[str, ...] = ()
    onset_date: str | None = None
    onset_duration: str | None = None
    exposure_history: tuple[str, ...] = ()
    clinician_findings: str | None = None


def _extraction_schema() -> dict[str, Any]:
    return {
        "name": "extract_case_context",
        "description": "Extract explicitly stated case context from the transcript.",
        "parameters": {
            "type": "object",
            "properties": {
                "body_site": {
                    "type": "string",
                    "enum": list(BODY_SITE_OPTIONS),
                    "description": "Body area explicitly mentioned in the transcript.",
                },
                "region": {
                    "type": "string",
                    "enum": list(REGION_OPTIONS),
                    "description": "US state explicitly mentioned in the transcript.",
                },
                "location_role": {
                    "type": "string",
                    "enum": list(LOCATION_ROLE_OPTIONS),
                    "description": "Whether the mentioned location is home, work, or an exposure site.",
                },
                "symptoms": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(SYMPTOM_OPTIONS)},
                    "description": "Only positively stated symptoms; exclude denied symptoms.",
                },
                "other_symptoms": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Other positively stated symptoms, copied from the transcript.",
                },
                "onset_date": {
                    "type": "string",
                    "format": "date",
                    "description": "Explicit calendar date only, formatted YYYY-MM-DD; never infer from relative timing.",
                },
                "onset_duration": {
                    "type": "string",
                    "description": "Relative timing copied from the transcript, such as 'three days ago'.",
                },
                "exposure_history": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Explicitly mentioned exposure, copied as short phrases.",
                },
                "clinician_findings": {
                    "type": "string",
                    "description": "Explicit clinician observations copied as a short phrase.",
                },
            },
            "additionalProperties": False,
        },
    }


def browser_extraction_config() -> dict[str, object]:
    """Return the constrained Needle tool and system prompt for browser inference."""
    return {"tool": _extraction_schema(), "system": _SYSTEM_PROMPT}


def _optional_string(
    values: dict[str, Any], key: str, *, max_length: int = 500
) -> str | None:
    value = values.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"Needle returned an invalid {key} value.")
    normalized = value.strip()
    if not normalized:
        return None
    if len(normalized) > max_length:
        raise ValueError(f"Needle returned an overlong {key} value.")
    return normalized


def _string_tuple(
    values: dict[str, Any], key: str, *, max_items: int = 20
) -> tuple[str, ...]:
    value = values.get(key, [])
    if not isinstance(value, list) or len(value) > max_items:
        raise ValueError(f"Needle returned an invalid {key} list.")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"Needle returned an invalid item in {key}.")
    return tuple(dict.fromkeys(item.strip()[:500] for item in value))


def _normalized_phrase(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
    words = []
    for word in normalized.split():
        word = _NUMBER_WORDS.get(word, word)
        if len(word) > 5 and word.endswith("ing"):
            word = word[:-3]
        words.append(word)
    return " ".join(words)


def _contains_source_phrase(value: str, transcript: str) -> bool:
    phrase = _normalized_phrase(value)
    source = _normalized_phrase(transcript)
    if not phrase:
        return False
    pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
    if _has_positive_match(source, pattern):
        return True
    phrase_tokens = {
        token
        for token in phrase.split()
        if len(token) > 2 and token not in _NON_CONTENT_WORDS
    }
    source_tokens = set(source.split())
    for token in phrase_tokens.intersection(source_tokens):
        if _has_positive_match(source, re.compile(rf"(?<!\w){re.escape(token)}(?!\w)")):
            return True
    return False


def _has_positive_match(text: str, pattern: re.Pattern[str]) -> bool:
    for match in pattern.finditer(text):
        context = text[max(0, match.start() - 50) : match.start()]
        context = re.split(r"\b(?:but|however|although)\b", context)[-1]
        following = text[match.end() : match.end() + 24]
        if _NEGATION_PATTERN.search(context) or re.match(
            r"\W*(?:(?:is|was)\W+)?(?:absent|denied|not present|not reported)\b",
            following,
        ):
            continue
        return True
    return False


def _mentions_body_site(body_site: str, transcript: str) -> bool:
    patterns = _BODY_SITE_PATTERNS.get(body_site, (re.escape(body_site.casefold()),))
    text = transcript.casefold()
    return any(_has_positive_match(text, re.compile(pattern)) for pattern in patterns)


def _explicit_body_site(transcript: str) -> str | None:
    text = transcript.casefold()
    specific_sites = (
        option for option in BODY_SITE_OPTIONS if option != "Skin / visible lesion"
    )
    for site in specific_sites:
        if _mentions_body_site(site, text):
            return site
    if _mentions_body_site("Skin / visible lesion", text):
        return "Skin / visible lesion"
    return None


def _mentions_region(region: str, transcript: str) -> bool:
    text = transcript.casefold()
    if re.search(rf"(?<!\w){re.escape(region.casefold())}(?!\w)", text):
        return True
    abbreviation = _REGION_ALIASES.get(region)
    return bool(
        abbreviation
        and re.search(rf"(?<!\w){re.escape(abbreviation)}(?!\w)", transcript)
    )


def _explicit_region(transcript: str) -> str | None:
    return next(
        (region for region in REGION_OPTIONS if _mentions_region(region, transcript)),
        None,
    )


def _mentions_location_role(location_role: str, transcript: str) -> bool:
    return any(
        _has_positive_match(transcript.casefold(), re.compile(pattern))
        for pattern in _LOCATION_ROLE_PATTERNS[location_role]
    )


def _explicit_location_role(transcript: str) -> str | None:
    return next(
        (
            role
            for role in LOCATION_ROLE_OPTIONS
            if _mentions_location_role(role, transcript)
        ),
        None,
    )


def _symptom_is_explicitly_positive(symptom: str, transcript: str) -> bool:
    patterns = _SYMPTOM_PATTERNS[symptom]
    text = transcript.casefold()
    for pattern in patterns:
        if _has_positive_match(text, re.compile(pattern)):
            return True
    return False


def _explicit_symptoms(transcript: str) -> tuple[str, ...]:
    return tuple(
        symptom
        for symptom in SYMPTOM_OPTIONS
        if _symptom_is_explicitly_positive(symptom, transcript)
    )


def _explicit_duration(transcript: str) -> str | None:
    for pattern in _DURATION_PATTERNS:
        match = pattern.search(transcript)
        if match:
            qualifier = match.groupdict().get("qualifier") or ""
            return f"{qualifier}{match.group('duration')}".strip()
    return None


def _explicit_exposures(transcript: str) -> tuple[str, ...]:
    exposures = []
    for pattern in _EXPOSURE_PATTERNS:
        for match in pattern.finditer(transcript):
            value = (
                match.groupdict().get("activity") or match.group(1)
                if pattern.groups
                else match.group(0)
            )
            value = re.split(
                r"\b(?:at home|at work|while at|and then)\b",
                value,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            for region in REGION_OPTIONS:
                value = re.split(
                    rf"\bin\s+{re.escape(region)}\b",
                    value,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0]
            value = value.strip(" ,.")
            if value:
                exposures.append(value)
    exposures.extend(match.group(0) for match in _EXPOSURE_TERMS.finditer(transcript))
    unique_exposures = []
    for exposure in exposures:
        if not any(
            _contains_source_phrase(exposure, existing)
            or _contains_source_phrase(existing, exposure)
            for existing in unique_exposures
        ):
            unique_exposures.append(exposure[:200])
    return tuple(unique_exposures)


def _has_clinician_context(transcript: str) -> bool:
    return bool(
        re.search(
            r"\b(?:clinician|doctor|nurse|exam(?:ined|ination)?|provider|"
            r"physician|dermatologist)\b",
            transcript,
            re.IGNORECASE,
        )
    )


def _matches_explicit_calendar_date(value: str, transcript: str) -> bool:
    target = date.fromisoformat(value)
    text = transcript.casefold()
    if target.isoformat() in text:
        return True

    date_patterns = (
        re.compile(
            r"\b(?P<month>0?[1-9]|1[0-2])[/\-]"
            r"(?P<day>0?[1-9]|[12]\d|3[01])[/\-](?P<year>\d{4})\b"
        ),
        re.compile(
            rf"\b(?P<month>{_MONTH_PATTERN})\s+"
            r"(?P<day>\d{1,2})(?:st|nd|rd|th)?[,]?\s+(?P<year>\d{4})\b"
        ),
        re.compile(
            rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+"
            rf"(?P<month>{_MONTH_PATTERN})[,]?\s+(?P<year>\d{{4}})\b"
        ),
    )
    month_numbers = {
        month.casefold(): index
        for index, month in enumerate(calendar.month_name)
        if month
    }
    for pattern in date_patterns:
        for match in pattern.finditer(text):
            month_value = match.group("month")
            month = (
                int(month_value)
                if month_value.isdigit()
                else month_numbers[month_value]
            )
            try:
                candidate = date(
                    int(match.group("year")),
                    month,
                    int(match.group("day")),
                )
            except ValueError:
                continue
            if candidate == target:
                return True
    return False


def _validate_draft(values: object, transcript: str) -> CaseContextDraft:
    if not isinstance(values, dict):
        raise TypeError("Needle did not return structured case details.")

    allowed_keys = {
        "body_site",
        "region",
        "location_role",
        "symptoms",
        "other_symptoms",
        "onset_date",
        "onset_duration",
        "exposure_history",
        "clinician_findings",
    }
    if set(values) - allowed_keys:
        raise ValueError("Needle returned unsupported case-context fields.")

    extracted_body_site = _optional_string(values, "body_site")
    if extracted_body_site is not None and extracted_body_site not in BODY_SITE_OPTIONS:
        raise ValueError("Needle returned an unsupported body site.")
    body_site = _explicit_body_site(transcript) or (
        extracted_body_site
        if extracted_body_site and _mentions_body_site(extracted_body_site, transcript)
        else None
    )

    extracted_region = _optional_string(values, "region")
    if extracted_region is not None and extracted_region not in REGION_OPTIONS:
        raise ValueError("Needle returned an unsupported region.")
    region = _explicit_region(transcript) or (
        extracted_region
        if extracted_region and _mentions_region(extracted_region, transcript)
        else None
    )

    extracted_location_role = _optional_string(values, "location_role")
    if (
        extracted_location_role is not None
        and extracted_location_role not in LOCATION_ROLE_OPTIONS
    ):
        raise ValueError("Needle returned an unsupported location role.")
    location_role = _explicit_location_role(transcript) or (
        extracted_location_role
        if extracted_location_role
        and _mentions_location_role(extracted_location_role, transcript)
        else None
    )

    extracted_symptoms = _string_tuple(values, "symptoms")
    if set(extracted_symptoms) - set(SYMPTOM_OPTIONS):
        raise ValueError("Needle returned an unsupported symptom.")
    symptoms = tuple(
        symptom
        for symptom in dict.fromkeys(
            (*_explicit_symptoms(transcript), *extracted_symptoms)
        )
        if _symptom_is_explicitly_positive(symptom, transcript)
    )

    onset_date = _optional_string(values, "onset_date")
    if onset_date is not None:
        try:
            date.fromisoformat(onset_date)
        except ValueError as error:
            raise ValueError(
                "Needle returned an invalid calendar date for symptom onset."
            ) from error
        if not _matches_explicit_calendar_date(onset_date, transcript):
            onset_date = None

    other_symptoms = tuple(
        value
        for value in _string_tuple(values, "other_symptoms")
        if _contains_source_phrase(value, transcript)
    )
    onset_duration = _explicit_duration(transcript) or _optional_string(
        values, "onset_duration"
    )
    if onset_duration and not _contains_source_phrase(onset_duration, transcript):
        onset_duration = None
    exposure_candidates = (
        *_explicit_exposures(transcript),
        *_string_tuple(values, "exposure_history"),
    )
    exposure_history = tuple(
        candidate
        for index, candidate in enumerate(exposure_candidates)
        if _contains_source_phrase(candidate, transcript)
        and not any(
            _contains_source_phrase(candidate, earlier)
            or _contains_source_phrase(earlier, candidate)
            for earlier in exposure_candidates[:index]
        )
    )
    clinician_findings = _optional_string(values, "clinician_findings")
    if clinician_findings and (
        not _has_clinician_context(transcript)
        or not _contains_source_phrase(clinician_findings, transcript)
    ):
        clinician_findings = None

    draft = CaseContextDraft(
        body_site=body_site,
        region=region,
        location_role=location_role,
        symptoms=symptoms,
        other_symptoms=other_symptoms,
        onset_date=onset_date,
        onset_duration=onset_duration,
        exposure_history=exposure_history,
        clinician_findings=clinician_findings,
    )
    if not any(
        (
            draft.body_site,
            draft.region,
            draft.location_role,
            draft.symptoms,
            draft.other_symptoms,
            draft.onset_date,
            draft.onset_duration,
            draft.exposure_history,
            draft.clinician_findings,
        )
    ):
        raise ValueError("No case-context details were found in the transcript.")
    return draft


def validate_case_context(values: object, transcript: str) -> CaseContextDraft:
    """Validate structured extraction results against the transcript."""
    clean_transcript = transcript.strip()
    if not clean_transcript:
        raise ValueError("Enter or record a transcript before extracting fields.")
    if len(clean_transcript) > 10_000:
        raise ValueError("Transcript is too long to extract case details.")
    return _validate_draft(values, clean_transcript)


def extract_case_context(transcript: str) -> CaseContextDraft:
    """Extract only explicitly stated case fields using local Needle inference."""
    clean_transcript = transcript.strip()
    if not clean_transcript:
        raise ValueError("Enter or record a transcript before extracting fields.")
    if len(clean_transcript) > 10_000:
        raise ValueError("Transcript is too long to extract case details.")

    os.environ.setdefault("CACTUS_TELEMETRY", "0")
    import cactus

    try:
        extracted = cactus.extract(
            clean_transcript,
            _extraction_schema(),
            system=_SYSTEM_PROMPT,
            strict=False,
        )
    except cactus.ExtractionValidationError as error:
        raise ValueError(
            "Needle could not validate the extracted details. Edit the transcript "
            "and try again."
        ) from error
    return validate_case_context(extracted, clean_transcript)
