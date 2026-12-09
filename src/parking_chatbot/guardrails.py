from functools import lru_cache

from presidio_analyzer import (
    AnalyzerEngine,
    Pattern,
    PatternRecognizer,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

RAG_PII_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "IBAN_CODE",
]

OUTPUT_PII_ENTITIES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "IBAN_CODE",
]

# Non-PII brand/place/heading terms that small NER models can misclassify as PERSON
ALLOW_LIST = [
    "SkyPark",
    "SkyPark Central",
    "SkyPark Parking",
    "Riverton",
    "Harbor Street",
    "Old Harbour",
    "Mill Lane",
    "Apple Pay",
    "Google Pay",
    "Visa",
    "Mastercard",
    "Types",
    "Bicycle",
]

DEFAULT_SCORE_THRESHOLD = 0.5

ENTITY_PLACEHOLDERS: dict[str, str] = {
    "PERSON": "[REDACTED_PERSON]",
    "EMAIL_ADDRESS": "[REDACTED_EMAIL]",
    "PHONE_NUMBER": "[REDACTED_PHONE]",
    "CREDIT_CARD": "[REDACTED_CREDIT_CARD]",
    "US_SSN": "[REDACTED_SSN]",
    "IBAN_CODE": "[REDACTED_IBAN]",
}


def _build_custom_recognizers() -> list[PatternRecognizer]:
    """Add pattern recognizers for offline email matching and short phone formats."""
    # Presidio's default phonenumbers recognizer rejects 7-digit North American
    # fictional/short numbers like "+1 555-0198" that lack a 3-digit area code.
    short_phone_recognizer = PatternRecognizer(
        supported_entity="PHONE_NUMBER",
        name="ShortPhoneRecognizer",
        patterns=[
            Pattern(
                name="plus_country_short_phone",
                regex=r"(?:\+\d{1,3}[\s.-]+)?\b\d{3}-\d{4}\b",
                score=0.85,
            ),
        ],
    )
    # Offline email recognizer (avoids tldextract HTTP fetches and catches `.example`).
    offline_email_recognizer = PatternRecognizer(
        supported_entity="EMAIL_ADDRESS",
        name="OfflineEmailRecognizer",
        patterns=[
            Pattern(
                name="rfc_email",
                regex=r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
                score=0.85,
            ),
        ],
    )
    return [short_phone_recognizer, offline_email_recognizer]


@lru_cache(maxsize=1)
def get_analyzer() -> AnalyzerEngine:
    """Create and cache a Presidio AnalyzerEngine backed by spaCy `en_core_web_sm`."""
    provider = NlpEngineProvider(
        nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
    )
    analyzer = AnalyzerEngine(
        nlp_engine=provider.create_engine(),
        supported_languages=["en"],
    )
    # Replace the default EmailRecognizer (which uses tldextract over HTTP) with our offline one
    analyzer.registry.remove_recognizer("EmailRecognizer")
    for recognizer in _build_custom_recognizers():
        analyzer.registry.add_recognizer(recognizer)
    return analyzer


@lru_cache(maxsize=1)
def get_anonymizer() -> AnonymizerEngine:
    """Create and cache a Presidio AnonymizerEngine."""
    return AnonymizerEngine()


def detect_pii(
    text: str,
    entities: list[str] | None = None,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> list[RecognizerResult]:
    """Detect PII entities in `text` using Presidio + spaCy NER."""
    if not text.strip():
        return []
    return get_analyzer().analyze(
        text=text,
        language="en",
        entities=entities or RAG_PII_ENTITIES,
        allow_list=ALLOW_LIST,
        score_threshold=score_threshold,
    )


def redact_pii(
    text: str,
    entities: list[str] | None = None,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> str:
    """Replace detected PII spans in `text` with typed redaction placeholders."""
    results = detect_pii(text, entities=entities, score_threshold=score_threshold)
    if not results:
        return text

    operators = {
        entity: OperatorConfig("replace", {"new_value": placeholder})
        for entity, placeholder in ENTITY_PLACEHOLDERS.items()
    }
    operators["DEFAULT"] = OperatorConfig("replace", {"new_value": "[REDACTED]"})

    return get_anonymizer().anonymize(
        text=text,
        analyzer_results=results,
        operators=operators,
    ).text


def redact_rag_context(text: str) -> str:
    """Scrub personal PII (including names, phones, emails) from retrieved docs."""
    return redact_pii(text, entities=RAG_PII_ENTITIES)


def redact_output(text: str) -> str:
    """Final output safety net: scrub contact/financial PII from agent replies."""
    return redact_pii(text, entities=OUTPUT_PII_ENTITIES)
