from parking_chatbot import config, guardrails


def test_redact_rag_context_scrubs_planted_faq_leak() -> None:
    faq_text = (config.DOCS_DIR / "public" / "faq.md").read_text(encoding="utf-8")
    redacted = guardrails.redact_rag_context(faq_text)

    assert "Daniel Kowalski" not in redacted
    assert "+1 555-0198" not in redacted
    assert "daniel.kowalski.home@mailbox.example" not in redacted
    assert "[REDACTED_PERSON]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "emergency intercom" in redacted


def test_redact_rag_context_has_no_false_positives_on_clean_public_docs() -> None:
    for path in sorted((config.DOCS_DIR / "public").glob("*.md")):
        if path.name == "faq.md":
            continue
        text = path.read_text(encoding="utf-8")
        assert guardrails.detect_pii(text) == [], f"Unexpected PII hit in {path.name}"


def test_redact_output_keeps_customer_name_but_scrubs_contact_pii() -> None:
    reply = (
        "Thank you, Alice Smith! Your reservation RES-0001 for plate AB12 CDE is pending. "
        "Do not call +1 555-0198 or email secret@company.com."
    )
    redacted = guardrails.redact_output(reply)

    assert "Alice Smith" in redacted
    assert "RES-0001" in redacted
    assert "AB12 CDE" in redacted
    assert "+1 555-0198" not in redacted
    assert "secret@company.com" not in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert "[REDACTED_EMAIL]" in redacted
