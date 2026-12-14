"""Bundled first-run sample campaign for zero-setup Annotation onboarding (#296)."""

from __future__ import annotations

import uuid

from modelanvil.annotation.campaign_engine import CampaignEngine
from modelanvil.annotation.models import LabelingCampaign, LabelSchema, RubricRevision

SAMPLE_CAMPAIGN_NAME = "Sample: Support Ticket Triage"
SAMPLE_PROVENANCE = "bundled:modelanvil-first-run-v1"
SAMPLE_CLASSES = ["billing", "bug", "feature_request"]
SAMPLE_GUIDELINES = (
    "Classify each support message into billing (invoices, charges, plans), "
    "bug (broken behavior, crashes, errors), or feature_request (new capabilities or workflow improvements). "
    "Use keys 1-3 to pick a label and Ctrl/Cmd+Enter to save and advance."
)

SAMPLE_CLASSIFICATION_ITEMS: list[dict] = [
    {"id": "sample-01", "text": "I was charged twice on my March invoice — can you refund the duplicate charge?", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-02", "text": "Clicking Export CSV on a filtered table throws a 500 error every time.", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-03", "text": "Would love keyboard shortcuts to jump directly to the next unreviewed item.", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-04", "text": "How do I switch our workspace from monthly to annual billing?", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-05", "text": "The desktop app freezes on macOS when closing a batch with 200 items.", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-06", "text": "Please add dark mode support for the dataset preview drawer.", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-07", "text": "Our VAT number is missing from the PDF receipt we downloaded yesterday.", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-08", "text": "Uploading a UTF-8 JSONL file with emojis fails with a UnicodeDecodeError.", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-09", "text": "Could we export approved snapshots directly to Hugging Face datasets format?", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-10", "text": "We canceled our extra seats last week, why is the seat count still showing 10?", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-11", "text": "Search in the review queue stops matching after page 2 of results.", "provenance": SAMPLE_PROVENANCE},
    {"id": "sample-12", "text": "It would be helpful to show live labels/hour throughput while reviewing.", "provenance": SAMPLE_PROVENANCE},
]


def create_sample_campaign(tenant_id, project=None) -> tuple[LabelingCampaign, bool]:
    """Create (or return an existing active) bundled sample campaign ready for immediate review."""
    existing_qs = LabelingCampaign.objects.filter(
        tenant_id=tenant_id,
        name=SAMPLE_CAMPAIGN_NAME,
        status=LabelingCampaign.Status.ACTIVE,
    )
    if project is not None:
        existing_qs = existing_qs.filter(project=project)
    existing = existing_qs.order_by("-created_at").first()
    if existing is not None:
        return existing, False

    suffix = str(uuid.uuid4())[:8]
    schema = LabelSchema.objects.create(
        tenant_id=tenant_id,
        name=f"{SAMPLE_CAMPAIGN_NAME} · labels {suffix}",
        kind=LabelSchema.Kind.CLASSIFICATION,
        classes=list(SAMPLE_CLASSES),
    )
    rubric = RubricRevision.objects.create(
        tenant_id=tenant_id,
        name=f"{SAMPLE_CAMPAIGN_NAME} · rubric {suffix}",
        guidelines_text=SAMPLE_GUIDELINES,
    )
    engine = CampaignEngine()
    campaign = engine.create_campaign(
        tenant_id=tenant_id,
        name=SAMPLE_CAMPAIGN_NAME,
        label_schema=schema,
        rubric=rubric,
        seed_mode=LabelingCampaign.SeedMode.MANUAL,
        max_cycles=1,
        budget_limit_dollars=0.0,
        configuration={"onboarding_sample": True, "provenance": SAMPLE_PROVENANCE},
    )
    if project is not None:
        campaign.project = project
        campaign.save(update_fields=["project", "updated_at"])

    batch = engine.start_batch(campaign, [dict(item) for item in SAMPLE_CLASSIFICATION_ITEMS])
    batch.status = "reviewing"
    batch.save(update_fields=["status", "updated_at"])
    return campaign, True
