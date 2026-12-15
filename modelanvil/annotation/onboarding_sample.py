"""Bundled first-run sample campaign for zero-setup Annotation onboarding (#296)."""

from __future__ import annotations

from django.db import transaction

from modelanvil.annotation.campaign_engine import CampaignEngine
from modelanvil.annotation.models import CampaignBatch, LabelingCampaign, LabelSchema, RubricRevision
from modelanvil.core.tenancy import get_active_project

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


def _sample_campaign_name(project_id) -> str:
    if project_id is None:
        return SAMPLE_CAMPAIGN_NAME
    return f"{SAMPLE_CAMPAIGN_NAME} · {project_id}"


@transaction.atomic
def create_sample_campaign(tenant_id, project=None) -> tuple[LabelingCampaign, bool]:
    """Create or reuse the bundled sample for this tenant/project in any lifecycle state."""
    project_id = getattr(project, "pk", project)
    if project_id is None:
        project_id = get_active_project()
    name = _sample_campaign_name(project_id)

    # Deterministic related names let get_or_create recover the same rows when
    # concurrent requests race on the tenant-unique campaign name.
    schema, _ = LabelSchema.objects.get_or_create(
        tenant_id=tenant_id,
        name=f"{name} · labels",
        defaults={"kind": LabelSchema.Kind.CLASSIFICATION, "classes": list(SAMPLE_CLASSES)},
    )
    rubric, _ = RubricRevision.objects.get_or_create(
        tenant_id=tenant_id,
        name=f"{name} · rubric",
        defaults={"guidelines_text": SAMPLE_GUIDELINES},
    )
    campaign, created = LabelingCampaign.objects.get_or_create(
        tenant_id=tenant_id,
        name=name,
        defaults={
            "project_id": project_id,
            "seed_mode": LabelingCampaign.SeedMode.MANUAL,
            "label_schema": schema,
            "rubric": rubric,
            "max_cycles": 1,
            "budget_limit_dollars": 0.0,
            "configuration": {"onboarding_sample": True, "provenance": SAMPLE_PROVENANCE},
        },
    )
    if not created:
        return campaign, False

    engine = CampaignEngine()
    batch = engine.start_batch(campaign, [dict(item) for item in SAMPLE_CLASSIFICATION_ITEMS])
    batch.status = CampaignBatch.Status.REVIEWING
    batch.save(update_fields=["status", "updated_at"])
    return campaign, True
