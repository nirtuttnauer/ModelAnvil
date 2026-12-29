"""Keep what a specialist model produced, the same way for a direct request and for a queued job."""
import hashlib
import io
import json
import uuid

from django.db import transaction

from modelanvil.artifacts.models import Artifact, LineageEdge
from modelanvil.runners.model_catalog import _store
from modelanvil.runners.training.runtime import digest


@transaction.atomic
def save_ocr(result, image, version, record, project):
    """Store the pages that OCR read as a dataset input, linked to the image and the models that read it."""
    source = result['provenance']
    pages = result.get('pages', [{'page':1, 'text':result['text'], 'image_dimensions':result['image_dimensions']}])
    rasterization = result.get('rasterization', {'source_format':'image', 'normalization':'exif_transpose_rgb'})
    envelopes = []
    for page in pages:
        location = f"page/{page['page']}" if rasterization['source_format'] == 'pdf' else 'image/1'
        identity = digest({'image': image.sha256, 'model': source['snapshot_sha256'], 'text': page['text'], 'location':location,
            **({'regions':page['regions'], 'layout_model':source.get('layout_model')} if page.get('regions') else {})})
        blocks = [{'block_id':r['region_id'], 'type':'text', 'text':r['text'],
            'location':{'source_path':f"{location}/{r['region_id']}", 'page':page['page'],
                        'coordinates':r['box'], 'coordinate_system':r['coordinate_system']},
            'metadata':{k:v for k,v in r.items() if k != 'text'}} for r in page.get('regions', []) if r.get('text')]
        envelopes.append({'schema_version': '1.0', 'sample_id': str(uuid.uuid5(uuid.NAMESPACE_URL, f'ocr:{identity}')),
            'source_group_id': f'source-sha256:{image.sha256}',
            'blocks': blocks or [{'block_id': 'text', 'type': 'text', 'text': page['text'], 'location': {'source_path':location, 'page':page['page']}}],
            'provenance': {'source_snapshot_ref': f'sha256:{image.sha256}', 'source_record_key':location,
                'content_sha256': hashlib.sha256(page['text'].encode()).hexdigest(),
                'transformation_revision_ref': 'modelanvil.glm-ocr-layout.v1' if blocks else 'modelanvil.glm-ocr.v2'},
            'metadata': {'source_format':'ocr', 'model':source, 'rasterization':rasterization,
                'image_dimensions':page['image_dimensions'], 'raster_sha256':page.get('raster_sha256'),
                'regions':page.get('regions', []), 'runtime_versions':result.get('runtime_versions', {}), 'review_required':True}})
    payload = ''.join(json.dumps(e, ensure_ascii=False, allow_nan=False) + '\n' for e in envelopes).encode()
    ref = _store(io.BytesIO(payload), tenant=image.tenant_id, project=project.pk, name='ocr.jsonl',
        metadata={'kind': 'ocr_dataset_input', 'inference_request_id': str(record.request_id)}, media_type='application/x-ndjson')
    output = Artifact.all_objects.get(artifact_id=ref['artifact_id'], tenant_id=image.tenant_id)
    manifest = Artifact.all_objects.get(artifact_id=version.artifact_manifest_id, tenant_id=image.tenant_id)
    parents = [(image, 'ocr_text'), (manifest, 'ocr_model')]
    if source.get('layout_model'):
        frozen = record.configuration.get('frozen', {})
        layout_ref = frozen.get('layout_snapshot') or record.configuration.get('layout_snapshot')
        if layout_ref:
            parents.append((Artifact.all_objects.get(artifact_id=layout_ref['artifact_id'], tenant_id=image.tenant_id), 'ocr_layout_model'))
    for parent, relation in parents:
        LineageEdge.all_objects.create(tenant_id=image.tenant_id, parent_artifact=parent, child_artifact=output,
            relation=relation, detail={'request_id': str(record.request_id), 'input_digest': record.input_digest})
    result.update(output_artifact=ref, envelope=envelopes[0], envelopes=envelopes)
