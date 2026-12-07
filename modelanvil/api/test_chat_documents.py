"""Chat document extraction returns text for the composer and stores nothing."""
import io
import zipfile

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Artifact
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Project, Role, Team, Tenant, generate_api_key

PATH = '/api/v1/inference/models/extract-document/'


def docx(text):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w') as archive:
        archive.writestr('[Content_Types].xml', '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr('word/document.xml', '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f'<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>')
    return raw.getvalue()


class ChatDocumentTests(TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        tenant = Tenant.objects.create(slug='docs', name='Docs')
        team = Team.objects.create(tenant_id=tenant.pk, slug='team', name='Team')
        self.project = Project.objects.create(tenant_id=tenant.pk, team=team, slug='one', name='One')
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=tenant, project=self.project, name='local', role=Role.ENGINEER, secret_hash=hashed)
        self.client = APIClient(); self.client.credentials(HTTP_AUTHORIZATION='Bearer ' + secret)

    def post(self, name, raw, **extra):
        return self.client.post(PATH, {'file': SimpleUploadedFile(name, raw), **extra}, format='multipart')

    def test_text_and_docx_return_extracted_text_without_storing_anything(self):
        response = self.post('notes.md', '# Refund policy\nRefunds take 5 days.'.encode())
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response.data['name'], 'notes.md')
        self.assertEqual(response.data['text'], '# Refund policy\nRefunds take 5 days.')
        self.assertEqual(response.data['characters'], 36)
        self.assertEqual(len(response.data['source_sha256']), 64)
        response = self.post('policy.docx', docx('Shipping is free over 50 dollars.'))
        self.assertEqual(response.status_code, 200, response.content)
        self.assertIn('Shipping is free over 50 dollars.', response.data['text'])
        self.assertFalse(Artifact.all_objects.exists())

    def test_unsupported_empty_oversized_and_extra_fields_are_refused(self):
        self.assertEqual(self.post('photo.png', b'\x89PNG\r\n\x1a\n').status_code, 400)
        self.assertEqual(self.post('blank.txt', b'   ').status_code, 400)
        self.assertEqual(self.post('binary.txt', b'\xff\xfe\x00').status_code, 400)
        self.assertEqual(self.post('big.txt', b'a' * (1024**2 + 1)).status_code, 400)
        self.assertEqual(self.post('ok.txt', b'fine', extra='x').status_code, 400)
        self.assertEqual(self.post('broken.docx', b'not a zip').status_code, 400)

    def test_requires_authentication(self):
        response = APIClient().post(PATH, {'file': SimpleUploadedFile('a.txt', b'a')}, format='multipart')
        self.assertEqual(response.status_code, 401)
