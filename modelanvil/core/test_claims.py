"""Public wording matches docs/product/claims.md: each claim has proof, and no public page uses a forbidden sentence."""
import re
from pathlib import Path

from django.test import SimpleTestCase

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / 'docs/product/claims.md'
LINK = re.compile(r'\]\(([^)\s]+)\)')
README_WORDS = 900
# The files a newcomer reads before or while trying ModelAnvil.
PUBLIC = ['README.md', 'desktop/README.md', 'web/index.html', 'web/src/i18n/messages/en.ts',
          'web/src/i18n/messages/areas/setup.ts', 'web/src/i18n/messages/areas/describe.ts',
          *(str(path.relative_to(ROOT)) for path in sorted((ROOT / 'docs/releases').glob('*.md')))]


def read(path):
    return (ROOT / path).read_text(encoding='utf-8')


def table(heading):
    """Rows of the first table under a heading, header excluded."""
    text = PAGE.read_text(encoding='utf-8').split(f'\n## {heading}\n', 1)[1].split('\n## ', 1)[0]
    lines = [line for line in text.splitlines() if line.startswith('|')]
    return [[cell.strip() for cell in line.strip('|').split('|')] for line in lines[2:]]


def missing_targets(path):
    """Relative links of a Markdown file whose target does not exist."""
    file = ROOT / path
    links = (link.partition('#')[0] for link in LINK.findall(file.read_text(encoding='utf-8')))
    return [link for link in links if link and not re.match(r'[a-z]+:', link) and not (file.parent / link).exists()]


class ClaimsTests(SimpleTestCase):
    def test_every_allowed_sentence_has_a_proof_and_a_date(self):
        rows = table('Sentences we use')
        self.assertGreater(len(rows), 5)
        for sentence, _, proof, checked in rows:
            with self.subTest(sentence=sentence):
                self.assertTrue(LINK.search(proof))
                self.assertRegex(checked, r'^\d{4}-\d{2}-\d{2}$')

    def test_every_linked_file_exists(self):
        for path in ('docs/product/claims.md', 'README.md', 'desktop/README.md', 'CONTRIBUTING.md',
                     'docs/engineering/capability-table.md', 'docs/engineering/developer-guide.md',
                     'docs/engineering/retrieval-results.md'):
            with self.subTest(path=path):
                self.assertEqual(missing_targets(path), [])

    def test_the_readme_carries_its_sentences_word_for_word(self):
        readme = read('README.md')
        for sentence, where, *_ in table('Sentences we use'):
            if 'README' in where:
                with self.subTest(sentence=sentence):
                    self.assertIn(sentence, readme)

    def test_public_pages_avoid_the_forbidden_sentences(self):
        phrases = [phrase for row in table('Sentences we do not use') for phrase in re.findall(r'"([^"]+)"', row[0])]
        self.assertIn('Nothing leaves this machine', phrases)
        for path in PUBLIC:
            text = read(path).lower()
            for phrase in phrases:
                with self.subTest(path=path, phrase=phrase):
                    self.assertNotIn(phrase.lower(), text)

    def test_the_readme_stays_short(self):
        self.assertLess(len(read('README.md').split()), README_WORDS)

    def test_contributing_points_to_the_claims_page(self):
        self.assertIn('must match the [claims page](docs/product/claims.md)', read('CONTRIBUTING.md'))
