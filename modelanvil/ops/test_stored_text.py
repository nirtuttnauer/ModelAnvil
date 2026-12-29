"""Every text column says what happens to its text, and the policy page says the same as the app."""
from pathlib import Path

from django.apps import apps
from django.db import models
from django.test import SimpleTestCase

from modelanvil.ops import stored_text

POLICY = Path(__file__).parents[2] / 'docs/engineering/private-data-policy.md'
FRAMEWORK = {'auth', 'contenttypes', 'sessions', 'admin'}


def text_columns():
    """``app.Model.column`` for every column wide enough for words."""
    for model in apps.get_models():
        if model._meta.app_label in FRAMEWORK:
            continue
        for field in model._meta.concrete_fields:
            wide = isinstance(field, models.CharField) and not field.choices and (field.max_length or 999) >= 32
            if wide or isinstance(field, (models.TextField, models.JSONField, models.BinaryField, models.FileField)):
                yield f'{model._meta.label}.{field.name}'


def listed(columns):
    return [f'{label}.{name}' for label, names in columns.items() for name in names.split()]


class StoredTextTests(SimpleTestCase):
    def test_every_text_column_is_listed_once_with_what_happens_to_it(self):
        named = [name for kind in stored_text.KINDS for name in listed(kind.columns)] + listed(stored_text.TECHNICAL)
        self.assertEqual(len(named), len(set(named)), sorted({name for name in named if named.count(name) > 1}))
        missing, gone = sorted(set(text_columns()) - set(named)), sorted(set(named) - set(text_columns()))
        self.assertFalse(missing, 'New places for text. Add each to a kind in modelanvil/ops/stored_text.py, which says how long it '
                                  'stays and how it is deleted, or to TECHNICAL when it never holds words of a person, app or model.')
        self.assertFalse(gone, 'These columns are gone or renamed. Take them out of modelanvil/ops/stored_text.py.')

    def test_a_new_text_field_is_found(self):
        class Meta:
            app_label = 'core'
        try:
            type('Diary', (models.Model,), {'__module__': __name__, 'Meta': Meta, 'words': models.TextField()})
            self.assertIn('core.Diary.words', set(text_columns()))
        finally:
            del apps.all_models['core']['diary']
            apps.clear_cache()

    def test_what_has_a_limit_is_really_cleaned(self):
        from modelanvil.ops.cleanup import KINDS
        cleaned = [name for kind in stored_text.KINDS for name in kind.cleaned]
        self.assertCountEqual(cleaned, [kind.name for kind in KINDS])
        for kind in stored_text.KINDS:
            self.assertEqual(bool(kind.cleaned), kind.stays in (stored_text.PERIOD, stored_text.WEEK, stored_text.DAYS, stored_text.UNUSED), kind.name)

    def test_the_policy_page_has_a_row_for_every_kind(self):
        page = POLICY.read_text(encoding='utf-8')
        for kind in stored_text.KINDS:
            self.assertEqual(page.count(f'| `{kind.name}` |'), 1, f'{kind.name} needs one row in "What is stored" in {POLICY.name}.')
