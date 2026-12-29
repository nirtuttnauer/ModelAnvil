import hashlib
import csv
import io
import json
import zipfile

from django.test import SimpleTestCase
from contracts.validate import validate_envelope
from modelanvil.data.publication import prepare_source
from modelanvil.data.source_import import extract_source


def docx(xml):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml)
    return buffer.getvalue()


class SourceImportTests(SimpleTestCase):
    def test_csv_and_json_preserve_exact_text_locations_hashes_and_groups(self):
        fixtures = [("csv", b'body,group\n"First, sample",shared\n"Second\nline",shared\n', "record/1"),
                    ("json", json.dumps([{"body": "First, sample", "group": "shared", "other": None},
                                         {"body": "Second\nline", "group": "shared"}]).encode(), "/0")]
        for fmt, raw, location in fixtures:
            rows = extract_source(raw, source_format=fmt, text_field="body", group_field="group")
            self.assertEqual(rows, extract_source(raw, source_format=fmt, text_field="body", group_field="group"))
            self.assertEqual([r["blocks"][0]["text"] for r in rows], ["First, sample", "Second\nline"])
            self.assertEqual({r["source_group_id"] for r in rows}, {"shared"})
            self.assertEqual(rows[0]["blocks"][0]["location"]["source_path"], location)
            for row in rows:
                validate_envelope(row)
                self.assertEqual(row["provenance"]["source_snapshot_ref"], "sha256:" + hashlib.sha256(raw).hexdigest())
                self.assertEqual(row["provenance"]["content_sha256"], hashlib.sha256(row["blocks"][0]["text"].encode()).hexdigest())

    def test_records_without_a_group_field_are_groups_of_their_own(self):
        records = ["First message", "Second message", "  first   MESSAGE "]
        sources = {"csv": ("text\n" + "\n".join(records)).encode(), "json": json.dumps([{"text": text} for text in records]).encode()}
        for fmt, raw in sources.items():
            groups = [row["source_group_id"] for row in extract_source(raw, source_format=fmt, split_records=True)]
            self.assertEqual(groups[0], groups[2], "the same text stays together")
            self.assertEqual(len(set(groups)), 2)
            whole = {row["source_group_id"] for row in extract_source(raw, source_format=fmt)}
            self.assertEqual(len(whole), 1, "a recipe still protects the whole file")

    def test_a_file_of_records_is_divided_between_the_splits(self):
        for seed in range(12):
            raw = ("text\n" + "\n".join(f"File {seed} message {n}" for n in range(1000))).encode()
            with self.subTest(seed=seed):
                counts = {name: len(ids) for name, ids in prepare_source(raw, source_format="csv")[0]["split_manifest"].items()}
                self.assertEqual(sum(counts.values()), 1000)
                self.assertTrue(700 < counts["train"] < 900 and counts["validation"] > 50 and counts["test"] > 50, counts)

    def test_a_source_always_keeps_something_to_train_on(self):
        # Chance sent about one whole file in five to a held-out split.
        moved = 0
        for number in range(40):
            text = f"Page {number} of the handbook"
            for raw, options in [(f"text\n{text}\n{text} again\n".encode(), {"source_format": "csv", "split_seed": str(number), "validation_percent": 45, "test_percent": 45}),
                                 (f"text,team\n{text},a\n{text} again,a\n".encode(), {"source_format": "csv", "group_field": "team", "split_seed": str(number)}),
                                 (docx('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                                       f'<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>'), {"source_format": "docx", "chunk_characters": 32}),
                                 (json.dumps(extract_source(f"text\n{text}\n".encode(), source_format="csv")[0]).encode(), {"source_format": "jsonl"})]:
                with self.subTest(number=number, source=options["source_format"]):
                    prepared = prepare_source(raw, **options)[0]
                    self.assertTrue(prepared["split_manifest"]["train"])
                    if prepared["source_group_count"] == 1:
                        self.assertEqual(len(prepared["split_manifest"]["train"]), prepared["row_count"])
                    digest = hashlib.sha256(json.dumps(prepared["recipe"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
                    self.assertEqual(prepared["recipe_digest"], digest)
                    moved += "too_small_to_divide" in prepared["recipe"]
        self.assertGreater(moved, 5, "chance picked a held-out split for some of them")

    def test_default_group_protects_whole_source_and_docx_extracts_body_table_text(self):
        raw = docx('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                   '<w:p><w:r><w:t>First</w:t><w:tab/><w:t>line</w:t><w:br/><w:t>next</w:t></w:r></w:p>'
                   '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Table cell</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
                   '</w:body></w:document>')
        rows = extract_source(raw, source_format="docx")
        self.assertEqual([r["blocks"][0]["text"] for r in rows], ["First\tline\nnext", "Table cell"])
        self.assertEqual(len({r["source_group_id"] for r in rows}), 1)
        self.assertEqual(rows[1]["provenance"]["source_record_key"], "word/document.xml/paragraph/2")
        for row in rows:
            validate_envelope(row)

    def test_malformed_or_ambiguous_records_never_produce_samples(self):
        cases = [("csv", b'text,text\na,b\n'), ("csv", b'text,group\na\n'), ("csv", b'text\na,b\n'),
                 ("csv", b'text\n"unclosed'), ("json", b'[{"text":"a","text":"b"}]'),
                 ("json", b'[{"text":"a","bad":NaN}]'), ("json", b'{"text":"a"}'),
                 ("json", b'[{"text":4}]'), ("json", b'[{"text":" "}]'), ("json", b'[]'),
                 ("docx", b'not a zip'), ("docx", docx('<!DOCTYPE doc [<!ENTITY e "EXPANDED">]><doc>&e;</doc>')),
                 ("docx", docx('<!DOCTYPE doc [<!ENTITY e "EXPANDED">]><doc>&e;</doc>'.encode('utf-16')))]
        for fmt, raw in cases:
            with self.subTest(format=fmt, raw=raw[:30]):
                with self.assertRaises((ValueError, zipfile.BadZipFile, csv.Error)):
                    extract_source(raw, source_format=fmt)

    def test_row_limit_and_missing_group_are_rejected(self):
        for raw, options in [(json.dumps([{"text": "a"}] * 10001).encode(), {}),
                             (b'[{"text":"a"}]', {"group_field": "missing"})]:
            with self.assertRaises(ValueError):
                extract_source(raw, source_format="json", **options)

    def test_docx_uncompressed_size_is_checked_before_xml_expansion(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("word/document.xml", "x" * (16 * 1024 * 1024 + 1))
        self.assertLess(len(buffer.getvalue()), 100000)
        with self.assertRaisesRegex(ValueError, "archive exceeds"):
            extract_source(buffer.getvalue(), source_format="docx")
