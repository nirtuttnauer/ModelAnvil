"""Labeling rooms: every kind of data, answers kept apart until given, agreement, the round together, and taking labels out."""
import base64
import json
import tempfile
from datetime import timedelta
from unittest.mock import patch

from django.core.cache import cache
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase, override_settings
from django.utils import timezone
from rest_framework.test import APIClient

from modelanvil.artifacts.models import Artifact, Dataset
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Membership, Project, Team, Tenant, User, generate_api_key
from modelanvil.labeling import answers, svg
from modelanvil.labeling.bringing_in import media_type
from modelanvil.labeling.models import LabelAnswer, LabelItem, LabelRoom
from modelanvil.live.models import LiveChange

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><g><rect width="4" height="4"/><circle r="2"/></g></svg>'
MP4 = b"\0\0\0\x18ftypisom" + bytes(4000)
MP3 = b"ID3\x04" + bytes(400)
ROOMS = "/api/v1/labeling-rooms/"
ITEMS = "/api/v1/labeling-items/"


class SvgTests(SimpleTestCase):
    def test_scripts_links_and_outside_addresses_are_dropped(self):
        raw = (b'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" onload="alert(1)">'
               b'<script>alert(1)</script><style>@import "https://example.invalid/x.css";</style><foreignObject><body onclick="x()">hi</body></foreignObject>'
               b'<a xlink:href="javascript:alert(1)"><rect width="1" height="1" onclick="alert(2)" fill="url(https://example.invalid/a)"/></a>'
               b'<image href="https://example.invalid/pixel.png"/><use href="https://example.invalid/a.svg#b"/>'
               b'<animate attributeName="href" to="javascript:alert(1)"/></svg>')
        clean, parts = svg.clean(raw)
        for gone in ("script", "alert", "onload", "onclick", "example.invalid", "foreignObject", "javascript", "<animate", "@import"):
            self.assertNotIn(gone, clean)
        self.assertIn("<rect", clean)
        self.assertGreaterEqual(parts, 1)

    def test_every_shape_and_group_gets_a_number(self):
        clean, parts = svg.clean(SVG)
        self.assertEqual(parts, 3)
        self.assertTrue(all(f'data-part="{number}"' in clean for number in (1, 2, 3)))

    def test_what_is_not_a_drawing_is_refused(self):
        bomb = b'<!DOCTYPE svg [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><svg xmlns="http://www.w3.org/2000/svg"><text>&b;</text></svg>'
        for raw in (b"<html></html>", b"<svg", bomb):
            with self.assertRaises(svg.SvgRefused):
                svg.clean(raw)


class SameTests(SimpleTestCase):
    def test_marks_match_by_label_and_place(self):
        box = {"x": 0.1, "y": 0.1, "w": 0.4, "h": 0.4, "label": "cat"}
        near, far = {**box, "x": 0.13}, {**box, "x": 0.5}
        self.assertTrue(answers.same({"marks": [box]}, {"marks": [near]}))
        self.assertFalse(answers.same({"marks": [box]}, {"marks": [far]}))
        self.assertFalse(answers.same({"marks": [box]}, {"marks": [{**near, "label": "dog"}]}))
        self.assertFalse(answers.same({"marks": [box]}, {"marks": [near, far]}))
        self.assertTrue(answers.same({"marks": []}, {"marks": []}))
        moment = {"from": 3, "to": 3, "label": "goal"}
        self.assertTrue(answers.same({"marks": [moment]}, {"marks": [{**moment, "from": 3.4, "to": 3.4}]}))

    def test_nobody_agrees_on_cannot_tell(self):
        self.assertFalse(answers.all_same([{"unsure": True}, {"unsure": True}]))
        self.assertFalse(answers.all_same([{"unsure": True}]))
        self.assertTrue(answers.all_same([{"text": "Two  words"}, {"text": "two words"}]))

    def test_the_kind_is_read_from_the_bytes(self):
        self.assertEqual([media_type(head) for head in (PNG, MP4, MP3, b"hello")],
                         [("image", "image/png"), ("video", "video/mp4"), ("audio", "audio/mpeg"), None])


@override_settings(ALLOWED_HOSTS=["testserver"])
class RoomTests(TestCase):
    def setUp(self):
        reset_context()
        cache.clear()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        settings = override_settings(ARTIFACT_ROOT=folder.name)
        settings.enable()
        self.addCleanup(settings.disable)
        self.tenant = Tenant.objects.create(slug="label", name="Label")
        self.team = Team.all_objects.create(tenant_id=self.tenant.pk, name="Team", slug="team")
        self.project = self.new_project("one")
        self.dana, self.omer, self.noa = (self.client_for(name, role) for name, role in (("Dana", "engineer"), ("Omer", "reviewer"), ("Noa", "reviewer")))

    def new_project(self, slug):
        return Project.all_objects.create(tenant_id=self.tenant.pk, team=self.team, name=slug, slug=slug)

    def client_for(self, name, role, project=None):
        user = User.objects.create(email=f"{name.lower()}@example.invalid", name=name)
        Membership.objects.create(tenant=self.tenant, user=user, role=role)
        secret, hashed = generate_api_key()
        ApiKey.objects.create(tenant=self.tenant, role=role, created_by=user, name=name, secret_hash=hashed)
        client = APIClient()
        client.credentials(HTTP_AUTHORIZATION="Bearer " + secret, HTTP_X_PROJECT_ID=str((project or self.project).pk))
        return client

    def ok(self, response, status=200):
        self.assertEqual(response.status_code, status, getattr(response, "data", None))
        return getattr(response, "data", None)

    def room(self, texts=(), **data):
        body = {"name": "Mail", "question": "What is this about?", "labels": ["bill", "bug", "other"], **data}
        room = self.ok(self.dana.post(ROOMS, body, format="json"), 201)
        url = f"{ROOMS}{room['room_id']}/"
        if texts:
            self.ok(self.dana.post(url + "items/", {"texts": list(texts)}, format="json"), 201)
        return url

    def upload(self, url, *files, **data):
        return self.dana.post(url + "items/", {"files": [SimpleUploadedFile(name, raw) for name, raw in files], **data}, format="multipart")

    def items(self, url, who=None, **query):
        return self.ok((who or self.dana).get(url + "items/", query))["results"]

    def say(self, who, item, status=200, **value):
        return self.ok(who.post(f"{ITEMS}{item}/answer/", {"value": value}, format="json"), status)

    def next(self, who, url, after=0):
        return self.ok(who.post(url + "next/", {"after": after}, format="json"))["item"]

    def together(self, who, url, step, item="", status=200):
        return self.ok(who.post(url + "together/", {"step": step, "item": str(item)}, format="json"), status)

    # Bringing data in

    def test_one_drop_takes_every_kind_of_file(self):
        url = self.room()
        result = self.ok(self.upload(url, ("cat.png", PNG), ("logo.svg", SVG), ("clip.mp4", MP4), ("call.mp3", MP3), ("mail.csv", b"id,text\n1,Hello\n2,Bye\n"),
                                     ("odd.bin", b"\0\x01\x02\xff\xfe"), ("again.png", PNG)), 201)
        self.assertEqual((result["added"], result["repeated"]), (6, 1))
        self.assertEqual([one["name"] for one in result["refused"]], ["odd.bin"])
        self.assertEqual([item["kind"] for item in self.items(url)], ["image", "svg", "video", "audio", "text", "text"])

    def test_the_text_column_is_found_or_chosen(self):
        url = self.room()
        self.assertEqual(self.ok(self.upload(url, ("a.csv", "מזהה,הודעה\n1,שלום לכולם\n".encode())), 201)["column"], "הודעה")
        self.assertEqual(self.ok(self.upload(url, ("b.csv", b"text,note\nfirst,second\n"), column="note"), 201)["column"], "note")
        self.assertEqual([item["text"] for item in self.items(url)], ["שלום לכולם", "second"])

    def test_a_drawing_shows_as_a_small_picture_of_its_cleaned_text(self):
        url = self.room()
        self.ok(self.upload(url, ("logo.svg", SVG.replace(b"<g>", b"<script>alert(1)</script><g>")), ("a.txt", b"hello")), 201)
        drawing, text = self.items(url)
        self.assertIsNone(text["media"])
        seen = APIClient().get(drawing["media"])
        self.assertEqual((seen.status_code, seen["Content-Type"]), (200, "image/svg+xml; charset=utf-8"))
        self.assertNotIn(b"script", seen.content)
        self.assertIn("sandbox", seen["Content-Security-Policy"])
        self.assertEqual(seen["X-Content-Type-Options"], "nosniff")

    def test_media_opens_by_a_signed_address_and_in_parts(self):
        url = self.room()
        self.ok(self.upload(url, ("clip.mp4", MP4)), 201)
        address = self.next(self.omer, url)["media"]
        anonymous = APIClient()
        whole = anonymous.get(address)
        self.assertEqual((whole.status_code, b"".join(whole.streaming_content)), (200, MP4))
        self.assertIn("sandbox", whole["Content-Security-Policy"])
        part = anonymous.get(address, HTTP_RANGE="bytes=4-11")
        self.assertEqual((part.status_code, b"".join(part.streaming_content), part["Content-Range"]), (206, MP4[4:12], f"bytes 4-11/{len(MP4)}"))
        last = anonymous.get(address, HTTP_RANGE="bytes=-5")
        self.assertEqual(len(b"".join(last.streaming_content)), 5)
        self.assertEqual(anonymous.get(address, HTTP_RANGE="bytes=99999-").status_code, 416)
        self.assertEqual(anonymous.get(address[:-3] + "xx/").status_code, 404)
        with patch("modelanvil.labeling.media.time.time", return_value=(timezone.now() + timedelta(hours=3)).timestamp()):
            self.assertEqual(anonymous.get(address).status_code, 404)

    # Answering

    def test_teammates_get_different_items_and_do_not_see_answers_first(self):
        url = self.room(["one", "two"], answers_needed=2)
        first, second = self.next(self.omer, url), self.next(self.noa, url)
        self.assertEqual((first["number"], second["number"]), (1, 1))  # two answers are wanted, so both may have it
        self.say(self.omer, first["item_id"], labels=["bill"])
        waiting = self.ok(self.noa.get(f"{ITEMS}{first['item_id']}/"))
        self.assertEqual([(one["name"], one["value"]) for one in waiting["answers"]], [("Omer", None)])
        done = self.say(self.noa, first["item_id"], labels=["bill"])
        self.assertEqual((done["state"], done["final"]), ("agreed", {"labels": ["bill"]}))
        single = self.room(["one", "two"])
        self.assertNotEqual(self.next(self.omer, single)["number"], self.next(self.noa, single)["number"])

    def test_different_answers_wait_for_a_talk_and_a_decision(self):
        url = self.room(["one"], answers_needed=2)
        item = self.items(url)[0]["item_id"]
        self.ok(self.dana.post(f"{ITEMS}{item}/decide/", {"value": {"labels": ["bug"]}}, format="json"), 409)
        self.say(self.omer, item, labels=["bill"])
        self.assertEqual(self.say(self.noa, item, labels=["bug"])["state"], "talk")
        self.ok(self.noa.post(f"{ITEMS}{item}/comments/", {"text": "A refund is a bill", "guide": True}, format="json"))
        self.assertEqual(self.ok(self.omer.get(url))["decisions"], [{"text": "A refund is a bill", "item": 1, "by": "Noa"}])
        decided = self.ok(self.noa.post(f"{ITEMS}{item}/decide/", {"value": {"labels": ["bill"]}}, format="json"))
        self.assertEqual((decided["state"], decided["settled_by"]), ("decided", "Noa"))
        report = self.ok(self.dana.get(url + "report/"))
        self.assertEqual((report["compared"], report["matched"], report["mixed_up"]), (1, 0, [{"labels": ["bill", "bug"], "times": 1}]))
        self.assertEqual(self.ok(self.noa.post(f"{ITEMS}{item}/undecide/"))["state"], "talk")

    def test_changing_an_answer_after_the_talk_keeps_the_first_one_for_the_report(self):
        url = self.room(["one"], answers_needed=2)
        item = self.items(url)[0]["item_id"]
        self.say(self.omer, item, labels=["bill"])
        self.say(self.noa, item, labels=["bug"])
        self.assertEqual(self.say(self.noa, item, labels=["bill"])["state"], "agreed")
        self.assertEqual(self.ok(self.dana.get(url + "report/"))["matched"], 0)

    def test_answers_that_do_not_fit_the_item_are_refused(self):
        url = self.room(["שלום 😀 עולם"], tool="mark", labels=["name"])
        item = self.items(url)[0]["item_id"]
        for value in ({"marks": [{"start": 0, "end": 99, "label": "name"}]}, {"marks": [{"start": 0, "end": 2, "label": "other"}]}, {"labels": ["name"]}, "x"):
            self.assertEqual(self.omer.post(f"{ITEMS}{item}/answer/", {"value": value}, format="json").status_code, 400)
        self.say(self.omer, item, marks=[{"start": 5, "end": 6, "label": "name"}])  # one emoji is one character

    # Together

    def test_a_round_together_hides_answers_then_shows_them_all_at_once(self):
        url = self.room(["one", "two"])
        live = self.together(self.dana, url, "start")["together"]
        self.together(self.omer, url, "here")
        item = live["item"]
        mine = self.say(self.dana, item, labels=["bill"])
        self.assertEqual((mine["state"], mine["mine"]), ("open", {"labels": ["bill"]}))
        waiting = self.together(self.omer, url, "here")["together"]
        self.assertEqual((waiting["phase"], [(one["name"], one["answered"]) for one in waiting["people"]]), ("answer", [("Dana", True), ("Omer", False)]))
        shown = self.say(self.omer, item, labels=["bug"])
        self.assertEqual((shown["state"], [one["value"] for one in shown["answers"]]), ("talk", [{"labels": ["bill"]}, {"labels": ["bug"]}]))
        self.assertEqual(self.say(self.omer, item, labels=["bill"])["state"], "agreed")
        moved = self.together(self.dana, url, "next", item)["together"]
        self.assertEqual((moved["phase"], moved["done"]), ("answer", 1))
        # Omer presses "next" on the old screen a moment later: nothing is skipped.
        self.assertEqual(self.together(self.omer, url, "next", item)["together"]["item"], moved["item"])
        self.say(self.dana, moved["item"], labels=["other"])
        self.say(self.omer, moved["item"], labels=["other"])
        self.assertIsNone(self.together(self.dana, url, "next", moved["item"])["together"])
        self.together(self.dana, url, "start", status=409)

    def test_somebody_who_closed_the_screen_does_not_hold_the_round(self):
        url = self.room(["one"])
        item = self.together(self.dana, url, "start")["together"]["item"]
        self.together(self.omer, url, "here")
        self.say(self.dana, item, labels=["bill"])
        room = LabelRoom.all_objects.get()
        person = next(key for key, one in room.together["people"].items() if one["name"] == "Omer")
        room.together["people"][person]["seen"] = (timezone.now() - timedelta(minutes=1)).isoformat()
        room.save()
        after = self.together(self.dana, url, "here")
        self.assertEqual((after["together"]["phase"], after["progress"]["settled"]), ("talk", 1))

    def test_screens_saying_they_are_here_are_not_news(self):
        url = self.room(["one"])
        self.together(self.dana, url, "start")
        LiveChange.objects.all().delete()
        self.together(self.dana, url, "here")
        self.next(self.noa, url)
        self.assertFalse(LiveChange.objects.exists())
        self.together(self.omer, url, "here")
        self.assertEqual(LiveChange.objects.count(), 1)

    # Taking labels out

    def test_settled_labels_become_files_and_examples(self):
        url = self.room(["=1+1", "crash"])
        self.assertEqual(self.dana.get(url + "export/").status_code, 409)
        for number, label in enumerate(("bill", "bug")):
            self.say(self.omer, self.items(url)[number]["item_id"], labels=[label])
        lines = [json.loads(line) for line in self.dana.get(url + "export/").content.decode().splitlines()]
        self.assertEqual([(line["text"], line["labels"]) for line in lines], [("=1+1", ["bill"]), ("crash", ["bug"])])
        self.assertIn("'=1+1", self.dana.get(url + "export/", {"as": "csv"}).content.decode())
        made = self.ok(self.dana.post(url + "examples/"), 201)
        self.assertEqual((made["rows"], made["left_out"]), (2, 0))
        self.ok(self.dana.post(ROOMS, {"name": "Mail", "question": "?", "labels": ["a", "b"]}, format="json"), 201)
        self.ok(self.upload(url, ("more.txt", b"new line\n")), 201)
        self.say(self.omer, self.items(url)[2]["item_id"], labels=["other"])
        again = self.ok(self.dana.post(url + "examples/"), 201)
        self.assertEqual((again["dataset_id"], again["rows"], Dataset.all_objects.count()), (made["dataset_id"], 3, 1))

    def test_boxes_on_images_come_out_in_pixels(self):
        url = self.room(tool="mark", labels=["cat"])
        self.ok(self.upload(url, ("cat.png", PNG)), 201)
        item = self.items(url)[0]["item_id"]
        box = {"x": 0.25, "y": 0.5, "w": 0.5, "h": 0.25, "label": "cat"}
        self.ok(self.omer.post(f"{ITEMS}{item}/answer/", {"value": {"marks": [box]}, "size": [400, 200]}, format="json"))
        coco = json.loads(self.dana.get(url + "export/", {"as": "coco"}).content)
        self.assertEqual(coco["annotations"][0]["bbox"], [100.0, 100.0, 200.0, 50.0])
        self.assertEqual(self.ok(self.dana.get(url))["trainable"], "answers")
        self.assertEqual(self.dana.post(url + "examples/").status_code, 409)

    # Who may do what

    def test_deleting_a_room_deletes_its_files(self):
        url = self.room()
        self.ok(self.upload(url, ("cat.png", PNG)), 201)
        address = self.items(url)[0]["media"]
        self.assertEqual(self.omer.delete(url).status_code, 403)
        self.assertEqual(self.dana.delete(url).status_code, 204)
        self.assertEqual((LabelItem.all_objects.count(), LabelAnswer.all_objects.count()), (0, 0))
        self.assertFalse(Artifact.all_objects.filter(state="committed").exists())
        self.assertEqual(APIClient().get(address).status_code, 404)

    def test_another_project_cannot_reach_a_room(self):
        url = self.room(["one"])
        item = self.items(url)[0]["item_id"]
        other = self.client_for("Gil", "engineer", self.new_project("two"))
        self.assertEqual(self.ok(other.get(ROOMS))["results"], [])
        self.assertEqual({other.get(url).status_code, other.get(f"{ITEMS}{item}/").status_code, other.post(url + "next/", {}, format="json").status_code,
                          other.post(f"{ITEMS}{item}/answer/", {"value": {"labels": ["bug"]}}, format="json").status_code}, {404})

    def test_labels_in_use_cannot_be_removed(self):
        url = self.room(["one"])
        self.say(self.omer, self.items(url)[0]["item_id"], labels=["bug"])
        self.assertEqual(self.dana.patch(url, {"labels": ["bill", "other"]}, format="json").status_code, 400)
        self.assertEqual(self.ok(self.dana.patch(url, {"labels": ["bill", "bug", "other", "spam"]}, format="json"))["labels"][-1], "spam")
        self.assertEqual(self.dana.patch(url, {"tool": "write"}, format="json").status_code, 400)
        self.assertEqual(self.dana.post(ROOMS, {"name": "x", "question": "?", "labels": ["only"]}, format="json").status_code, 400)
