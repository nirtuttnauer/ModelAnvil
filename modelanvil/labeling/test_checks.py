"""Check items: a known answer, served first to each person, never settled, and kept out of team totals and exports."""
import json
import tempfile

from django.core.cache import cache
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.core.models import AuditEvent
from modelanvil.core.tenancy import reset_context
from modelanvil.identity.models import ApiKey, Membership, Project, Team, Tenant, User, generate_api_key
from modelanvil.labeling import rooms, suggesting
from modelanvil.labeling.models import LabelAnswer, LabelItem, LabelRoom
from modelanvil.labeling.rooms import Person

ROOMS = "/api/v1/labeling-rooms/"
ITEMS = "/api/v1/labeling-items/"
LOCAL = {"where": "this_computer", "model": "m1", "name": "Small", "receives": []}


@override_settings(ALLOWED_HOSTS=["testserver"])
class CheckTests(TestCase):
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
        self.viewer = self.client_for("Vera", "viewer")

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
        self.assertEqual(response.status_code, status, getattr(response, "data", None) or response.content[:400])
        return getattr(response, "data", None)

    def room(self, texts=(), **data):
        body = {"name": "Mail", "question": "What is this about?", "labels": ["bill", "bug", "other"], **data}
        room = self.ok(self.dana.post(ROOMS, body, format="json"), 201)
        url = f"{ROOMS}{room['room_id']}/"
        if texts:
            self.ok(self.dana.post(url + "items/", {"texts": list(texts)}, format="json"), 201)
        return url

    def room_id(self, url):
        return url.removeprefix(ROOMS).strip("/")

    def get_room(self, url):
        return LabelRoom.all_objects.get(room_id=self.room_id(url))

    def checks(self, url, checks, who=None, status=201):
        return self.ok((who or self.dana).post(url + "checks/", {"checks": checks}, format="json"), status)

    def items(self, url, who=None, **query):
        return self.ok((who or self.dana).get(url + "items/", query))["results"]

    def say(self, who, item, status=200, **value):
        return self.ok(who.post(f"{ITEMS}{item}/answer/", {"value": value}, format="json"), status)

    def next(self, who, url, after=0, skipped=None):
        body = {"after": after}
        if skipped is not None:
            body["skipped"] = skipped
        return self.ok(who.post(url + "next/", body, format="json"))["item"]

    def test_an_engineer_adds_checks_and_they_are_stored_as_text_items(self):
        url = self.room()
        result = self.checks(url, [
            {"text": "  invoice?  ", "value": {"labels": ["bill"]}},
            {"text": "crash", "value": {"labels": ["bug"]}},
        ])
        self.assertEqual((result["added"], result["repeated"], result["refused"]), (2, 0, []))
        rows = self.items(url)
        self.assertEqual([(row["kind"], row["text"], row["is_check"]) for row in rows], [("text", "invoice?", True), ("text", "crash", True)])
        for row in rows:
            self.assertNotIn("check", row)
            self.assertNotIn("check_answer", row)
        stored = list(LabelItem.all_objects.filter(room=self.get_room(url)).order_by("number"))
        self.assertEqual([item.check_answer for item in stored], [{"labels": ["bill"]}, {"labels": ["bug"]}])
        self.assertTrue(all(item.kind == "text" and item.check_answer is not None for item in stored))
        event = AuditEvent.all_objects.get(action="labeling.add_checks", resource_type="label_room", resource_id=self.room_id(url))
        self.assertEqual(event.input_snapshot, {"added": 2})

        # Only an engineer adds checks.
        self.assertEqual(self.omer.post(url + "checks/", {"checks": [{"text": "x", "value": {"labels": ["bill"]}}]}, format="json").status_code, 403)
        self.assertEqual(self.viewer.post(url + "checks/", {"checks": [{"text": "x", "value": {"labels": ["bill"]}}]}, format="json").status_code, 403)

    def test_checks_validate_text_limits_tool_and_expected_answer(self):
        url = self.room()
        bad = [
            "not a list",
            [],
            [{"text": "x", "value": {"labels": ["bill"]}}] * 51,
            ["not an object"],
            [{"value": {"labels": ["bill"]}}],
            [{"text": "", "value": {"labels": ["bill"]}}],
            [{"text": "   ", "value": {"labels": ["bill"]}}],
            [{"text": 5, "value": {"labels": ["bill"]}}],
            [{"text": "x" * 20_001, "value": {"labels": ["bill"]}}],
            [{"text": "x", "value": {"labels": ["bill"]}, "kind": "image"}],
            [{"text": "x"}],
            [{"text": "x", "value": "not an answer"}],
            [{"text": "x", "value": {"labels": ["not-a-label"]}}],
            [{"text": "x", "value": {"labels": ["bill", "bug"]}}],
            [{"text": "x", "value": {"unsure": True}}],
            [{"text": "x", "value": {"labels": ["bill"]}, "extra": True}],
        ]
        for body in bad:
            response = self.dana.post(url + "checks/", {"checks": body}, format="json")
            self.assertEqual(response.status_code, 400, body)
        self.assertEqual(LabelItem.all_objects.filter(room=self.get_room(url)).count(), 0)

        write_url = self.room(tool="write")
        added = self.checks(write_url, [{"text": "say hi", "value": {"text": "  Hello  "}}])
        self.assertEqual(added["added"], 1)
        self.assertEqual(LabelItem.all_objects.get(room=self.get_room(write_url)).check_answer, {"text": "Hello"})
        self.assertEqual(self.dana.post(write_url + "checks/", {"checks": [{"text": "x", "value": {"text": "  "}}]}, format="json").status_code, 400)

        mark_url = self.room(tool="mark", labels=["party"])
        self.checks(mark_url, [{"text": "hello world", "value": {"marks": [{"start": 0, "end": 5, "label": "party"}]}}])
        self.assertEqual(LabelItem.all_objects.get(room=self.get_room(mark_url)).check_answer, {"marks": [{"start": 0, "end": 5, "label": "party"}]})
        for value in ({"marks": [{"start": 0, "end": 99, "label": "party"}]}, {"marks": [{"start": 0, "end": 5, "label": "other"}]}, {"labels": ["party"]}):
            self.assertEqual(self.dana.post(mark_url + "checks/", {"checks": [{"text": "hello world", "value": value}]}, format="json").status_code, 400)

    def test_duplicate_texts_are_skipped_like_other_items(self):
        url = self.room(["same"])
        result = self.checks(url, [
            {"text": "same", "value": {"labels": ["bill"]}},
            {"text": "new", "value": {"labels": ["bug"]}},
        ])
        self.assertEqual((result["added"], result["repeated"]), (1, 1))
        items = {item.text: item for item in LabelItem.all_objects.filter(room=self.get_room(url))}
        self.assertIsNone(items["same"].check_answer)  # an existing ordinary item is not turned into a check
        self.assertEqual(items["new"].check_answer, {"labels": ["bug"]})
        again = self.checks(url, [{"text": "same", "value": {"labels": ["bill"]}}, {"text": "new", "value": {"labels": ["bug"]}}], status=200)
        self.assertEqual((again["added"], again["repeated"]), (0, 2))
        twice = self.checks(url, [{"text": "dup", "value": {"labels": ["bill"]}}, {"text": "dup", "value": {"labels": ["bug"]}}])
        self.assertEqual((twice["added"], twice["repeated"]), (1, 1))
        self.assertEqual(LabelItem.all_objects.get(room=self.get_room(url), text="dup").check_answer, {"labels": ["bill"]})

    def test_checks_come_first_once_per_person_and_after_skipping_works(self):
        url = self.room(["normal"])
        self.checks(url, [{"text": "first check", "value": {"labels": ["bill"]}}, {"text": "second check", "value": {"labels": ["bug"]}}])
        first = self.next(self.omer, url)
        self.assertEqual((first["text"], first["is_check"]), ("first check", True))
        second = self.next(self.omer, url, after=first["number"], skipped=[first["number"]])
        self.assertEqual((second["text"], second["is_check"]), ("second check", True))
        normal = self.next(self.omer, url, after=second["number"], skipped=[first["number"], second["number"]])
        self.assertEqual((normal["text"], normal["is_check"]), ("normal", False))

        # Answering a check keeps it open for teammates, and this person does not get it again.
        self.say(self.omer, first["item_id"], labels=["bug"])
        again = self.next(self.omer, url)
        self.assertEqual(again["item_id"], second["item_id"])
        for_noa = self.next(self.noa, url)
        self.assertEqual((for_noa["item_id"], for_noa["is_check"]), (first["item_id"], True))
        self.assertEqual(LabelItem.all_objects.get(item_id=first["item_id"]).state, "open")

    def test_expected_answer_is_hidden_until_answered_and_result_uses_same(self):
        url = self.room()
        self.checks(url, [{"text": "invoice?", "value": {"labels": ["bill"]}}])
        shown = self.next(self.omer, url)
        self.assertTrue(shown["is_check"])
        self.assertIsNone(shown["check_result"])
        self.assertNotIn("expected", shown)
        self.assertNotIn("check_answer", shown)
        again = self.ok(self.omer.get(f"{ITEMS}{shown['item_id']}/"))
        self.assertIsNone(again["check_result"])
        self.assertNotIn("check_answer", again)

        wrong = self.say(self.omer, shown["item_id"], labels=["bug"])
        self.assertEqual((wrong["state"], wrong["final"], wrong["settled_by"]), ("open", None, ""))
        self.assertEqual(wrong["check_result"], {"correct": False, "expected": {"labels": ["bill"]}})
        right = self.say(self.omer, shown["item_id"], labels=["bill"])
        self.assertEqual(right["check_result"], {"correct": True, "expected": {"labels": ["bill"]}})
        unsure = self.say(self.omer, shown["item_id"], unsure=True)
        self.assertEqual(unsure["check_result"], {"correct": False, "expected": {"labels": ["bill"]}})
        self.assertEqual(unsure["state"], "open")
        # Somebody else still has not seen the expected answer.
        self.assertIsNone(self.ok(self.noa.get(f"{ITEMS}{shown['item_id']}/"))["check_result"])

        write_url = self.room(tool="write")
        self.checks(write_url, [{"text": "pay", "value": {"text": "The bill"}}])
        write_item = self.next(self.noa, write_url)
        self.assertEqual(self.say(self.noa, write_item["item_id"], text="  the   BILL  ")["check_result"],
                         {"correct": True, "expected": {"text": "The bill"}})

        mark_url = self.room(tool="mark", labels=["party"])
        self.checks(mark_url, [{"text": "hello world", "value": {"marks": [{"start": 0, "end": 5, "label": "party"}]}}])
        mark_item = self.next(self.noa, mark_url)
        self.assertTrue(self.say(self.noa, mark_item["item_id"], marks=[{"start": 0, "end": 5, "label": "party"}])["check_result"]["correct"])
        self.assertFalse(self.say(self.noa, mark_item["item_id"], marks=[])["check_result"]["correct"])

    def test_answering_checks_never_settles_or_enters_together_or_suggestions(self):
        url = self.room(tool="choose", labels=["bill", "bug"], answers_needed=1)
        self.checks(url, [{"text": "check me", "value": {"labels": ["bill"]}}])
        self.ok(self.dana.post(url + "items/", {"texts": ["normal"]}, format="json"), 201)
        rows = {row["text"]: row for row in self.items(url)}
        check, normal = rows["check me"], rows["normal"]
        self.say(self.omer, check["item_id"], labels=["bill"])
        self.say(self.noa, check["item_id"], labels=["bill"])
        stored = LabelItem.all_objects.get(item_id=check["item_id"])
        self.assertEqual((stored.state, stored.final, stored.settled_by), ("open", None, ""))
        self.assertEqual(self.ok(self.dana.get(url))["progress"], {"items": 1, "settled": 0, "talk": 0, "checks": 1})
        self.assertEqual(self.omer.post(f"{ITEMS}{check['item_id']}/decide/", {"value": {"labels": ["bill"]}}, format="json").status_code, 400)
        self.assertEqual(self.ok(self.noa.post(f"{ITEMS}{check['item_id']}/undecide/"))["state"], "open")
        self.assertEqual(rooms.settled(self.get_room(url)).count(), 0)

        # A round together never picks a check, even one with a lower number than every ordinary item.
        live = self.ok(self.dana.post(url + "together/", {"step": "start"}, format="json"))["together"]
        self.assertEqual(live["item"], str(normal["item_id"]))
        only_checks = self.room()
        self.checks(only_checks, [{"text": "just a check", "value": {"labels": ["bill"]}}])
        self.assertEqual(self.dana.post(only_checks + "together/", {"step": "start"}, format="json").status_code, 409)

        # Suggestions skip checks completely.
        room = self.get_room(url)
        self.assertEqual(suggesting.able(room), "")
        suggesting.start(room, LOCAL)
        room.refresh_from_db()
        waiting = suggesting.waiting(room, suggesting.basis(room), suggesting.corrections(room))
        self.assertEqual([item.item_id for item in waiting], [normal["item_id"]])
        prompts = []

        def ask(messages, max_tokens):
            prompts.append(messages[-1]["content"])
            return "1"

        made = suggesting.work(room, Person("u1", "u1"), ask, seconds=60)
        self.assertEqual(made, 1)
        self.assertTrue(all("check me" not in prompt for prompt in prompts))
        room.refresh_from_db()
        stored = LabelItem.all_objects.get(item_id=check["item_id"])
        self.assertEqual((stored.suggestion, stored.doubt), (None, 0))
        check_only = self.room()
        self.checks(check_only, [{"text": "only", "value": {"labels": ["bill"]}}])
        self.assertEqual(suggesting.able(self.get_room(check_only)), "none")

    def test_checks_are_out_of_report_exports_and_examples(self):
        url = self.room(["normal bill", "normal bug"])
        self.checks(url, [{"text": "check bill", "value": {"labels": ["bill"]}}])
        rows = {row["text"]: row["item_id"] for row in self.items(url)}
        for text, label in (("normal bill", "bill"), ("normal bug", "bug")):
            self.say(self.omer, rows[text], labels=[label])
            self.say(self.noa, rows[text], labels=[label])
        check = rows["check bill"]
        self.say(self.omer, check, labels=["bill"])
        self.say(self.noa, check, labels=["bill"])

        room = self.get_room(url)
        progress = self.ok(self.dana.get(url))["progress"]
        self.assertEqual((progress["items"], progress["settled"], progress["talk"], progress["checks"]), (2, 2, 0, 1))
        report = self.ok(self.dana.get(url + "report/"))
        self.assertEqual((report["compared"], report["matched"], report["mixed_up"]), (2, 2, []))
        people = {one["name"]: one for one in report["people"]}
        self.assertEqual((people["Omer"]["answers"], people["Omer"]["checks_answered"], people["Omer"]["checks_correct"]), (2, 1, 1))
        self.assertEqual((people["Noa"]["answers"], people["Noa"]["checks_answered"], people["Noa"]["checks_correct"]), (2, 1, 1))
        self.assertEqual(report["checks"], {"total": 1, "answered": 2, "correct": 2})
        self.assertEqual({one["label"]: one["items"] for one in report["labels"]}, {"bill": 1, "bug": 1, "other": 0})

        # Latest answer counts: changing the check answer wrong lowers that person's score.
        changed_answer = self.say(self.omer, check, labels=["bug"])
        self.assertFalse(changed_answer["check_result"]["correct"])
        changed = self.ok(self.dana.get(url + "report/"))
        people = {one["name"]: one for one in changed["people"]}
        self.assertEqual((people["Omer"]["checks_correct"], changed["checks"]["correct"]), (0, 1))

        # Exports and examples hold settled ordinary items only.
        lines = [json.loads(line) for line in self.dana.get(url + "export/").content.decode().splitlines()]
        self.assertEqual([line["text"] for line in lines], ["normal bill", "normal bug"])
        csv = self.dana.get(url + "export/", {"as": "csv"}).content.decode()
        self.assertIn("normal bill", csv)
        self.assertNotIn("check bill", csv)
        self.assertEqual([item.text for item in rooms.settled(room)], ["normal bill", "normal bug"])
        made = self.ok(self.dana.post(url + "examples/"), 201)
        self.assertEqual(made["rows"], 2)

        only_checks = self.room()
        self.checks(only_checks, [{"text": "only check", "value": {"labels": ["bill"]}}])
        self.assertEqual(self.dana.get(only_checks + "export/").status_code, 409)
        self.assertEqual(self.dana.post(only_checks + "examples/").status_code, 409)
        self.assertEqual(self.ok(self.dana.get(only_checks))["trainable"], "none")

    def test_another_project_cannot_add_checks_to_a_room(self):
        url = self.room()
        other = self.client_for("Gil", "engineer", self.new_project("two"))
        response = other.post(url + "checks/", {"checks": [{"text": "x", "value": {"labels": ["bill"]}}]}, format="json")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(LabelItem.all_objects.filter(room=self.get_room(url)).count(), 0)
        self.checks(url, [{"text": "x", "value": {"labels": ["bill"]}}])
        item = LabelItem.all_objects.get(room=self.get_room(url))
        self.assertEqual(other.get(f"{ITEMS}{item.item_id}/").status_code, 404)
        self.assertEqual(other.post(f"{ITEMS}{item.item_id}/answer/", {"value": {"labels": ["bug"]}}, format="json").status_code, 404)
        self.assertFalse(LabelAnswer.all_objects.exists())
