"""A model's suggestions: what it is told, when it counts as sure, who sees what when, and what never happens."""
import re
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings
from rest_framework.test import APIClient

from modelanvil.agent_access.tools import ToolError
from modelanvil.artifacts.models import DatasetRevision
from modelanvil.builds import own_data, teachers
from modelanvil.api.resource_inspection import prepared_manifest
from modelanvil.labeling import suggesting
from modelanvil.labeling.models import LabelAnswer, LabelItem, LabelRoom
from modelanvil.labeling.rooms import Person
from modelanvil.labeling.test_labeling import ROOMS, RoomTests as Base

LOCAL = {"where": "this_computer", "model": "m1", "name": "Small", "receives": []}


def model(rule):
    """An ``ask`` that finds the item in the prompt, lets ``rule`` pick a label by name and answers with its number."""
    def ask(messages, max_tokens):
        said = messages[-1]["content"]
        numbers = {name: number for number, name in re.findall(r"^(\d+)\. (.+)$", said.split("Labels:\n")[1].split("\n\n")[0], re.MULTILINE)}
        picked = rule(said.rsplit("Item: ", 1)[1].rsplit("\nAnswer:", 1)[0], numbers)
        return numbers.get(picked, picked)
    return ask


def about(text, numbers):
    return "bill" if "invoice" in text else "bug"


class ReadTests(SimpleTestCase):
    def read(self, reply, tool="choose", several=False, text="the red cat and the red dog"):
        return suggesting.read(LabelRoom(tool=tool, several=several, labels=["a", "b", "c"]), LabelItem(kind="text", text=text), reply, ["c", "b", "a"])

    def test_numbers_follow_the_order_the_model_saw(self):
        self.assertEqual(self.read("1"), {"labels": ["c"]})
        self.assertEqual(self.read("<think>maybe 2</think>\n3."), {"labels": ["a"]})
        self.assertEqual(self.read("b"), {"labels": ["b"]})
        self.assertEqual(self.read("3, 1", several=True), {"labels": ["a", "c"]})
        for nothing in ("", "9", "I can't tell", "<think>1"):
            self.assertIsNone(self.read(nothing), nothing)

    def test_marks_are_found_by_their_words(self):
        reply = 'Here: [{"text": "red", "label": 1}, {"text": "red", "label": 1}, {"text": "not there", "label": 2}]'
        self.assertEqual(self.read(reply, tool="mark"), {"marks": [{"start": 4, "end": 7, "label": "c"}, {"start": 20, "end": 23, "label": "c"}]})
        self.assertEqual(self.read("[]", tool="mark"), {"marks": []})
        for nothing in ("none", '[{"text": "blue", "label": 1}]', "[1, 2"):
            self.assertIsNone(self.read(nothing, tool="mark"), nothing)


class LikenessTests(SimpleTestCase):
    def test_a_long_text_of_another_kind_stands_apart_even_in_a_small_group(self):
        texts = ["חויבתי פעמיים על אותה הזמנה", "חויבתי פעמיים החודש, אפשר לבדוק?", "שוב חויבתי פעמיים על המנוי", "חויבתי על הזמנה שביטלתי", "חויבתי על מנוי שלא ביקשתי",
                 "חויבתי, ואז הכלב אכל את הקבלה ורואה החשבון שלי יצא לחופשה ארוכה ביוון"]
        like = suggesting._likeness([suggesting._shape(text) for text in texts])
        middle = sorted(like)[len(like) // 2]
        self.assertEqual([value < middle * suggesting.ODD for value in like], [False] * 5 + [True], like)


class SuggestTests(Base):
    def setUp(self):
        super().setUp()
        hidden = patch.object(suggesting, "checked", lambda item: item.text.startswith("checked"))
        hidden.start()
        self.addCleanup(hidden.stop)

    def get_room(self, url):
        return LabelRoom.all_objects.get(room_id=url.removeprefix(ROOMS).strip("/"))

    def suggest(self, url, rule=about, by="u1"):
        room = self.get_room(url)
        if not room.helper:
            suggesting.start(room, LOCAL)
        room.refresh_from_db()
        return suggesting.work(room, Person(by, by), model(rule), seconds=60)

    def test_a_suggestion_is_marked_and_a_person_still_answers(self):
        url = self.room(["invoice 1", "crash"])
        self.assertEqual(self.suggest(url), 2)
        item = self.next(self.omer, url)
        self.assertEqual((item["state"], item["mine"], item["suggestion"]), ("open", None, {"value": {"labels": ["bill"]}, "sure": True, "by": "Small"}))
        self.assertEqual(self.ok(self.dana.get(url))["progress"]["settled"], 0)
        self.say(self.omer, item["item_id"], labels=["other"])
        answer = LabelAnswer.all_objects.get()
        self.assertEqual((answer.led, answer.value), (True, {"labels": ["other"]}))

    def test_what_changes_with_the_order_of_the_labels_is_unsure_and_comes_first(self):
        url = self.room(["invoice 1", "crash", "hello", "well"])
        # says "1" whatever the first label is
        self.suggest(url, lambda text, numbers: "1" if text in ("hello", "well") else about(text, numbers))
        first = self.next(self.omer, url)
        self.assertEqual((first["text"], first["suggestion"]["sure"]), ("hello", False))
        skipped = self.ok(self.omer.post(url + "next/", {"after": first["number"], "skipped": [first["number"]]}, format="json"))["item"]
        self.assertEqual(skipped["text"], "well")
        both = self.ok(self.omer.post(url + "next/", {"after": 4, "skipped": [3, 4]}, format="json"))["item"]
        self.assertEqual(both["text"], "invoice 1")

    def test_a_checked_item_shows_its_suggestion_only_after_the_answer(self):
        url = self.room(["checked invoice", "checked crash"])
        self.suggest(url)
        item = self.next(self.omer, url)
        self.assertIsNone(item["suggestion"])
        after = self.say(self.omer, item["item_id"], labels=["bug"])
        self.assertEqual(after["suggestion"]["value"], {"labels": ["bill"]})
        self.say(self.omer, item["item_id"], labels=["bill"])  # persuaded afterwards: the first answer is what counts
        self.say(self.omer, self.next(self.omer, url)["item_id"], labels=["bug"])
        report = self.ok(self.dana.get(url + "report/"))["model"]
        self.assertEqual((report["unseen"], report["seen"]), ({"right": 1, "of": 2}, {"kept": 0, "of": 0}))
        self.assertEqual({item.text for item in LabelItem.all_objects.filter(pk__in=suggesting.led_items(self.get_room(url)))}, {"checked invoice"})

    def test_a_round_together_never_shows_it_before_the_answers_open(self):
        url = self.room(["invoice 1"])
        self.suggest(url)
        self.together(self.dana, url, "start")
        self.together(self.omer, url, "here")
        item = self.items(url)[0]["item_id"]
        look = lambda who: self.ok(who.get(f"/api/v1/labeling-items/{item}/"))  # noqa: E731
        self.assertIsNone(look(self.dana)["suggestion"])
        self.say(self.dana, item, labels=["bill"])
        self.assertIsNone(look(self.dana)["suggestion"])
        self.assertFalse(LabelAnswer.all_objects.get().led)
        self.together(self.dana, url, "show", item)
        self.assertIsNotNone(look(self.dana)["suggestion"])

    def test_corrections_and_rules_teach_the_next_suggestions(self):
        url = self.room([f"note {number}" for number in range(6)])
        self.suggest(url)
        room = self.get_room(url)
        self.assertEqual(suggesting.state(room)["left"], 0)
        for item in self.items(url)[:3]:
            self.say(self.omer, item["item_id"], labels=["other"])
        self.assertEqual(suggesting.state(room)["left"], 3)
        seen = []
        ask = model(lambda text, numbers: "other")
        suggesting.work(room, Person("u1", "u1"), lambda messages, most: seen.append(messages[-1]["content"]) or ask(messages, most), seconds=60)
        self.assertIn("Item: note 0\nAnswer: 3", seen[0])
        self.assertIn("Item: note 0\nAnswer: 1", seen[1])  # the other order
        self.assertEqual(suggesting.state(room)["left"], 0)
        self.ok(self.dana.patch(url, {"guide": "Notes are always other."}, format="json"))
        room.refresh_from_db()
        self.assertEqual(suggesting.state(room)["left"], 3)
        self.assertIn("Notes are always other.", suggesting.messages(room, LabelItem(text="x"), [], room.labels)[1]["content"])

    def test_an_answer_given_while_the_model_was_thinking_stays_free_of_it(self):
        url = self.room(["invoice 1"])
        item = self.items(url)[0]["item_id"]

        def slow(text, numbers):
            if not LabelAnswer.all_objects.exists():
                self.say(self.omer, item, labels=["bug"])
            return "bill"
        self.assertEqual(self.suggest(url, slow), 0)
        self.assertIsNone(LabelItem.all_objects.get().suggestion)

    def test_one_browser_asks_at_a_time(self):
        url = self.room(["invoice 1", "crash"])
        room = self.get_room(url)
        suggesting.start(room, LOCAL)
        inner = []

        def rule(text, numbers):
            inner.append(suggesting.work(self.get_room(url), Person("u2", "Other"), model(about), seconds=60))
            return about(text, numbers)
        self.assertEqual(self.suggest(url, rule), 2)
        self.assertEqual(set(inner), {0})

    def test_a_group_is_accepted_as_the_persons_own_answer(self):
        same = [f"please send invoice number {number} again" for number in range(6)]
        url = self.room([*same, "invoice? הטלפון שלי נפל לים", "checked invoice", "crash"])
        self.suggest(url)
        ids = {item["text"]: item["item_id"] for item in self.items(url)}
        unseen = self.ok(self.omer.post(url + "groups/", {"items": [ids[same[0]]]}, format="json"))
        self.assertEqual(unseen["accepted"], 0)  # nobody can accept what they were not shown
        group, = self.ok(self.omer.get(url + "groups/"))["groups"]
        self.assertEqual((group["label"], group["count"]), ("bill", 7))
        self.assertEqual([item["text"] for item in group["items"] if item["odd"]], ["invoice? הטלפון שלי נפל לים"])
        done = self.ok(self.omer.post(url + "groups/", {"items": [ids[text] for text in [*same, "checked invoice"]]}, format="json"))
        self.assertEqual((done["accepted"], done["progress"]["settled"]), (6, 6))
        self.assertEqual(set(LabelAnswer.all_objects.values_list("person_name", "led")), {("Omer", True)})
        self.assertEqual(self.omer.post(url + "groups/", {"items": ["x"]}, format="json").status_code, 400)

    def test_examples_say_who_saw_a_suggestion_and_the_blind_test_leaves_them_out(self):
        url = self.room([f"{'checked ' if number % 2 else ''}{'invoice' if number % 4 < 2 else 'crash'} {word} {number}"
                         for number, word in enumerate("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split())])
        self.suggest(url)
        for item in self.items(url):
            self.say(self.omer, self.ok(self.omer.get(f"/api/v1/labeling-items/{item['item_id']}/"))["item_id"], labels=[about(item["text"], {})])
        self.ok(self.dana.post(url + "examples/"), 201)
        revision = DatasetRevision.all_objects.get()
        self.assertEqual(revision.metadata["row_sources"]["rows"]["person"], 12)
        rows = own_data.rows_of(prepared_manifest(revision))
        self.assertEqual(sum(bool((row["mark"] or {}).get("saw_suggestion")) for row in rows), 6)
        train, test, _ = own_data.split_rows(rows, wanted=4)
        self.assertEqual(len(test), 4)
        self.assertTrue(all(row["input"].startswith("checked") for row in test))

    def test_where_it_differs_becomes_a_rule_a_person_can_change(self):
        url = self.room([f"note {number}" for number in range(3)])
        self.suggest(url)
        for _ in range(2):
            self.say(self.omer, self.next(self.omer, url)["item_id"], labels=["other"])
        report = self.ok(self.dana.get(url + "report/"))["model"]
        self.assertEqual((report["differ"], report["seen"]), ([{"suggested": "bug", "answer": "other", "times": 2}], {"kept": 0, "of": 2}))
        room = self.get_room(url)
        self.assertEqual(suggesting.propose_rule(room, "bug", "other", lambda messages, most: '<think>x</think>"Notes are\nother."'), "Notes are other.")
        room.refresh_from_db()
        self.assertEqual(room.guide, "")
        with self.assertRaises(suggesting.CantSuggest):
            suggesting.propose_rule(room, "bill", "other", lambda messages, most: "x")

    def test_stopping_takes_open_suggestions_away_and_keeps_answers(self):
        url = self.room(["invoice 1", "crash"])
        self.suggest(url)
        self.say(self.omer, self.next(self.omer, url)["item_id"], labels=["bill"])
        self.assertFalse(self.ok(self.dana.post(url + "suggest/", {"step": "stop"}, format="json"))["on"])
        self.assertEqual([item.doubt for item in LabelItem.all_objects.order_by("number")], [1, 0])

    # Through the web API

    def start(self, url, who=None, choice=LOCAL, status=200):
        with patch.object(teachers, "choose", return_value=choice):
            return self.ok((who or self.dana).post(url + "suggest/", {"step": "start", "model": "m1"}, format="json"), status)

    def work(self, url, chat, who=None):
        with patch("modelanvil.agent_access.tools._chat", side_effect=chat), patch("modelanvil.builds.pipeline.gpu_for", return_value=None):
            return (who or self.dana).post(url + "suggest/", {"step": "work"}, format="json")

    def test_the_page_drives_it_and_reviewers_cannot_start_it(self):
        url = self.room(["invoice 1", "crash"])
        self.start(url, self.omer, status=403)
        self.assertEqual(self.start(url)["left"], 2)
        ask = model(about)
        done = self.ok(self.work(url, lambda ctx, model, messages, most, heat, **more: {"reply": ask(messages, most)}))
        self.assertEqual((done["made"], done["left"], done["sure"], done["busy"], done["working"]), (2, 0, 2, False, ""))

    def test_a_busy_computer_an_item_too_long_and_a_broken_model(self):
        url = self.room(["invoice 1", "crash"])
        self.start(url)

        def fail(words):
            def chat(*args, **more):
                raise ToolError(words, None, 409)
            return chat
        busy = self.ok(self.work(url, fail("The device is busy with training")))
        self.assertEqual((busy["busy"], busy["left"]), (True, 2))
        broken = self.work(url, fail("The model's file is gone"))
        self.assertEqual((broken.status_code, "file is gone" in broken.content.decode()), (409, True))
        long = self.ok(self.work(url, fail("The prompt is longer than the model's context")))
        self.assertEqual((long["left"], long["sure"], long["unsure"]), (0, 0, 0))
        self.assertIsNone(self.next(self.omer, url)["suggestion"])

    def test_an_outside_model_that_is_no_longer_allowed_gets_nothing(self):
        url = self.room(["invoice 1"])
        far = {"where": "outside", "model": "m1", "name": "Far", "provider": "p", "host": "p.invalid", "endpoint": "https://p.invalid",
               "upstream_model": "x", "credential_id": "c", "receives": []}
        self.start(url, choice=far)
        called = []
        chat = lambda *args, **more: called.append(1) or {"reply": "1"}  # noqa: E731
        for now in ([], [{**far, "id": "m1", "endpoint": "https://other.invalid"}]):
            with patch.object(teachers, "outside", return_value=now):
                self.assertEqual(self.work(url, chat).status_code, 409)
        self.assertEqual(called, [])
        with patch.object(teachers, "outside", return_value=[{**far, "id": "m1"}]):
            self.assertEqual(self.ok(self.work(url, chat))["made"], 1)

    @override_settings(MODELANVIL_SELF_SERVICE_ACCOUNTS=True)
    def test_somebody_signed_in_with_a_browser_reaches_the_model_as_themselves(self):
        browser = APIClient()
        made = self.ok(browser.post("/api/v1/accounts/signup/", {"email": "new@example.invalid", "name": "New", "password": "a-long-testing-password-937!"}, format="json"))
        self.assertEqual(made["token"], "session")
        room = self.ok(browser.post(ROOMS, {"name": "Mine", "question": "?", "labels": ["bill", "bug"]}, format="json"), 201)
        url = f"{ROOMS}{room['room_id']}/"
        self.ok(browser.post(url + "items/", {"texts": ["invoice 1"]}, format="json"), 201)
        missing = {**LOCAL, "model": "00000000-0000-7000-8000-000000000001"}
        self.start(url, browser, missing)
        refused = browser.post(url + "suggest/", {"step": "work"}, format="json")  # the real chat, which knows no such model
        self.assertEqual(refused.status_code, 409)
        self.assertNotRegex(refused.content.decode(), r"HTTP (401|403|500)")
        self.assertIn("HTTP 4", refused.content.decode())
        self.assertEqual(self.ok(browser.get(url + "suggest/"))["left"], 1)  # and the workspace is still theirs

    def test_rooms_a_model_cannot_help_with_say_why(self):
        write = self.room(["x"], tool="write", labels=[])
        self.assertEqual(self.ok(self.dana.get(write + "suggest/")), {"on": False, "able": "tool", "outside": []})
        self.start(write, status=409)
        self.assertEqual(self.ok(self.dana.get(self.room() + "suggest/"))["able"], "none")
        self.assertEqual(self.dana.post(write + "suggest/", {"step": "x"}, format="json").status_code, 400)
        self.assertEqual(self.dana.post(self.room(["x"]) + "suggest/", {"step": "start", "model": "nope"}, format="json").status_code, 400)


del Base  # its own tests run in test_labeling
