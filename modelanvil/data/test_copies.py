import random
import time
from unittest import TestCase

from modelanvil.data.copies import Copies, frames_of

# Made-up support messages in the shape a person's file had: one sentence, with or without a greeting and an ending.
SENTENCES = (
    'צריך קבלה על שם העסק', 'הכפתור של השמירה לא מגיב', 'הכרטיס שלי התחלף ואני רוצה לעדכן אותו', 'הסכום בחשבונית לא תואם את התוכנית',
    'ההנחה שהבטחתם לא ירדה', 'הגרף מציג נתונים של אתמול', 'קיבלתי חיוב אחרי תקופת הניסיון', 'עובד עזב ואני צריך להסיר לו הרשאה',
    'החיפוש לא מוצא כלום מאז העדכון', 'לא מצליח להתחבר', 'שכחתי את הסיסמה שלי', 'האפליקציה נסגרת כשאני פותח קובץ', 'חויבתי פעמיים החודש',
    'איך מוסיפים משתמש חדש לצוות', 'הקוד לאימות לא מגיע בהודעה', 'אני רוצה לבטל את המנוי', 'הייצוא לאקסל יוצא ריק', 'הדוח נטען לאט מאוד')
OPENINGS = ('', 'היי, ', 'שלום, ', 'דחוף! ')
ENDINGS = ('', '. תודה', ', אפשר עזרה?', '. זה קורה כבר יומיים')


def framed(count, seed=0):
    """``[(message, its sentence)]``, all different."""
    return random.Random(seed).sample([(before + text + after, text) for text in SENTENCES for before in OPENINGS for after in ENDINGS], count)


def split(texts):
    known, kept, copied = Copies(texts), [], []
    for text in texts:
        if twin := known.find(text):
            copied.append((text, twin[0]))
        else:
            known.add(text)
            kept.append(text)
    return kept, copied


class CopiesTests(TestCase):
    def test_one_sentence_in_many_frames_is_one_message(self):
        for count in (60, 122, 288):
            for seed in range(5):
                items = framed(count, seed)
                said = dict(items)
                with self.subTest(count=count, seed=seed):
                    kept, copied = split([text for text, _ in items])
                    self.assertEqual(sorted(said[text] for text in kept), sorted(set(said.values())))
                    self.assertFalse([pair for pair in copied if said[pair[0]] != said[pair[1]]])

    def test_the_frames_are_learned_from_the_file(self):
        found = {' '.join(part) for part in frames_of([text for text, _ in framed(122)])}
        self.assertEqual(found, {'היי', 'שלום', 'דחוף', 'תודה', 'אפשר עזרה', 'זה קורה כבר יומיים'})

    def test_a_pair_needs_no_file_to_be_recognised(self):
        known = Copies([])
        self.assertTrue(known.repeats('Hello! The save button does not react', 'The save button does not react. It has been like this for two days'))
        self.assertTrue(known.repeats('My card is stuck inside the ATM.', 'My card is stuck inside the ATM, what am I supposed to do?'))
        self.assertFalse(known.repeats('My card is stuck inside the ATM.', 'My card was stolen near the ATM, what am I supposed to do?'))

    def test_a_shared_ending_does_not_make_different_messages_the_same(self):
        asked = ('refund please', 'cannot log in', 'wrong size', 'late parcel', 'app crashes', 'new password', 'cancel plan', 'change address')
        for ending in ('Sent from my iPhone', 'Thank you very much for your help'):
            with self.subTest(ending=ending):
                self.assertEqual(split([f'Hi, {text}. {ending}' for text in asked])[1], [])

    def test_messages_that_only_start_alike_stay_apart(self):
        self.assertEqual(split(['do I need to take an umbrella today', 'do I need to carry sunglasses outside', 'how is the weather in Berlin today',
                                'how is the weather outside right now', 'book a train ticket to Leeds', 'find me a train ticket to Newcastle'])[1], [])

    def test_finding_agrees_with_comparing_every_pair(self):
        texts = [text for text, _ in framed(150, 3)] + [f'please send invoice {n} to {name} today' for n in range(6) for name in ('Dana', 'Omer')] + ['', '?!', '...']
        known = Copies(texts)
        for number, text in enumerate(texts):
            self.assertEqual([item for _, item in known.all(text)], [n for n in range(number) if known.repeats(text, texts[n])], text)
            known.add(text, number)

    def test_thousands_of_messages_stay_fast(self):
        words = [f'word{n}' for n in range(400)]
        draw = random.Random(1)
        texts = [f'Hello, {" ".join(draw.sample(words, 9))}. Thank you' for _ in range(5000)]
        started = time.monotonic()
        split(texts)
        self.assertLess(time.monotonic() - started, 10)
