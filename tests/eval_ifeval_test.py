import unittest
from unittest import mock

from eval import ifeval, run

# rule, arguments, answers that follow it, answers that do not
CASES = (
    ("combination:repeat_prompt", {"prompt_to_repeat": "Say Hi "}, ["say hi\nHi"], ["Hi"]),
    ("combination:two_responses", {}, ["a******b", "******a******b******"], ["a", "a******a", "a************b", "a******b******c"]),
    ("detectable_content:number_placeholders", {"num_placeholders": 2}, ["[a] [b]"], ["[a]"]),
    ("detectable_content:postscript", {"postscript_marker": "P.S."}, ["x\nP.S. y", "p. s. y"], ["PS y"]),
    ("detectable_content:postscript", {"postscript_marker": "P.P.S"}, ["P.P.S y", "p. p. s y"], ["P.S. y"]),
    ("detectable_format:constrained_response", {}, ["My answer is no."], ["No."]),
    ("detectable_format:json_format", {}, ['{"a": 1}', '```json\n[1]\n```', "```\n1\n```"], ["{a: 1}", 'So: {"a": 1}', "[" * 100000]),
    ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}, ["SECTION 1 a SECTION 2 b"], ["SECTION 1 a Section 2 b"]),
    ("detectable_format:number_bullet_lists", {"num_bullets": 2}, ["* a\n* b", "- a\n  - b"], ["* a", "* a\n* b\n- c", "**a**\n* b"]),
    ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, ["*a* and *b*", "**a** *b*"], ["*a*", "* *"]),
    ("detectable_format:title", {}, ["<<A>>\nb"], ["<< >>", "<A>"]),
    ("keywords:existence", {"keywords": ["one", "two"]}, ["Two, ONE"], ["one"]),
    ("keywords:forbidden_words", {"forbidden_words": ["one"]}, ["ones"], ["One."]),
    ("keywords:frequency", {"keyword": "a", "relation": "less than", "frequency": 2}, ["a"], ["a A"]),
    ("keywords:letter_frequency", {"letter": "#", "let_relation": "at least", "let_frequency": 2}, ["##"], ["# a"]),
    ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "so"}, ["a\n\n\"So, b"], ["So\n\nb", "a\n\nso\n\nc", "so"]),
    ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, ["a\n***\nb", "a *** b\n***"], ["a", "a\n\nb", "a\n***\n***\nb"]),
    ("punctuation:no_comma", {}, ["a; b"], ["a, b"]),
    ("startend:end_checker", {"end_phrase": "The End."}, ["x the end. ", '"x The End."'], ["The End"]),
    ("startend:quotation", {}, [' "a" '], ['"', 'a"', '"a']),
)


class IFEval(unittest.TestCase):
    def test_cases(self):
        for name, arguments, yes, no in CASES:
            for text in yes + no:
                self.assertEqual(ifeval.followed(text, [(name, arguments)]), [text in yes], (name, text))

    def test_language(self):
        for found, want in (("en", True), (None, True), ("de", False)):
            with mock.patch.object(ifeval, "language", lambda text: found):
                self.assertEqual(ifeval.followed("OH NO", [("change_case:english_capital", {}), ("language:response_language", {"language": "en"})]), [want, want])
                self.assertEqual(ifeval.followed("Oh no", [("change_case:english_lowercase", {})]), [False])

    def test_counts(self):
        for name, function, number in (("number_words", "words", "num_words"), ("number_sentences", "sentences", "num_sentences")):
            with mock.patch.object(ifeval, function, lambda text: 5):
                got = [ifeval.followed("x", [("length_constraints:" + name, {"relation": r, number: n})])[0] for r in ("less than", "at least") for n in (4, 5, 6)]
            self.assertEqual(got, [False, False, True, True, True, False])
        with mock.patch.object(ifeval, "capitals", lambda text: 5):
            got = [ifeval.followed("x", [("change_case:capital_word_frequency", {"capital_relation": "at least", "capital_frequency": n})])[0] for n in (5, 6)]
        self.assertEqual(got, [True, False])
        self.assertRaises(ValueError, ifeval.enough, 1, "at most", 2)

    def test_state(self):
        item = {"kind": "rules", "rules": [("punctuation:no_comma", {}), ("startend:quotation", {})]}
        self.assertEqual(run.state(item, '"a"', "stop", {}), ("right", "2 of 2"))
        self.assertEqual(run.state(item, "a", "stop", {}), ("wrong", "1 of 2"))
        self.assertEqual(run.state(item, '"a"', "length", {})[0], "cut off")


if __name__ == "__main__":
    unittest.main()
