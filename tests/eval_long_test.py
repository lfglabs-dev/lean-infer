import re
import unittest

from eval import long, run, stats, suites

LINE = re.compile(r"\w+ (?:(?P<weigh>weighed crate|a pesé la caisse)|(?P<move>moved crate|a déplacé la caisse)|(?P<pack>packed crate|a mis la caisse)) (?P<a>[A-Z]{2}-\d{4})"
                  r"(?: ?: (?P<kg>\d+) kg| to hall (?P<h>\d+)| vers le hall (?P<g>\d+)| (?:into crate|dans la caisse) (?P<b>[A-Z]{2}-\d{4}))\.")


def solve(task, prompt):
    """The answer by reading the finished text, without what the generator knows."""
    before, log, asked = prompt.split("\n\n")
    read = [LINE.fullmatch(x) for x in log.split("\n")]
    assert all(read)
    a, = re.findall(r"[A-Z]{2}-\d{4}", asked)
    if task == "count":
        return sum(1 for m in read if m["move"] and m["a"] == a)
    while task == "follow" and (outer := [m["b"] for m in read if m["pack"] and m["a"] == a]):
        a, = outer
    weights = [int(m["kg"]) for m in read if m["weigh"] and m["a"] == a]
    assert task == "latest" or len(weights) == 1
    return weights[-1]


class Long(unittest.TestCase):
    def test_answers(self):
        for name, count in (("long_2k", long.QUESTIONS), ("long_64k", 24)):
            seen = set()
            for i in range(count):
                task, lang, prompt, answer = long.question(i, long.LENGTHS[name])
                self.assertEqual(str(solve(task, prompt)), answer, i)
                self.assertLess(abs(len(prompt) - long.LENGTHS[name]), 500)
                seen.add((task, lang))
            self.assertEqual(len(seen), 8)

    def test_same_question_at_every_length(self):
        for i in range(8):
            versions = [long.question(i, size) for size in long.LENGTHS.values()]
            self.assertEqual(len({(t, lang, answer, p.rsplit("\n\n", 1)[1]) for t, lang, p, answer in versions}), 1)
            a = re.findall(r"[A-Z]{2}-\d{4}", versions[0][2])[-1]
            self.assertEqual(len({tuple(x for x in p.split("\n") if a in x) for _, _, p, _ in versions}), 1)
            self.assertEqual(versions[0], long.question(i, long.LENGTHS["long_2k"]))

    def test_part_of_a_suite(self):
        """The first few questions are the same ones at every length."""
        few = [[x["group"] for x in run.choose(None, [name], "heldout", 12, 1)] for name in ("long_2k", "long_8k")]
        self.assertEqual(few[0], few[1])
        self.assertEqual(len(set(few[0])), 12)

    def test_suite(self):
        short, longer = (list(suites.items(None, n)) for n in ("long_2k", "long_8k"))
        self.assertEqual([x["group"] for x in short], [x["group"] for x in longer])
        self.assertEqual(len({x["id"] for x in short + longer}), 2 * long.QUESTIONS)
        self.assertGreater(sum(stats.split(x["group"]) == "heldout" for x in short), 170)
        self.assertTrue(suites.right(short[0], f"\\boxed{{{short[0]['answer']}}}"))
        counts = [x["answer"] for x in short if "/count-" in x["id"]]
        self.assertLess(max(map(counts.count, counts)), len(counts) / 4)  # no single number is a good guess


if __name__ == "__main__":
    unittest.main()
