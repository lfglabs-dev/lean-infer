"""The conversations with simulated tools: the rules, the loop with a scripted model, and the real sandbox (needs root or sudo)."""
import json
import unittest
from unittest import mock

from eval import run, turns

SHOP = '''
class Shop:
    def _load_scenario(self, scenario, long_context=False):
        self.stock, self._log = scenario["stock"], []

    def buy(self, item, count=1):
        self._log.append(item)
        if self.stock[item] < count:
            return {"error": "sold out"}
        self.stock[item] -= count
        return {"left": self.stock[item]}

    def look(self, item):
        return self.stock[item]

    def shout(self):
        return "a" * (5 << 20)

    def order(self):
        return "".join({"a", "b", "c", "d", "e", "f"})

    def wait(self):
        while True:
            pass
'''
OFFERED = [[{"function": {"name": n}} for n in ("buy", "look")]] * 2
ITEM = {"classes": {"Shop": "shop"}, "config": {"Shop": {"stock": {"tea": 3}}}, "long": False, "offered": OFFERED,
        "questions": [[{"role": "user", "content": "Is there tea?"}], [{"role": "user", "content": "Buy one."}]],
        "answer": json.dumps([["look(item='tea')"], ["buy(item='tea')"]])}


def call(name, **arguments):
    return [name, json.dumps(arguments)]


class Model:
    """Gives the prepared replies: a list of calls, or a text."""
    def __init__(self, *replies):
        self.replies, self.asked = list(replies), []

    def __call__(self, messages, offered):
        self.asked.append((messages, offered))
        said = self.replies.pop(0)
        if isinstance(said, str):
            return {"role": "assistant", "content": said}, 5, "stop"
        return {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
                                                                    for i, (n, a) in enumerate(said)]}, 5, "tool_calls"


class Turns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = turns.Tools({"shop": SHOP}, seconds=5)

    def verdict(self, *made):
        return self.tools.replay(ITEM, list(made), truth=json.loads(ITEM["answer"]))[1]

    def test_verdict(self):
        look, buy = call("look", item="tea"), call("buy", item="tea")
        self.assertEqual(self.verdict([look], [buy]), "right")
        self.assertEqual(self.verdict([look, look], [look, buy, look]), "right")  # more questions to the tools do no harm
        self.assertEqual(self.verdict([look], [call("buy", item="tea", count=9), buy]), "right")
        self.assertEqual(self.verdict([look], []), "no call")
        self.assertEqual(self.verdict([call("look", item="milk")], [buy]), "results")
        self.assertEqual(self.verdict([look, buy], [buy]), "state")
        self.assertEqual(self.verdict([look], [call("buy", item="tea", count=2)]), "state")

    def test_results(self):
        made = [[call("look", item="tea"), call("buy", item="tea", count=2)], [call("look", item="tea"), call("nothing"), ["buy", "[1"], ["buy", "[]"], call("_load_scenario"), call("buy")]]
        how, said = self.tools.replay(ITEM, made, 7)
        self.assertEqual((how, said[:4]), ("ok", ['{"left": 1}', "1", "Error during execution: name 'nothing' is not defined",
                                                  "Error during execution: the arguments are not a JSON object"]))
        self.assertTrue(all(x.startswith("Error during execution: ") for x in said[4:]) and len(said) == 7, said)
        self.assertEqual(len({self.tools.replay(ITEM, [[call("order")]], 1)[1][0] for _ in range(4)}), 1)  # each replay gives the same text
        self.assertEqual(self.tools.replay(ITEM, [[call("wait")]], 1), ("timeout", None))
        self.assertEqual(self.tools.replay(ITEM, [[call("shout")] * 2], 2), ("too much output", None))  # more than is read, less than a file may have

    def test_talk(self):
        look, buy = call("look", item="tea"), call("buy", item="tea")
        model = Model([look], "Yes, 3.", [buy], "Done.")
        said, tokens, how, why = turns.talk(ITEM, model, self.tools)
        self.assertEqual((tokens, how, why), (20, "right", None))
        self.assertEqual([m["role"] for m in said], ["user", "assistant", "tool", "assistant"] * 2)
        self.assertEqual(said[2], {"role": "tool", "tool_call_id": "c0", "name": "look", "content": "3"})
        self.assertEqual([len(m) for m, _ in model.asked], [1, 3, 5, 7])
        self.assertEqual(turns.talk(ITEM, Model("Yes.", [buy], "Done."), self.tools)[2:], ("wrong", "no call"))
        with mock.patch.object(turns, "STEPS", 2):
            self.assertEqual(turns.talk(ITEM, Model([look], [look], [look]), self.tools)[2:], ("wrong", "too many steps"))
        self.assertEqual(turns.talk(ITEM, lambda *_: ({"role": "assistant", "content": "Ye"}, 5, "length"), self.tools)[1:], (5, "cut off", None))
        self.assertEqual(turns.talk(ITEM, Model([call("wait")]), self.tools)[2:], ("wrong", "a tool ended with timeout"))


class Reply(unittest.TestCase):
    def test_reply(self):
        def reply(message, end):
            whole = {"model": "m", "usage": {"completion_tokens": 1}, "choices": [{"message": message, "finish_reason": end}]}
            with mock.patch("urllib.request.urlopen") as f, mock.patch("json.load", lambda x: whole):
                f.return_value.__enter__.return_value = None
                return run.reply("http://x", {"tools": []}, 1)
        made = {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        self.assertEqual(reply({"content": None, "reasoning_content": "Hm.", "tool_calls": [made | {"index": 0}]}, "tool_calls"),
                         ({"role": "assistant", "content": "", "reasoning_content": "Hm.", "tool_calls": [made]}, 1, "m", "tool_calls"))
        self.assertEqual(reply({"content": "Hi."}, "stop")[0], {"role": "assistant", "content": "Hi."})
        for bad in ({"content": None, "tool_calls": [made | {"id": None}]}, {"content": [1], "tool_calls": [made]}):
            self.assertRaises(ValueError, reply, bad, "tool_calls")


if __name__ == "__main__":
    unittest.main()
