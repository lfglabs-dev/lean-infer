import json
import unittest
from unittest import mock

from eval import calls, run

TOOLS = calls.tools([
    {"name": "play.song", "description": "", "parameters": {"type": "dict", "required": ["artist"], "properties": {
        "artist": {"type": "string"}, "minutes": {"type": "integer"}, "loud": {"type": "boolean"}, "tags": {"type": "array", "items": {"type": "string"}},
        "mood": {"type": "string"}, "place": {"type": "dict", "properties": {"city": {"type": "string"}, "zip": {"type": "integer"}, "street": {"type": "string"}}}}}},
    {"name": "stop", "description": "", "parameters": {"type": "dict", "properties": {}}}])
SONG = {"play.song": {"artist": ["Maroon 5", "Maroon5"], "minutes": [15], "loud": ["", True], "tags": ["", ["a", "b"]], "mood": ["", None],
                      "place": ["", {"city": ["Rome"], "zip": ["", 5], "street": ["", "x"]}], "ghost": ["", 1]}}


class Calls(unittest.TestCase):
    def right(self, *made, answer=(SONG,)):
        return calls.right([(n, a if isinstance(a, str) else json.dumps(a)) for n, a in made], list(answer), TOOLS)

    def test_arguments(self):
        good = {"artist": "maroon 5", "minutes": 15}
        for more in ({}, {"minutes": 15.0}, {"loud": True}, {"tags": ["A", "b"]}, {"place": {"city": "Rome"}}, {"place": {"city": "rome", "zip": 5}},
                     {"mood": ""}, {"tags": []}, {"place": {"city": "Rome", "street": ""}}):
            self.assertEqual(self.right(("play_song", good | more)), (True, None), more)
        for more in ({"minutes": 16}, {"minutes": "15"}, {"minutes": True}, {"minutes": None}, {"loud": 1}, {"loud": False}, {"loud": ""}, {"tags": ""}, {"place": ""}, {"mood": []}, {"loud": []}, {"place": []}, {"place": {"city": "Rome", "zip": []}}, {"place": {"city": "Rome", "zip": ""}}, {"ghost": 1}, {"tags": ["b", "a"]}, {"tags": ["a"]},
                     {"tags": "a"}, {"other": 1}, {"place": {}}, {"artist": []}, {"place": {"city": "Rome", "x": 1}}, {"artist": ["Maroon 5"]}):
            self.assertEqual(self.right(("play_song", good | more)), (False, "arguments"), more)
        self.assertEqual(self.right(("play_song", {"artist": "Maroon 5"})), (False, "arguments"))
        self.assertEqual(self.right(("play_song", {"minutes": 15}), answer=[{"play.song": {"artist": ["", "x"], "minutes": [15]}}]), (False, "arguments"))  # required

    def test_calls(self):
        song, other = {"artist": "Maroon 5", "minutes": 15}, {"play.song": {"artist": ["Muse"]}}
        self.assertEqual(self.right(("play_song", {"artist": "Muse"}), ("play_song", song), answer=(SONG, other)), (True, None))
        self.assertEqual(self.right(("play_song", song), ("play_song", song), answer=(SONG, other)), (False, "arguments"))
        either = {"play.song": {"artist": ["Muse", "Queen"]}}
        for made in ("Muse", "Queen"), ("Queen", "Muse"):
            self.assertEqual(self.right(*(("play_song", {"artist": a}) for a in made), answer=(either, other)), (True, None))
        self.assertEqual(self.right(("play_song", song), ("play_song", song)), (False, "number of calls"))
        self.assertEqual(self.right(), (False, "number of calls"))
        self.assertEqual(self.right(("stop", {})), (False, "tool"))
        self.assertEqual(self.right(answer=()), (True, None))
        self.assertEqual(self.right(("stop", {}), answer=()), (False, "number of calls"))
        for text in ("{", "[]", "", "[" * 100000):
            self.assertEqual(self.right(("stop", text), answer=[{"stop": {}}]), (False, "broken JSON"))

    def test_schema(self):
        got, = calls.tools([{"name": "a.b", "description": "d", "parameters": {"type": "dict", "properties": {"type": {"type": "float"}, "x": {"type": "any", "default": 1},
                             "y": {"type": "tuple", "items": {"type": "integer"}}}, "required": ["x"]}}])
        self.assertEqual(got["function"], {"name": "a_b", "description": "d", "parameters": {"type": "object", "properties": {"type": {"type": "number"}, "x": {"default": 1},
                                           "y": {"type": "array", "items": {"type": "integer"}}}, "required": ["x"]}})

    def test_state(self):
        item = {"kind": "calls", "answer": json.dumps([{"stop": {}}]), "tools": TOOLS}
        self.assertEqual(run.state(item, '[["stop", "{}"]]', "tool_calls", {}), ("right", None))
        self.assertEqual(run.state(item, '[["stop", "{}"]]', "stop", {}), ("wrong", "number of calls"))  # as text, not as a call
        self.assertEqual(run.state(item, '[["stop", "{}"]]', "length", {})[0], "cut off")
        self.assertEqual(run.state(item | {"answer": "[]"}, "No tool fits.", "stop", {}), ("right", None))
        self.assertEqual(run.state(item | {"answer": "[]"}, "", "stop", {})[0], "empty")

    def test_reply(self):
        """Tool calls are read only if tools were offered, and only in the expected form."""
        def ask(message, end="tool_calls", **body):
            reply = {"model": "m", "usage": {"completion_tokens": 1}, "choices": [{"message": message, "finish_reason": end}]}
            with mock.patch("urllib.request.urlopen") as f, mock.patch("json.load", lambda x: reply):
                f.return_value.__enter__.return_value = None
                return run.ask("http://x", body, 1)
        call = {"function": {"name": "stop", "arguments": "{}"}}
        self.assertEqual(ask({"content": None, "tool_calls": [call]}, tools=[]), ('[["stop", "{}"]]', 1, "m", "tool_calls"))
        self.assertEqual(ask({"content": "I'll stop.", "tool_calls": [call]}, "stop", tools=[]), ('[["stop", "{}"]]', 1, "m", "tool_calls"))
        self.assertEqual(ask({"content": "I'll", "tool_calls": [call]}, "length", tools=[])[3], "length")
        for none in ({}, {"tool_calls": None}, {"tool_calls": []}):
            self.assertEqual(ask({"content": "no"} | none, "stop", tools=[]), ("no", 1, "m", "stop"))
        self.assertRaises(ValueError, ask, {"content": None, "tool_calls": [call]})
        for bad in ({"tool_calls": []}, {}, {"tool_calls": [{}]}, {"tool_calls": [{"function": {"name": "stop", "arguments": {}}}]}, {"tool_calls": None}):
            self.assertRaises(ValueError, ask, bad, tools=[])


if __name__ == "__main__":
    unittest.main()
