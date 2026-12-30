"""The checks of IFEval (Zhou et al., https://arxiv.org/abs/2311.07911), with the results of the official program except
where it counts a random letter instead of `#` or `!`. It is github.com/google-research/google-research/tree/master/instruction_following_eval (Apache 2.0). Needs nltk with its `punkt_tab` data, and
langdetect."""
import collections
import json
import re


def language(text):
    import langdetect
    langdetect.DetectorFactory.seed = 0  # its answer for short texts depends on chance otherwise
    try:
        return langdetect.detect(text)
    except langdetect.LangDetectException:
        return None  # nothing to go by: counts as followed, as in the official program


def enough(number, relation, wanted):
    if relation not in ("less than", "at least"):
        raise ValueError(relation)
    return number < wanted if relation == "less than" else number >= wanted


def sentences(text):
    import nltk
    return len(nltk.sent_tokenize(text))


def words(text):
    """Not with `re`: its \\w leaves out the vowel signs of Hindi and other scripts, which splits their words."""
    import nltk
    return len(nltk.tokenize.RegexpTokenizer(r"\w+").tokenize(text))


def capitals(text):
    import nltk
    return sum(word.isupper() for word in nltk.word_tokenize(text))


def bullets(text):
    return len(re.findall(r"^\s*\*[^\*].*$", text, re.M)) + len(re.findall(r"^\s*-.*$", text, re.M))


def highlights(text):
    return sum(bool(x.strip("*").strip()) for x in re.findall(r"\*[^\n\*]*\*", text)) + sum(bool(x[2:-2].strip()) for x in re.findall(r"\*\*[^\n\*]*\*\*", text))


def parts(text, divider):
    """The parts between dividers; None if one that is neither the first nor the last is empty."""
    found = re.split(divider, text)
    return None if any(not p.strip() for p in found[1:-1]) else [p.strip() for p in found if p.strip()]


def nth_paragraph(text, count, n, word):
    found = text.split("\n\n")
    full = sum(bool(p.strip()) for p in found)
    if full != count or n > full or not found[n - 1].strip():
        return False
    return re.split(r"[.,?!'\"]", found[n - 1].split()[0].lstrip("'").lstrip('"'))[0].lower() == word.lower()


def is_json(text):
    try:
        json.loads(re.sub(r"^```(?:json|Json|JSON)?|```$", "", text.strip()).strip())
        return True
    except (ValueError, RecursionError):  # the second for thousands of open brackets
        return False


def two_responses(text):
    found = parts(text, r"\*{6}")
    return found is not None and len(found) == 2 and found[0] != found[1]


def postscript(text, marker):
    pattern = {"P.P.S": r"p\.\s?p\.\s?s", "P.S.": r"p\.\s?s\."}.get(marker.strip(), marker.strip().lower())
    return bool(re.search(pattern, text.lower()))


CHECKS = {
    "change_case:capital_word_frequency": lambda t, k: enough(capitals(t), k["capital_relation"], k["capital_frequency"]),
    "change_case:english_capital": lambda t, k: t.isupper() and language(t) in ("en", None),
    "change_case:english_lowercase": lambda t, k: t.islower() and language(t) in ("en", None),
    "combination:repeat_prompt": lambda t, k: t.strip().lower().startswith(k["prompt_to_repeat"].strip().lower()),
    "combination:two_responses": lambda t, k: two_responses(t),
    "detectable_content:number_placeholders": lambda t, k: len(re.findall(r"\[.*?\]", t)) >= k["num_placeholders"],
    "detectable_content:postscript": lambda t, k: postscript(t, k["postscript_marker"]),
    "detectable_format:constrained_response": lambda t, k: any(f"My answer is {x}." in t for x in ("yes", "no", "maybe")),
    "detectable_format:json_format": lambda t, k: is_json(t),
    "detectable_format:multiple_sections": lambda t, k: len(re.findall(r"\s?" + k["section_spliter"].strip() + r"\s?\d+\s?", t)) >= k["num_sections"],
    "detectable_format:number_bullet_lists": lambda t, k: bullets(t) == k["num_bullets"],
    "detectable_format:number_highlighted_sections": lambda t, k: highlights(t) >= k["num_highlights"],
    "detectable_format:title": lambda t, k: any(x.lstrip("<").rstrip(">").strip() for x in re.findall(r"<<[^\n]+>>", t)),
    "keywords:existence": lambda t, k: all(re.search(w, t, re.I) for w in k["keywords"]),
    "keywords:forbidden_words": lambda t, k: not any(re.search(rf"\b{w}\b", t, re.I) for w in k["forbidden_words"]),
    "keywords:frequency": lambda t, k: enough(len(re.findall(k["keyword"].strip(), t, re.I)), k["relation"], k["frequency"]),
    "keywords:letter_frequency": lambda t, k: enough(collections.Counter(t.lower())[k["letter"].strip().lower()], k["let_relation"], k["let_frequency"]),
    "language:response_language": lambda t, k: language(t) in (k["language"], None),
    "length_constraints:nth_paragraph_first_word": lambda t, k: nth_paragraph(t, k["num_paragraphs"], k["nth_paragraph"], k["first_word"]),
    "length_constraints:number_paragraphs": lambda t, k: (p := parts(t, r"\s?\*\*\*\s?")) is not None and len(p) == k["num_paragraphs"],
    "length_constraints:number_sentences": lambda t, k: enough(sentences(t), k["relation"], k["num_sentences"]),
    "length_constraints:number_words": lambda t, k: enough(words(t), k["relation"], k["num_words"]),
    "punctuation:no_comma": lambda t, k: "," not in t,
    "startend:end_checker": lambda t, k: t.strip().strip('"').lower().endswith(k["end_phrase"].strip().lower()),
    "startend:quotation": lambda t, k: len(t.strip()) > 1 and t.strip()[0] == '"' == t.strip()[-1],
}


def followed(text, rules):
    """For each of `rules`, a list of (name, arguments), whether the answer follows it."""
    return [bool(CHECKS[name](text, arguments)) for name, arguments in rules]
