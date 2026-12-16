"""The multimodal accuracy tasks: a prompt per item and a scoring rule per answer (standard library only).

MMMU (validation): college-level questions over 30 subjects with images (diagrams, charts, tables, photos).
  Prompt and parsing follow the MMMU authors' evaluation code (github.com/MMMU-Benchmark/MMMU, ``eval/utils``):
  multiple choice "<question>\\n\\n(A) <option>\\n(B) ...\\n\\nAnswer with the option's letter from the given
  choices directly."; open "<question>\\n\\nAnswer the question using a single word or phrase." The images come
  first in the user message, in the order of ``image_1`` ... ``image_7``; the question keeps its ``<image k>``
  tags as text. A multiple-choice answer is the letter in parentheses, else the bare letter, else (for answers of
  more than five words) the option text, mentioned last; when none is found the official rule picks a letter at
  random, here seeded by the item's id (counted in ``unparsed``). An open answer is correct when one of the
  numbers or key phrases parsed from it matches a reference (numbers rounded to two decimals, text contained).

ChartQA (test): questions about charts, short answers. Prompt "<question>\\nAnswer the question with a single
  word." (lmms-eval's); relaxed accuracy (ChartQA's paper, as lmms-eval and VLMEvalKit score it): a numeric answer
  within 5% of the reference (a trailing % divides by 100), any other answer equal to it ignoring case. The records
  also give ``relaxed_acc_bare``: the same rule after an answer of a number followed by % or a unit ("23%",
  "37 million") is cut to the number, since the references are bare numbers (a format the official rule counts wrong).

Both read the model's final answer only (``final_answer``): a reasoning model's thinking (Inkling 2's
``<|content_thinking|>`` part, ``<think>...</think>``) is dropped; an answer cut off inside its thinking has no
final answer (counted in ``no_answer``).
"""

from __future__ import annotations

import random
import re

_SPECIAL = re.compile(r"<\|[^|<>]*\|>")


def final_answer(text: str) -> tuple[str, bool]:
    """(the final answer's text, whether the output reached one) of a decoded output (special tokens kept)."""
    if "<|content_text|>" in text:  # Inkling 2: thinking, then a text part with the answer
        ans = text.rsplit("<|content_text|>", 1)[1]
    elif "<|content_thinking|>" in text or "<|message_model|>" in text:  # the thinking (or the turn) did not end
        return "", False
    elif "</think>" in text:
        ans = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return "", False
    else:
        ans = text
    return _SPECIAL.sub("", ans).strip(), True


# ------------------------------------------------------------------------------------------------ MMMU
MMMU_MC = "{}\n\n{}\nAnswer with the option's letter from the given choices directly."
MMMU_OPEN = "{}\n\nAnswer the question using a single word or phrase."


def mmmu_prompt(item: dict) -> str:
    if item["question_type"] == "multiple-choice":
        opts = "".join(f"({chr(65 + i)}) {o}\n" for i, o in enumerate(item["options"]))
        return MMMU_MC.format(item["question"], opts)
    return MMMU_OPEN.format(item["question"])


def parse_multi_choice_response(response: str, all_choices: list[str], index2ans: dict, seed: str = "") -> tuple[str, bool]:
    """(the predicted letter, whether it was parsed) by the MMMU rule (``eval_utils.parse_multi_choice_response``)."""
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "  # add space to avoid partial match
    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:  # e.g., (A) (B) (C) (D)
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True
    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A B C D
            if f" {choice} " in response:
                candidates.append(choice)
    # no letter: answers of more than five words may name an option's text
    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False  # it's content ans.
    if len(candidates) == 0:  # still nothing: the official rule picks at random (seeded here)
        return random.Random(seed).choice(all_choices), False
    if len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    start_indexes.append(response.rfind(f"({can})"))
            else:
                for can in candidates:
                    start_indexes.append(response.rfind(f" {can} "))
        else:
            for can in candidates:
                start_indexes.append(response.lower().rfind(index2ans[can].lower()))
        # get the last one
        return candidates[max(range(len(candidates)), key=lambda i: start_indexes[i])], True
    return candidates[0], True


def check_is_number(string: str) -> bool:
    try:
        float(string.replace(",", ""))
        return True
    except ValueError:
        return False


def normalize_str(string: str) -> list:
    string = string.strip()
    if check_is_number(string):
        return [round(float(string.replace(",", "")), 2)]  # leave 2 decimals
    string = string.lower()
    if len(string) == 1:
        return [" " + string, string + " "]  # avoid trivial matches
    return [string]


def extract_numbers(string: str) -> list[str]:
    pattern_commas = r"-?\b\d{1,3}(?:,\d{3})+\b"  # numbers with commas
    pattern_scientific = r"-?\d+(?:\.\d+)?[eE][+-]?\d+"  # scientific notation
    pattern_simple = r"-?(?:\d+\.\d+|\.\d+|\d+)(?![eE][+-]?\d+)(?![,\d])"  # simple numbers without commas
    return re.findall(pattern_commas, string) + re.findall(pattern_scientific, string) + re.findall(pattern_simple, string)


def parse_open_response(response: str) -> list:
    """The candidate answers of an open response by the MMMU rule (``eval_utils.parse_open_response``)."""

    def get_key_subresponses(response):
        response = response.strip().strip(".").lower()
        sub_responses = re.split(r"\.\s(?=[A-Z])|\n", response)
        indicators_of_keys = ["could be ", "so ", "is ", "thus ", "therefore ", "final ", "answer ", "result "]
        key_responses = []
        for index, resp in enumerate(sub_responses):
            # the last one may be an equation (the whole response can be one sentence with an equation)
            if index == len(sub_responses) - 1:
                indicators_of_keys.extend(["="])
            shortest_key_response = None  # the shortest tail that may hold the answer
            for indicator in indicators_of_keys:
                if indicator in resp:
                    tail = resp.split(indicator)[-1].strip()
                    if not shortest_key_response or len(tail) < len(shortest_key_response):
                        shortest_key_response = tail
            if shortest_key_response and shortest_key_response.strip() not in [":", ",", ".", "!", "?", ";", ":", "'"]:
                key_responses.append(shortest_key_response)
        if len(key_responses) == 0:
            return [response]
        return key_responses

    key_responses = get_key_subresponses(response)
    pred_list = key_responses.copy()
    for resp in key_responses:
        pred_list.extend(extract_numbers(resp))
    tmp = []
    for p in pred_list:
        tmp.extend(normalize_str(p))
    out = []
    for p in tmp:  # (duplicates removed, first occurrence kept: the official code's set, in a fixed order)
        if p not in out:
            out.append(p)
    return out


def eval_multi_choice(gold, pred) -> bool:
    return pred in gold if isinstance(gold, list) else gold == pred


def eval_open(gold, preds) -> bool:
    norm_answers = []
    for answer in gold if isinstance(gold, list) else [gold]:
        norm_answers.extend(normalize_str(str(answer)))
    for pred in preds:
        if isinstance(pred, str):  # a string: is a reference contained in it
            if any(isinstance(a, str) and a in pred for a in norm_answers):
                return True
        elif pred in norm_answers:  # a number
            return True
    return False


def mmmu_score(item: dict, answer: str) -> dict:
    """{"correct", "pred", "parsed"} of one MMMU item's final answer."""
    if item["question_type"] == "multiple-choice":
        choices = [chr(65 + i) for i in range(len(item["options"]))]
        index2ans = dict(zip(choices, item["options"]))
        pred, parsed = parse_multi_choice_response(answer, choices, index2ans, seed=item["id"])
        return {"correct": eval_multi_choice(item["answer"], pred), "pred": pred, "parsed": parsed}
    preds = parse_open_response(answer)
    return {"correct": eval_open(item["answer"], preds), "pred": [str(p) for p in preds][:8], "parsed": True}


# ------------------------------------------------------------------------------------------------ ChartQA
CHARTQA = "{}\nAnswer the question with a single word."


def chartqa_prompt(item: dict) -> str:
    return CHARTQA.format(item["question"])


def relaxed_correctness(prediction: str, target: str, max_relative_change: float = 0.05) -> bool:
    """ChartQA's relaxed accuracy: numbers within ``max_relative_change`` of the target, else exact (any case)."""

    def to_float(text: str):
        try:
            if text.endswith("%"):
                return float(text.rstrip("%")) / 100.0
            return float(text)
        except ValueError:
            return None

    p, t = to_float(prediction), to_float(target)
    if p is not None and t:
        return abs(p - t) / abs(t) <= max_relative_change
    return prediction.lower() == target.lower()


_NUMBER_AND_UNIT = re.compile(r"^(-?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d*\.?\d+))\s*(?:%|[A-Za-z$][A-Za-z$. ]*)$")


def bare_number(pred: str) -> str:
    """An answer of a number followed by % or a unit ("23%", "37 million", "55.88 U.S. dollars") -> the number."""
    m = _NUMBER_AND_UNIT.match(pred)
    return m.group(1).replace(",", "") if m else pred


def chartqa_score(item: dict, answer: str) -> dict:
    pred = answer.strip().rstrip(".").strip()
    bare = bare_number(pred)
    return {"correct": any(relaxed_correctness(pred, str(t)) for t in item["answer"]), "pred": pred, "parsed": True,
            "also": {"relaxed_acc_bare": any(relaxed_correctness(bare, str(t)) for t in item["answer"])}}


# ------------------------------------------------------------------------------------------------ the tasks
class _Task:
    def __init__(self, prompt, score, group: str):
        self.prompt, self.score, self.group = prompt, score, group


# per task: the prompt of an item, the score of an answer, and the item field that splits the results
mmmu = _Task(mmmu_prompt, mmmu_score, "question_type")
chartqa = _Task(chartqa_prompt, chartqa_score, "source")
