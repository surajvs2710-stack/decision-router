"""Offline unit tests: templates, threshold rule, probability contract.

Run: python3 -m unittest -v
These do not need the model or llama-server.
"""

from __future__ import annotations

import unittest

from router import RouterError, _choice_result, build_questions, build_state
from templates import (
    CLARIFICATION_QUESTIONS,
    PROMPT_FRAMEWORKS,
    TASK_TYPES,
    TEMPLATES,
    assemble_prompt,
)


class TemplateTests(unittest.TestCase):
    def test_all_30_combinations_exist(self) -> None:
        self.assertEqual(len(TEMPLATES), 30)
        for task in TASK_TYPES:
            for framework in PROMPT_FRAMEWORKS:
                self.assertIn((task, framework), TEMPLATES)
                self.assertIn("{raw_input}", TEMPLATES[(task, framework)])

    def test_clarification_flag_and_questions(self) -> None:
        prompt, questions = assemble_prompt(
            "make my app faster", "coding", "step_by_step_engineering", 0.9
        )
        self.assertTrue(prompt.startswith("[CLARIFICATION NEEDED]"))
        self.assertEqual(len(questions), 3)
        self.assertIn("make my app faster", prompt)

    def test_threshold_is_strictly_greater(self) -> None:
        prompt, questions = assemble_prompt(
            "write code", "coding", "concise_direct", 0.65
        )
        self.assertNotIn("[CLARIFICATION NEEDED]", prompt)
        self.assertEqual(questions, [])
        prompt, questions = assemble_prompt(
            "write code", "coding", "concise_direct", 0.650001
        )
        self.assertIn("[CLARIFICATION NEEDED]", prompt)
        self.assertEqual(len(questions), 3)

    def test_raw_input_braces_are_not_interpreted(self) -> None:
        raw = "fix {raw_input} and {unknown} in my code"
        prompt, _ = assemble_prompt(raw, "coding", "concise_direct", 0.1)
        self.assertIn(raw, prompt)

    def test_every_task_has_three_questions(self) -> None:
        for task in TASK_TYPES:
            self.assertEqual(len(CLARIFICATION_QUESTIONS[task]), 3)

    def test_unknown_labels_rejected(self) -> None:
        with self.assertRaises(ValueError):
            assemble_prompt("x", "nope", "concise_direct", 0.1)
        with self.assertRaises(ValueError):
            assemble_prompt("x", "coding", "nope", 0.1)
        with self.assertRaises(ValueError):
            assemble_prompt("x", "coding", "concise_direct", 1.5)


class SchemaTests(unittest.TestCase):
    def test_questions_schema(self) -> None:
        questions = build_questions()
        self.assertEqual(
            list(questions), ["task_type", "prompt_framework", "needs_clarification"]
        )
        self.assertEqual(list(questions["task_type"]["criteria"]), list(TASK_TYPES))
        self.assertEqual(
            list(questions["prompt_framework"]["criteria"]), list(PROMPT_FRAMEWORKS)
        )
        self.assertEqual(
            list(questions["needs_clarification"]["criteria"]), ["false", "true"]
        )
        self.assertEqual(questions["needs_clarification"]["type"], "noul")

    def test_state_contains_raw_input(self) -> None:
        self.assertIn("make my app faster", build_state("make my app faster"))


class ChoiceResultTests(unittest.TestCase):
    def test_valid_distribution(self) -> None:
        result = _choice_result({"a": 0.7, "b": 0.3}, label_mass=0.99)
        self.assertEqual(result.label, "a")
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0)
        self.assertAlmostEqual(result.margin, 0.4)

    def test_broken_distribution_rejected(self) -> None:
        with self.assertRaises(RouterError):
            _choice_result({"a": 0.7, "b": 0.7}, label_mass=None)
        with self.assertRaises(RouterError):
            _choice_result({"a": float("nan"), "b": 0.3}, label_mass=None)
        with self.assertRaises(RouterError):
            _choice_result({}, label_mass=None)


if __name__ == "__main__":
    unittest.main()
