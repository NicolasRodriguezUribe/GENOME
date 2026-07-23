"""Model-free tests for scalar-compatible evaluator-attempt hooks."""

from __future__ import annotations

import inspect
import sys
import unittest
from collections.abc import Mapping
from typing import Any

from src.base.base_method import BaseMethod


class _Individual:
    def __init__(
        self,
        candidate_id: str = "candidate-a",
        *,
        cached: bool = False,
        fail: bool = False,
    ) -> None:
        self.id = candidate_id
        self.weight_path = f"/tmp/{candidate_id}"
        self.evaluated = {"task-a": cached}
        self.task_scores = {"task-a": 0.25} if cached else {}
        self.predictions: dict[str, dict[str, str]] = {}
        self.fail = fail
        self.fitness_calls: list[dict[str, Any]] = []

    def is_task_evaluation_cached(
        self,
        *,
        task: str,
        return_predictions: bool = False,
    ) -> bool:
        return bool(self.evaluated.get(task, False)) and not return_predictions

    def fitness(self, **kwargs: Any) -> dict[str, Any]:
        self.fitness_calls.append(dict(kwargs))
        task = str(kwargs["task"])
        if kwargs.get("cache_hit_override"):
            score = self.task_scores[task]
        else:
            if self.fail:
                raise RuntimeError("inert failure")
            score = 0.75
            self.task_scores[task] = score
            self.evaluated[task] = True
        result: dict[str, Any] = {
            "id": self.id,
            "path": kwargs["lora_path"],
            "score": score,
        }
        if kwargs.get("return_predictions"):
            predictions = {"0": "inert"}
            self.predictions[task] = predictions
            result["predictions"] = predictions
        return result


class _Method(BaseMethod):
    def __init__(self) -> None:
        self.tasks = ["task-a"]
        self.task_weights = [1.0]
        self.max_workers = 1
        self.llms = [object()]
        self.max_valid_samples = 4
        self.model_name_or_path = "inert-model"
        self.calls: list[tuple[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.hook_arguments: list[dict[str, Any]] = []

    def search(self) -> None:
        return None

    def on_evaluation_event(self, event: Mapping[str, Any]) -> None:
        copied = dict(event)
        self.events.append(copied)
        self.calls.append(("event", copied["event_kind"]))

    def execute_candidate_task_attempt(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(("execute", kwargs["request_ordinal"]))
        self.hook_arguments.append(dict(kwargs))
        return super().execute_candidate_task_attempt(**kwargs)

    def apply_candidate_task_attempt_result(
        self,
        **kwargs: Any,
    ) -> Mapping[str, Any]:
        self.calls.append(("apply", kwargs["request_ordinal"]))
        return super().apply_candidate_task_attempt_result(**kwargs)

    def record_evaluation_cache_context(self, **kwargs: Any) -> None:
        self.calls.append(("cache", kwargs["cache_context"]))


def _execute(method: BaseMethod, individual: _Individual, **updates: Any):
    arguments: dict[str, Any] = {
        "individual": individual,
        "task_name": "task-a",
        "llm": object(),
        "lora_path": individual.weight_path,
        "split": "valid",
        "max_samples": 4,
        "model_name_or_path": "inert-model",
        "cache_hit": False,
        "cache_context": None,
        "request_ordinal": 0,
        "attempt_index": 1,
        "return_predictions": False,
    }
    arguments.update(updates)
    return method.execute_candidate_task_attempt(**arguments)


class EvaluatorAttemptHookTests(unittest.TestCase):
    def test_01_execution_hook_exists(self) -> None:
        self.assertTrue(callable(BaseMethod.execute_candidate_task_attempt))

    def test_02_execution_hook_signature(self) -> None:
        parameters = inspect.signature(
            BaseMethod.execute_candidate_task_attempt
        ).parameters
        self.assertEqual(
            tuple(parameters),
            (
                "self",
                "individual",
                "task_name",
                "llm",
                "lora_path",
                "split",
                "max_samples",
                "model_name_or_path",
                "cache_hit",
                "cache_context",
                "request_ordinal",
                "attempt_index",
                "return_predictions",
            ),
        )
        keyword_only = all(
            parameter.kind is inspect.Parameter.KEYWORD_ONLY
            for parameter in tuple(parameters.values())[1:]
        )
        self.assertTrue(keyword_only)

    def test_03_application_hook_exists(self) -> None:
        self.assertTrue(callable(BaseMethod.apply_candidate_task_attempt_result))

    def test_04_application_hook_signature(self) -> None:
        parameters = inspect.signature(
            BaseMethod.apply_candidate_task_attempt_result
        ).parameters
        self.assertEqual(
            tuple(parameters),
            (
                "self",
                "individual",
                "task_name",
                "split",
                "cache_hit",
                "cache_context",
                "request_ordinal",
                "attempt_index",
                "return_predictions",
                "result",
            ),
        )

    def test_05_default_execution_delegates_once(self) -> None:
        individual = _Individual()
        _execute(_Method(), individual)
        self.assertEqual(len(individual.fitness_calls), 1)

    def test_06_default_application_returns_unchanged(self) -> None:
        result = {"id": "candidate-a", "score": 0.75, "path": "/tmp/a"}
        applied = BaseMethod.apply_candidate_task_attempt_result(
            _Method(),
            individual=_Individual(),
            task_name="task-a",
            split="valid",
            cache_hit=False,
            cache_context=None,
            request_ordinal=0,
            attempt_index=1,
            return_predictions=False,
            result=result,
        )
        self.assertIs(applied, result)

    def test_07_default_individual_mutation_unchanged(self) -> None:
        individual = _Individual()
        _execute(_Method(), individual)
        self.assertEqual(individual.task_scores, {"task-a": 0.75})

    def test_08_task_score_unchanged(self) -> None:
        individual = _Individual()
        result = _execute(_Method(), individual)
        self.assertEqual(result["score"], individual.task_scores["task-a"])

    def test_09_evaluated_flag_unchanged(self) -> None:
        individual = _Individual()
        _execute(_Method(), individual)
        self.assertTrue(individual.evaluated["task-a"])

    def test_10_prediction_behavior_unchanged(self) -> None:
        individual = _Individual()
        result = _execute(_Method(), individual, return_predictions=True)
        self.assertEqual(result["predictions"], {"0": "inert"})
        self.assertEqual(individual.predictions["task-a"], {"0": "inert"})

    def test_11_cache_hit_path_unchanged(self) -> None:
        method = _Method()
        individual = _Individual(cached=True)
        scores = method.evaluate_single_task([individual], "task-a")
        self.assertEqual(scores["candidate-a"]["score"], 0.25)
        self.assertFalse(any(name == "execute" for name, _ in method.calls))

    def test_12_uncached_path_calls_execution_hook(self) -> None:
        method = _Method()
        method.evaluate_single_task([_Individual()], "task-a")
        executions = [item for item in method.calls if item[0] == "execute"]
        self.assertEqual(executions, [("execute", 0)])

    def test_13_application_occurs_after_execution(self) -> None:
        method = _Method()
        method.evaluate_single_task([_Individual()], "task-a")
        names = [name for name, _ in method.calls]
        self.assertLess(names.index("execute"), names.index("apply"))

    def test_14_application_occurs_before_cache_registration(self) -> None:
        method = _Method()
        method.evaluate_single_task([_Individual()], "task-a")
        names = [name for name, _ in method.calls]
        self.assertLess(names.index("apply"), names.index("cache"))

    def test_15_application_occurs_before_success_event(self) -> None:
        method = _Method()
        method.evaluate_single_task([_Individual()], "task-a")
        names = [name for name, _ in method.calls]
        self.assertLess(names.index("apply"), len(names) - 1)
        self.assertEqual(method.calls[-1][1], "candidate_task_request_finished")

    def test_16_failure_does_not_call_application(self) -> None:
        method = _Method()
        method.evaluate_single_task([_Individual(fail=True)], "task-a")
        self.assertFalse(any(name == "apply" for name, _ in method.calls))

    def test_17_failure_does_not_register_cache(self) -> None:
        method = _Method()
        method.evaluate_single_task([_Individual(fail=True)], "task-a")
        self.assertFalse(any(name == "cache" for name, _ in method.calls))

    def test_18_request_ordinal_unchanged(self) -> None:
        method = _Method()
        individuals = [_Individual("a"), _Individual("b")]
        method.evaluate_single_task(individuals, "task-a")
        self.assertEqual(
            [call["request_ordinal"] for call in method.hook_arguments],
            [0, 1],
        )

    def test_19_attempt_index_exactly_one(self) -> None:
        method = _Method()
        method.evaluate_single_task([_Individual()], "task-a")
        self.assertEqual(method.hook_arguments[0]["attempt_index"], 1)

    def test_20_scalar_result_mapping_unchanged(self) -> None:
        individual = _Individual()
        result = _execute(_Method(), individual)
        self.assertEqual(
            result,
            {"id": "candidate-a", "path": "/tmp/candidate-a", "score": 0.75},
        )

    def test_21_evaluation_event_ordering_unchanged(self) -> None:
        method = _Method()
        method.evaluate_single_task([_Individual()], "task-a")
        self.assertEqual(
            [event["event_kind"] for event in method.events],
            [
                "candidate_task_request_started",
                "candidate_task_request_finished",
            ],
        )

    def test_22_no_genome_mo_or_vamos_import(self) -> None:
        self.assertNotIn("genome_mo", sys.modules)
        self.assertNotIn("vamos", sys.modules)

    def test_23_no_model_network_or_real_evaluator(self) -> None:
        individual = _Individual()
        _execute(_Method(), individual)
        self.assertEqual(len(individual.fitness_calls), 1)
        self.assertIsInstance(individual.fitness_calls[0]["llm"], object)

    def test_24_no_dirty_worktree_dependent_guard(self) -> None:
        source = inspect.getsource(BaseMethod.execute_candidate_task_attempt)
        self.assertNotIn("git diff", source)
        self.assertNotIn("git status", source)


if __name__ == "__main__":
    unittest.main()
