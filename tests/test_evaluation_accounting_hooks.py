"""Model-free tests for observational evaluation accounting hooks."""

from __future__ import annotations

import inspect
import json
import math
import time
import unittest
from collections.abc import Mapping
from typing import Any

from src.base.base_individual import BaseIndividual
from src.base.base_method import BaseMethod, EVALUATION_EVENT_SCHEMA


class _Individual:
    def __init__(
        self,
        candidate_id: str,
        scores: dict[str, float],
        *,
        cached: tuple[str, ...] = (),
        failures: tuple[str, ...] = (),
        delays: dict[str, float] | None = None,
    ) -> None:
        self.id = candidate_id
        self.weight_path = f"/tmp/{candidate_id}"
        self.scores = dict(scores)
        self.evaluated = {task: True for task in cached}
        self.task_scores = {task: scores[task] for task in cached}
        self.failures = set(failures)
        self.delays = {} if delays is None else dict(delays)
        self.fitness_score = -100.0
        self.fitness_calls: list[str] = []

    def is_task_evaluation_cached(
        self,
        *,
        task: str,
        return_predictions: bool = False,
    ) -> bool:
        return bool(self.evaluated.get(task, False)) and not return_predictions

    def fitness(self, *, task: str, lora_path: str, **_: Any) -> dict[str, Any]:
        self.fitness_calls.append(task)
        delay = self.delays.get(task, 0.0)
        if delay:
            time.sleep(delay)
        if self.is_task_evaluation_cached(task=task):
            return {
                "id": self.id,
                "path": lora_path,
                "score": self.task_scores[task],
            }
        if task in self.failures:
            raise RuntimeError(f"failed-{self.id}-{task}-" + "x" * 600)
        score = self.scores[task]
        self.task_scores[task] = score
        self.evaluated[task] = True
        return {"id": self.id, "path": lora_path, "score": score}

    def update_fitness(
        self,
        tasks: list[str],
        task_weights: list[float],
    ) -> None:
        self.fitness_score = sum(
            self.task_scores[task] * weight
            for task, weight in zip(tasks, task_weights)
        )


class _Method(BaseMethod):
    def __init__(self) -> None:
        self.tasks = ["task-a", "task-b"]
        self.task_weights = [0.25, 0.75]
        self.max_workers = 2
        self.llms = [object(), object()]
        self.max_valid_samples = 8
        self.model_name_or_path = "model"
        self.events: list[dict[str, Any]] = []
        self.fail_on_kind: str | None = None

    def search(self) -> None:
        return None

    def on_evaluation_event(self, event: Mapping[str, Any]) -> None:
        if event["event_kind"] == self.fail_on_kind:
            raise LookupError("hook-failed")
        self.events.append(dict(event))


def _individuals() -> list[_Individual]:
    return [
        _Individual("candidate-b", {"task-a": 0.2, "task-b": 0.6}),
        _Individual("candidate-a", {"task-a": 0.8, "task-b": 0.4}),
    ]


def _events(method: _Method, kind: str) -> list[dict[str, Any]]:
    return [event for event in method.events if event["event_kind"] == kind]


class EvaluationAccountingHookTests(unittest.TestCase):
    def test_01_hook_exists(self) -> None:
        self.assertTrue(callable(BaseMethod.on_evaluation_event))

    def test_02_hook_signature(self) -> None:
        signature = inspect.signature(BaseMethod.on_evaluation_event)
        self.assertEqual(tuple(signature.parameters), ("self", "event"))

    def test_03_default_hook_is_noop(self) -> None:
        self.assertIsNone(
            BaseMethod.on_evaluation_event(_Method(), {"value": 1})
        )

    def test_04_exact_schema(self) -> None:
        self.assertEqual(EVALUATION_EVENT_SCHEMA, "genome.evaluation-event/v1")

    def test_05_cache_probe_exists(self) -> None:
        self.assertTrue(callable(BaseIndividual.is_task_evaluation_cached))

    def test_06_cache_probe_signature(self) -> None:
        parameters = inspect.signature(
            BaseIndividual.is_task_evaluation_cached
        ).parameters
        self.assertEqual(tuple(parameters), ("self", "task", "return_predictions"))

    def test_07_cache_probe_false_when_unknown(self) -> None:
        item = object.__new__(BaseIndividual)
        item.evaluated = {}
        self.assertFalse(item.is_task_evaluation_cached(task="task-a"))

    def test_08_cache_probe_true_when_evaluated(self) -> None:
        item = object.__new__(BaseIndividual)
        item.evaluated = {"task-a": True}
        self.assertTrue(item.is_task_evaluation_cached(task="task-a"))

    def test_09_predictions_bypass_cache(self) -> None:
        item = object.__new__(BaseIndividual)
        item.evaluated = {"task-a": True}
        self.assertFalse(
            item.is_task_evaluation_cached(
                task="task-a",
                return_predictions=True,
            )
        )

    def test_10_scalar_result_is_preserved(self) -> None:
        method = _Method()
        result = method.evaluate(_individuals())
        self.assertAlmostEqual(result["candidate-b"]["weighted_score"], 0.5)

    def test_11_all_four_kinds_are_emitted(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        self.assertEqual(
            {event["event_kind"] for event in method.events},
            {
                "candidate_vector_request_started",
                "candidate_task_request_started",
                "candidate_task_request_finished",
                "candidate_vector_request_finished",
            },
        )

    def test_12_event_count_for_two_by_two(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        self.assertEqual(len(method.events), 12)

    def test_13_every_event_has_schema(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        self.assertTrue(
            all(
                event["schema_version"] == EVALUATION_EVENT_SCHEMA
                for event in method.events
            )
        )

    def test_14_events_are_json_compatible(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        json.dumps(method.events, allow_nan=False)

    def test_15_candidate_ordinals_follow_input(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        starts = _events(method, "candidate_vector_request_started")
        self.assertEqual(
            [(event["candidate_id"], event["candidate_ordinal"]) for event in starts],
            [("candidate-b", 0), ("candidate-a", 1)],
        )

    def test_16_task_ordinals_follow_configuration(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        starts = _events(method, "candidate_task_request_started")
        by_task = {(event["task_name"], event["task_ordinal"]) for event in starts}
        self.assertEqual(by_task, {("task-a", 0), ("task-b", 1)})

    def test_17_request_ordinals_are_preassigned(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        starts = _events(method, "candidate_task_request_started")
        observed = {
            (event["candidate_ordinal"], event["task_ordinal"]): (
                event["request_ordinal"]
            )
            for event in starts
        }
        self.assertEqual(observed, {(0, 0): 0, (1, 0): 2, (0, 1): 1, (1, 1): 3})

    def test_18_vector_start_precedes_task_start(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        first_task = next(
            index
            for index, event in enumerate(method.events)
            if event["event_kind"] == "candidate_task_request_started"
        )
        self.assertTrue(
            all(
                event["event_kind"] == "candidate_vector_request_started"
                for event in method.events[:first_task]
            )
        )

    def test_19_task_finish_precedes_vector_finish(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        first_vector_finish = next(
            index
            for index, event in enumerate(method.events)
            if event["event_kind"] == "candidate_vector_request_finished"
        )
        last_task_finish = max(
            index
            for index, event in enumerate(method.events)
            if event["event_kind"] == "candidate_task_request_finished"
        )
        self.assertLess(last_task_finish, first_vector_finish)

    def test_20_vector_task_names_are_ordered(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        start = _events(method, "candidate_vector_request_started")[0]
        self.assertEqual(start["task_names"], ["task-a", "task-b"])

    def test_21_uncached_vector_is_marked(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        start = _events(method, "candidate_vector_request_started")[0]
        self.assertTrue(start["uncached_vector_started"])

    def test_22_uncached_vector_is_not_complete_hit(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        start = _events(method, "candidate_vector_request_started")[0]
        self.assertFalse(start["complete_cache_hit"])

    def test_23_complete_cache_hit_is_marked(self) -> None:
        item = _Individual(
            "cached",
            {"task-a": 0.2, "task-b": 0.4},
            cached=("task-a", "task-b"),
        )
        method = _Method()
        method.evaluate([item])
        start = _events(method, "candidate_vector_request_started")[0]
        self.assertTrue(start["complete_cache_hit"])

    def test_24_complete_hit_does_not_start_uncached_vector(self) -> None:
        item = _Individual(
            "cached",
            {"task-a": 0.2, "task-b": 0.4},
            cached=("task-a", "task-b"),
        )
        method = _Method()
        method.evaluate([item])
        start = _events(method, "candidate_vector_request_started")[0]
        self.assertFalse(start["uncached_vector_started"])

    def test_25_partial_cache_starts_uncached_vector(self) -> None:
        item = _Individual(
            "partial",
            {"task-a": 0.2, "task-b": 0.4},
            cached=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        start = _events(method, "candidate_vector_request_started")[0]
        self.assertTrue(start["uncached_vector_started"])

    def test_26_cached_task_request_is_marked(self) -> None:
        item = _Individual(
            "partial",
            {"task-a": 0.2, "task-b": 0.4},
            cached=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        starts = _events(method, "candidate_task_request_started")
        self.assertTrue(starts[0]["cache_hit"])

    def test_27_uncached_task_request_is_marked(self) -> None:
        item = _Individual(
            "partial",
            {"task-a": 0.2, "task-b": 0.4},
            cached=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        starts = _events(method, "candidate_task_request_started")
        self.assertFalse(starts[1]["cache_hit"])

    def test_28_attempt_index_is_one(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        task_events = [
            event for event in method.events if "task_name" in event
        ]
        self.assertTrue(all(event["attempt_index"] == 1 for event in task_events))

    def test_29_prompt_attempts_are_unobservable(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        task_events = [
            event for event in method.events if "task_name" in event
        ]
        self.assertTrue(
            all(event["prompt_attempts_observable"] is False for event in task_events)
        )

    def test_30_task_success_has_finite_score(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        finishes = _events(method, "candidate_task_request_finished")
        self.assertTrue(all(math.isfinite(event["score"]) for event in finishes))

    def test_31_task_success_has_null_error(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        finish = _events(method, "candidate_task_request_finished")[0]
        self.assertIsNone(finish["error_type"])
        self.assertIsNone(finish["error_message"])

    def test_32_task_duration_is_nonnegative_int(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        finishes = _events(method, "candidate_task_request_finished")
        self.assertTrue(
            all(type(event["duration_ns"]) is int for event in finishes)
        )
        self.assertTrue(all(event["duration_ns"] >= 0 for event in finishes))

    def test_33_first_task_failure_is_recorded(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        finish = _events(method, "candidate_task_request_finished")[0]
        self.assertFalse(finish["success"])

    def test_34_failure_has_null_score(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        finish = _events(method, "candidate_task_request_finished")[0]
        self.assertIsNone(finish["score"])

    def test_35_failure_has_exception_class(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        finish = _events(method, "candidate_task_request_finished")[0]
        self.assertEqual(finish["error_type"], "RuntimeError")

    def test_36_failure_message_is_bounded(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        finish = _events(method, "candidate_task_request_finished")[0]
        self.assertLessEqual(len(finish["error_message"]), 512)

    def test_37_failed_vector_start_still_marks_uncached(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        start = _events(method, "candidate_vector_request_started")[0]
        self.assertTrue(start["uncached_vector_started"])

    def test_38_failed_vector_has_raw_null(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        finish = _events(method, "candidate_vector_request_finished")[0]
        self.assertEqual(finish["ordered_task_scores"][0], ["task-a", None])

    def test_39_failed_vector_is_unsuccessful(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        finish = _events(method, "candidate_vector_request_finished")[0]
        self.assertFalse(finish["success"])

    def test_40_failed_vector_counts_tasks(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-a",),
        )
        method = _Method()
        method.evaluate([item])
        finish = _events(method, "candidate_vector_request_finished")[0]
        self.assertEqual(finish["successful_task_count"], 1)
        self.assertEqual(finish["failed_task_count"], 1)

    def test_41_first_task_failure_preserves_omission(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-a",),
        )
        method = _Method()
        self.assertEqual(method.evaluate([item]), {})

    def test_42_later_task_failure_preserves_key_error(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-b",),
        )
        method = _Method()
        with self.assertRaises(KeyError):
            method.evaluate([item])

    def test_43_later_failure_still_finishes_vector(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2, "task-b": 0.4},
            failures=("task-b",),
        )
        method = _Method()
        with self.assertRaises(KeyError):
            method.evaluate([item])
        self.assertEqual(
            len(_events(method, "candidate_vector_request_finished")),
            1,
        )

    def test_44_successful_vector_has_ordered_raw_scores(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        finish = _events(method, "candidate_vector_request_finished")[0]
        self.assertEqual(
            finish["ordered_task_scores"],
            [["task-a", 0.2], ["task-b", 0.6]],
        )

    def test_45_successful_vector_has_weighted_score(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        finish = _events(method, "candidate_vector_request_finished")[0]
        self.assertAlmostEqual(finish["weighted_score"], 0.5)

    def test_46_successful_vector_counts_tasks(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        finish = _events(method, "candidate_vector_request_finished")[0]
        self.assertEqual(finish["successful_task_count"], 2)
        self.assertEqual(finish["failed_task_count"], 0)

    def test_47_vector_duration_is_nonnegative_int(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        finish = _events(method, "candidate_vector_request_finished")[0]
        self.assertIs(type(finish["duration_ns"]), int)
        self.assertGreaterEqual(finish["duration_ns"], 0)

    def test_48_split_is_propagated(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1], split="test")
        self.assertTrue(all(event["split"] == "test" for event in method.events))

    def test_49_completion_order_cannot_change_request_ordinals(self) -> None:
        items = _individuals()
        items[0].delays = {"task-a": 0.02}
        method = _Method()
        method.evaluate(items)
        starts = _events(method, "candidate_task_request_started")
        expected = {
            (event["candidate_ordinal"], event["task_ordinal"]): (
                event["request_ordinal"]
            )
            for event in starts
        }
        self.assertEqual(expected[(0, 0)], 0)
        self.assertEqual(expected[(1, 0)], 2)

    def test_50_input_candidate_order_is_preserved_in_vectors(self) -> None:
        method = _Method()
        method.evaluate(_individuals())
        finishes = _events(method, "candidate_vector_request_finished")
        self.assertEqual(
            [event["candidate_id"] for event in finishes],
            ["candidate-b", "candidate-a"],
        )

    def test_51_repeated_evaluation_becomes_complete_cache_hit(self) -> None:
        items = _individuals()[:1]
        method = _Method()
        method.evaluate(items)
        method.events.clear()
        method.evaluate(items)
        start = _events(method, "candidate_vector_request_started")[0]
        self.assertTrue(start["complete_cache_hit"])

    def test_52_cached_requests_preserve_scalar_scores(self) -> None:
        items = _individuals()[:1]
        method = _Method()
        first = method.evaluate(items)
        second = method.evaluate(items)
        self.assertEqual(first, second)

    def test_53_fitness_mutation_is_preserved(self) -> None:
        item = _individuals()[0]
        method = _Method()
        method.evaluate([item])
        self.assertAlmostEqual(item.fitness_score, 0.5)

    def test_54_cached_fitness_boundary_is_still_called(self) -> None:
        item = _Individual(
            "cached",
            {"task-a": 0.2, "task-b": 0.4},
            cached=("task-a", "task-b"),
        )
        method = _Method()
        method.evaluate([item])
        self.assertEqual(item.fitness_calls, ["task-a", "task-b"])

    def test_55_empty_population_emits_no_events(self) -> None:
        method = _Method()
        self.assertEqual(method.evaluate([]), {})
        self.assertEqual(method.events, [])

    def test_56_standalone_task_evaluation_assigns_ordinals(self) -> None:
        method = _Method()
        method.evaluate_single_task(_individuals(), "task-b")
        starts = _events(method, "candidate_task_request_started")
        self.assertEqual([event["request_ordinal"] for event in starts], [1, 3])

    def test_57_standalone_task_failure_is_recorded(self) -> None:
        item = _Individual(
            "failed",
            {"task-a": 0.2},
            failures=("task-a",),
        )
        method = _Method()
        method.evaluate_single_task([item], "task-a")
        finish = _events(method, "candidate_task_request_finished")[0]
        self.assertFalse(finish["success"])

    def test_58_nonfinite_score_is_not_successful_event(self) -> None:
        item = _Individual("infinite", {"task-a": math.inf, "task-b": 0.4})
        method = _Method()
        method.evaluate([item])
        finish = _events(method, "candidate_task_request_finished")[0]
        self.assertFalse(finish["success"])
        self.assertIsNone(finish["score"])

    def test_59_hook_error_at_vector_start_propagates(self) -> None:
        method = _Method()
        method.fail_on_kind = "candidate_vector_request_started"
        with self.assertRaisesRegex(LookupError, "hook-failed"):
            method.evaluate(_individuals()[:1])

    def test_60_hook_error_at_task_start_propagates(self) -> None:
        method = _Method()
        method.fail_on_kind = "candidate_task_request_started"
        with self.assertRaisesRegex(LookupError, "hook-failed"):
            method.evaluate(_individuals()[:1])

    def test_61_hook_error_at_task_finish_propagates(self) -> None:
        method = _Method()
        method.fail_on_kind = "candidate_task_request_finished"
        with self.assertRaisesRegex(LookupError, "hook-failed"):
            method.evaluate(_individuals()[:1])

    def test_62_no_wall_clock_timestamp_is_emitted(self) -> None:
        method = _Method()
        method.evaluate(_individuals()[:1])
        self.assertTrue(
            all("timestamp" not in key for event in method.events for key in event)
        )

    def test_63_no_multiobjective_import_in_hook_source(self) -> None:
        source = inspect.getsource(BaseMethod.on_evaluation_event)
        self.assertNotIn("genome_mo", source)
        self.assertNotIn("vamos", source.lower())

    def test_64_no_dirty_worktree_guard(self) -> None:
        source = inspect.getsource(EvaluationAccountingHookTests)
        forbidden = "git " + "diff " + "HEAD"
        self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
