"""Model-free tests for backward-compatible evaluation cache contexts."""

from __future__ import annotations

import inspect
import math
import subprocess
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.base.base_individual import BaseIndividual
from src.base.base_method import BaseMethod


ARTIFACT_HOOK_SHA = "a7699f2dfebf4f44bc528b659887393272f7542f"
ARTIFACT_HOOK_PARENT = "031cd42290fe2b81eec0eea24b48df5b3cf45d19"


class _Individual:
    def __init__(
        self,
        candidate_id: str = "candidate-a",
        *,
        cached: bool = False,
        fail: bool = False,
        score: float = 0.5,
    ) -> None:
        self.id = candidate_id
        self.weight_path = f"/tmp/{candidate_id}"
        self.evaluated = {"task-a": cached}
        self.task_scores = {"task-a": score} if cached else {}
        self.fail = fail
        self.score = score
        self.fitness_calls: list[tuple[str, bool | None]] = []
        self.fitness_score = -100.0

    def is_task_evaluation_cached(
        self,
        *,
        task: str,
        return_predictions: bool = False,
    ) -> bool:
        return bool(self.evaluated.get(task, False)) and not return_predictions

    def fitness(
        self,
        *,
        task: str,
        lora_path: str,
        cache_hit_override: bool | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        self.fitness_calls.append((task, cache_hit_override))
        if cache_hit_override:
            return {
                "id": self.id,
                "path": lora_path,
                "score": self.task_scores[task],
            }
        if self.fail:
            raise RuntimeError("inert evaluation failure")
        self.task_scores[task] = self.score
        self.evaluated[task] = True
        return {"id": self.id, "path": lora_path, "score": self.score}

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
        self.tasks = ["task-a"]
        self.task_weights = [1.0]
        self.max_workers = 1
        self.llms = [object()]
        self.max_valid_samples = 8
        self.model_name_or_path = "model"
        self.events: list[dict[str, Any]] = []
        self.contexts: dict[tuple[str, str, str], str | None] = {}
        self.decisions: dict[tuple[str, str, str], bool] = {}
        self.resolver_calls: list[tuple[str, str, str]] = []
        self.decision_calls: list[tuple[str, str, str, str | None]] = []
        self.registration_calls: list[
            tuple[str, str, str, str | None, bool]
        ] = []
        self.resolver_error = False
        self.decision_error = False
        self.registration_error = False

    def search(self) -> None:
        return None

    def on_evaluation_event(self, event: Mapping[str, Any]) -> None:
        self.events.append(dict(event))

    def get_evaluation_cache_context(
        self,
        *,
        individual: Any,
        task_name: str,
        split: str,
    ) -> str | None:
        key = (str(individual.id), task_name, split)
        self.resolver_calls.append(key)
        if self.resolver_error:
            raise LookupError("resolver failed")
        return self.contexts.get(key)

    def is_evaluation_cache_hit(
        self,
        *,
        individual: Any,
        task_name: str,
        split: str,
        cache_context: str | None,
    ) -> bool:
        key = (str(individual.id), task_name, split)
        self.decision_calls.append((*key, cache_context))
        if self.decision_error:
            raise LookupError("decision failed")
        if key in self.decisions:
            return self.decisions[key]
        return super().is_evaluation_cache_hit(
            individual=individual,
            task_name=task_name,
            split=split,
            cache_context=cache_context,
        )

    def record_evaluation_cache_context(
        self,
        *,
        individual: Any,
        task_name: str,
        split: str,
        cache_context: str | None,
    ) -> None:
        assigned = task_name in individual.task_scores
        self.registration_calls.append(
            (
                str(individual.id),
                task_name,
                split,
                cache_context,
                assigned,
            )
        )
        if self.registration_error:
            raise LookupError("registration failed")


class _BareMethod(BaseMethod):
    def search(self) -> None:
        return None


def _events(method: _Method, kind: str) -> list[dict[str, Any]]:
    return [event for event in method.events if event["event_kind"] == kind]


class EvaluationCacheContextHookTests(unittest.TestCase):
    def test_01_resolver_exists(self) -> None:
        self.assertTrue(callable(BaseMethod.get_evaluation_cache_context))

    def test_02_resolver_signature(self) -> None:
        parameters = inspect.signature(
            BaseMethod.get_evaluation_cache_context
        ).parameters
        self.assertEqual(
            tuple(parameters),
            ("self", "individual", "task_name", "split"),
        )

    def test_03_hit_decision_exists(self) -> None:
        self.assertTrue(callable(BaseMethod.is_evaluation_cache_hit))

    def test_04_hit_decision_signature(self) -> None:
        parameters = inspect.signature(
            BaseMethod.is_evaluation_cache_hit
        ).parameters
        self.assertEqual(
            tuple(parameters),
            ("self", "individual", "task_name", "split", "cache_context"),
        )

    def test_05_registration_exists(self) -> None:
        self.assertTrue(callable(BaseMethod.record_evaluation_cache_context))

    def test_06_registration_signature(self) -> None:
        parameters = inspect.signature(
            BaseMethod.record_evaluation_cache_context
        ).parameters
        self.assertEqual(
            tuple(parameters),
            ("self", "individual", "task_name", "split", "cache_context"),
        )

    def test_07_default_resolver_returns_none(self) -> None:
        method = object.__new__(_BareMethod)
        self.assertIsNone(
            method.get_evaluation_cache_context(
                individual=object(), task_name="task", split="valid"
            )
        )

    def test_08_default_hit_uses_legacy_predicate(self) -> None:
        method = object.__new__(_BareMethod)
        item = _Individual(cached=True)
        self.assertTrue(
            method.is_evaluation_cache_hit(
                individual=item,
                task_name="task-a",
                split="valid",
                cache_context=None,
            )
        )

    def test_09_default_registration_is_noop(self) -> None:
        method = object.__new__(_BareMethod)
        self.assertIsNone(
            method.record_evaluation_cache_context(
                individual=object(),
                task_name="task",
                split="valid",
                cache_context=None,
            )
        )

    def test_10_scalar_cache_hit_is_unchanged(self) -> None:
        method = _Method()
        item = _Individual(cached=True)
        method.evaluate([item])
        self.assertEqual(item.fitness_calls, [("task-a", True)])

    def test_11_scalar_cache_miss_is_unchanged(self) -> None:
        method = _Method()
        item = _Individual()
        method.evaluate([item])
        self.assertEqual(item.fitness_calls, [("task-a", False)])

    def test_12_prediction_cache_bypass_is_unchanged(self) -> None:
        item = object.__new__(BaseIndividual)
        item.evaluated = {"task-a": True}
        self.assertFalse(
            item.is_task_evaluation_cached(
                task="task-a", return_predictions=True
            )
        )

    def test_13_context_is_resolved_once(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        self.assertEqual(
            method.resolver_calls,
            [("candidate-a", "task-a", "valid")],
        )

    def test_14_context_reaches_decision_unchanged(self) -> None:
        method = _Method()
        key = ("candidate-a", "task-a", "valid")
        method.contexts[key] = "a" * 64
        method.evaluate([_Individual()])
        self.assertEqual(method.decision_calls[0][-1], "a" * 64)

    def test_15_successful_context_registered_once(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        self.assertEqual(len(method.registration_calls), 1)

    def test_16_failed_evaluation_is_not_registered(self) -> None:
        method = _Method()
        method.evaluate([_Individual(fail=True)])
        self.assertEqual(method.registration_calls, [])

    def test_17_nonfinite_evaluation_is_not_registered(self) -> None:
        method = _Method()
        method.evaluate([_Individual(score=math.inf)])
        self.assertEqual(method.registration_calls, [])

    def test_18_registration_follows_score_assignment(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        self.assertTrue(method.registration_calls[0][-1])

    def test_19_resolver_exception_precedes_execution(self) -> None:
        method = _Method()
        method.resolver_error = True
        item = _Individual()
        with self.assertRaisesRegex(LookupError, "resolver failed"):
            method.evaluate([item])
        self.assertEqual(item.fitness_calls, [])

    def test_20_decision_exception_precedes_execution(self) -> None:
        method = _Method()
        method.decision_error = True
        item = _Individual()
        with self.assertRaisesRegex(LookupError, "decision failed"):
            method.evaluate([item])
        self.assertEqual(item.fitness_calls, [])

    def test_21_registration_exception_propagates(self) -> None:
        method = _Method()
        method.registration_error = True
        item = _Individual()
        with self.assertRaisesRegex(LookupError, "registration failed"):
            method.evaluate([item])
        self.assertIn("task-a", item.task_scores)

    def test_22_task_start_has_context(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        events = _events(method, "candidate_task_request_started")
        self.assertIn("cache_context", events[0])

    def test_23_task_finish_has_context(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        events = _events(method, "candidate_task_request_finished")
        self.assertIn("cache_context", events[0])

    def test_24_vector_start_has_ordered_contexts(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        event = _events(method, "candidate_vector_request_started")[0]
        self.assertEqual(event["ordered_task_cache_contexts"], [["task-a", None]])

    def test_25_vector_finish_has_ordered_contexts(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        event = _events(method, "candidate_vector_request_finished")[0]
        self.assertEqual(event["ordered_task_cache_contexts"], [["task-a", None]])

    def test_26_default_context_is_not_observable(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        event = _events(method, "candidate_task_request_started")[0]
        self.assertFalse(event["cache_context_observable"])

    def test_27_custom_context_is_observable(self) -> None:
        method = _Method()
        method.contexts[("candidate-a", "task-a", "valid")] = "b" * 64
        method.evaluate([_Individual()])
        event = _events(method, "candidate_task_request_started")[0]
        self.assertTrue(event["cache_context_observable"])

    def test_28_default_decision_source(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        event = _events(method, "candidate_task_request_started")[0]
        self.assertEqual(event["cache_decision_source"], "upstream-legacy")

    def test_29_custom_decision_source(self) -> None:
        method = _Method()
        method.contexts[("candidate-a", "task-a", "valid")] = "c" * 64
        method.evaluate([_Individual()])
        event = _events(method, "candidate_task_request_started")[0]
        self.assertEqual(
            event["cache_decision_source"],
            "genome-mo-context-fingerprint",
        )

    def test_30_default_provenance_complete_is_false(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        event = _events(method, "candidate_vector_request_started")[0]
        self.assertFalse(event["provenance_complete_cache_contexts"])

    def test_31_complete_custom_contexts_are_true(self) -> None:
        method = _Method()
        method.contexts[("candidate-a", "task-a", "valid")] = "d" * 64
        method.evaluate([_Individual()])
        event = _events(method, "candidate_vector_request_started")[0]
        self.assertTrue(event["provenance_complete_cache_contexts"])

    def test_32_missing_custom_context_is_false(self) -> None:
        method = _Method()
        method.tasks = ["task-a", "task-b"]
        method.task_weights = [0.5, 0.5]
        item = _Individual()
        item.score = 0.5
        method.contexts[("candidate-a", "task-a", "valid")] = "e" * 64
        method.evaluate([item])
        event = _events(method, "candidate_vector_request_started")[0]
        self.assertFalse(event["provenance_complete_cache_contexts"])

    def test_33_task_order_is_preserved(self) -> None:
        method = _Method()
        method.tasks = ["task-b", "task-a"]
        method.task_weights = [0.5, 0.5]
        method.evaluate([_Individual()])
        event = _events(method, "candidate_vector_request_started")[0]
        self.assertEqual(event["task_names"], ["task-b", "task-a"])

    def test_34_candidate_order_is_preserved(self) -> None:
        method = _Method()
        method.evaluate([_Individual("b"), _Individual("a")])
        events = _events(method, "candidate_vector_request_started")
        self.assertEqual([event["candidate_id"] for event in events], ["b", "a"])

    def test_35_request_ordinals_are_unchanged(self) -> None:
        method = _Method()
        method.evaluate([_Individual("b"), _Individual("a")])
        starts = _events(method, "candidate_task_request_started")
        self.assertEqual([event["request_ordinal"] for event in starts], [0, 1])

    def test_36_event_order_is_unchanged(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        self.assertEqual(
            [event["event_kind"] for event in method.events],
            [
                "candidate_vector_request_started",
                "candidate_task_request_started",
                "candidate_task_request_finished",
                "candidate_vector_request_finished",
            ],
        )

    def test_37_accounting_event_count_is_unchanged(self) -> None:
        method = _Method()
        method.evaluate([_Individual()])
        self.assertEqual(len(method.events), 4)

    def test_38_failed_vector_accounting_is_unchanged(self) -> None:
        method = _Method()
        method.evaluate([_Individual(fail=True)])
        finish = _events(method, "candidate_vector_request_finished")[0]
        self.assertFalse(finish["success"])

    def test_39_deterministic_hooks_are_unchanged(self) -> None:
        source = inspect.getsource(BaseMethod.create_candidate_id)
        self.assertIn("uuid.uuid4().hex", source)

    def test_40_artifact_hooks_are_unchanged(self) -> None:
        source = inspect.getsource(BaseMethod.on_candidate_artifact_event)
        self.assertIn("return None", source)

    def test_41_lifecycle_hooks_are_unchanged(self) -> None:
        root = Path(__file__).resolve().parents[1]
        path = root / "src" / "genome" / "genome.py"
        self.assertIn("def finalize_results", path.read_text(encoding="utf-8"))

    def test_42_variation_hooks_are_unchanged(self) -> None:
        root = Path(__file__).resolve().parents[1]
        path = root / "src" / "genome" / "genome.py"
        self.assertIn("def compute_crossover_weights", path.read_text(encoding="utf-8"))

    def test_43_scalar_weighted_mapping_is_unchanged(self) -> None:
        method = _Method()
        result = method.evaluate([_Individual(score=0.75)])
        self.assertEqual(result["candidate-a"]["weighted_score"], 0.75)

    def test_44_scalar_task_score_mutation_is_unchanged(self) -> None:
        method = _Method()
        item = _Individual(score=0.75)
        method.evaluate([item])
        self.assertEqual(item.task_scores, {"task-a": 0.75})

    def test_45_default_hooks_retain_no_individual(self) -> None:
        method = object.__new__(_BareMethod)
        before = vars(method).copy()
        method.record_evaluation_cache_context(
            individual=object(),
            task_name="task",
            split="valid",
            cache_context=None,
        )
        self.assertEqual(vars(method), before)

    def test_46_default_hooks_mutate_no_event(self) -> None:
        method = object.__new__(_BareMethod)
        event = {"value": [1, 2]}
        method.on_evaluation_event(event)
        self.assertEqual(event, {"value": [1, 2]})

    def test_47_no_genome_mo_import(self) -> None:
        source = inspect.getsource(BaseMethod.get_evaluation_cache_context)
        self.assertNotIn("genome_mo", source.lower())

    def test_48_no_vamos_import(self) -> None:
        source = inspect.getsource(BaseMethod.is_evaluation_cache_hit)
        self.assertNotIn("vamos", source.lower())

    def test_49_no_model_load(self) -> None:
        source = inspect.getsource(BaseMethod.get_evaluation_cache_context)
        self.assertNotIn("model.from_pretrained", source.lower())

    def test_50_no_tokenizer_load(self) -> None:
        source = inspect.getsource(BaseMethod.get_evaluation_cache_context)
        self.assertNotIn("tokenizer", source.lower())

    def test_51_no_network(self) -> None:
        source = inspect.getsource(BaseMethod.get_evaluation_cache_context)
        self.assertNotIn("request", source.lower())

    def test_52_no_evaluator(self) -> None:
        source = inspect.getsource(BaseMethod.get_evaluation_cache_context)
        self.assertNotIn("evaluator", source.lower())

    def test_53_no_real_merge(self) -> None:
        source = inspect.getsource(BaseMethod.get_evaluation_cache_context)
        self.assertNotIn("merge_lora", source.lower())

    def test_54_no_global_rng_seed(self) -> None:
        source = inspect.getsource(BaseMethod.get_evaluation_cache_context)
        self.assertNotIn("seed(", source)

    def test_55_no_dirty_worktree_guard(self) -> None:
        root = Path(__file__).resolve().parents[1]
        sources = "\n".join(
            (root / relative_path).read_text(encoding="utf-8")
            for relative_path in (
                "src/base/base_method.py",
                "src/base/base_individual.py",
            )
        )
        self.assertNotIn("git diff HEAD", sources)

    def test_56_historical_scope_is_commit_stable(self) -> None:
        root = Path(__file__).resolve().parents[1]
        ancestry = subprocess.run(
            ("git", "rev-list", "--parents", "-n", "1", ARTIFACT_HOOK_SHA),
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        self.assertEqual(ancestry, [ARTIFACT_HOOK_SHA, ARTIFACT_HOOK_PARENT])


if __name__ == "__main__":
    unittest.main()
