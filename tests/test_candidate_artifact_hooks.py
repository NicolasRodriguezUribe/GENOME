"""Model-free tests for observational candidate artifact hooks."""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from src.base.base_method import ARTIFACT_EVENT_SCHEMA, BaseMethod
from src.genome.genome import Genome
from src.genome.individual import Individual


_KINDS = {
    "candidate_artifact_planned",
    "candidate_artifact_ready",
    "candidate_artifact_failed",
}


class _Method(BaseMethod):
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.fail_on_kind: str | None = None

    def search(self) -> None:
        return None

    def on_candidate_artifact_event(
        self,
        event: Mapping[str, Any],
    ) -> None:
        if event["event_kind"] == self.fail_on_kind:
            raise LookupError("artifact-hook-failed")
        self.events.append(dict(event))


class _FakeIndividual:
    fail_save = False
    save_observer: Any = None

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)
        self.fitness_score = 1.0

    def save_individual(self, save_path: str) -> None:
        if self.save_observer is not None:
            self.save_observer("write")
        Path(save_path).mkdir(parents=True, exist_ok=True)
        if self.fail_save:
            raise OSError("save-failed-" + "x" * 700)


class _GenomeHarness(Genome):
    def __init__(self, workspace: str) -> None:
        self.workspace = workspace
        self.pools = ["parent-b", "parent-a"]
        self.N = 1
        self.seed = 17
        self.combine_method = "linear"
        self.cross_method = "linear"
        self.model_name_or_path = "model"
        self.individuals: list[Any] = []
        self.max_workers = 1
        self.global_max_fitness_score = 1.0
        self.events: list[dict[str, Any]] = []
        self.operations: list[str] = []
        self.fail_merge = False
        self.fail_on_kind: str | None = None
        self.identity_calls = 0

    def generate_pair_sequences(self, **_: Any) -> list[tuple[str, str]]:
        return [("parent-b", "parent-a")]

    def create_candidate_id(self, **_: Any) -> str:
        self.identity_calls += 1
        return "candidate-0"

    def compute_initial_merge_weights(self, **_: Any) -> list[float]:
        return [0.5, 0.5]

    def merge_lora_weights(self, **_: Any) -> dict[str, Any]:
        self.operations.append("merge")
        if self.fail_merge:
            raise RuntimeError("merge-failed")
        return {}

    def evaluate(self, **_: Any) -> dict[str, Any]:
        return {}

    def update_evaluated_state(self, **_: Any) -> None:
        return None

    def update_optimization_state(self, **_: Any) -> None:
        return None

    def report_progress(self, **_: Any) -> None:
        return None

    def select_mating_parents(self, **_: Any) -> list[tuple[Any, Any]]:
        return [(self.individuals[0], self.individuals[1])]

    def compute_crossover_weights(self, *_: Any, **__: Any) -> list[float]:
        return [0.5, 0.5]

    def on_candidate_artifact_event(
        self,
        event: Mapping[str, Any],
    ) -> None:
        self.operations.append(str(event["event_kind"]))
        if event["event_kind"] == self.fail_on_kind:
            raise LookupError("artifact-hook-failed")
        self.events.append(dict(event))


def _initial(
    *,
    preexisting: bool = False,
    fail_merge: bool = False,
    fail_save: bool = False,
    fail_on_kind: str | None = None,
) -> tuple[_GenomeHarness, Path, BaseException | None]:
    temporary = tempfile.TemporaryDirectory()
    workspace = Path(temporary.name)
    target = workspace / "individual_candidate-0"
    if preexisting:
        target.mkdir()
    method = _GenomeHarness(str(workspace))
    method._temporary = temporary  # type: ignore[attr-defined]
    method.fail_merge = fail_merge
    method.fail_on_kind = fail_on_kind
    _FakeIndividual.fail_save = fail_save
    _FakeIndividual.save_observer = method.operations.append
    error: BaseException | None = None
    initialize_result: object = None
    with (
        mock.patch("src.genome.genome.Individual", _FakeIndividual),
        mock.patch("src.genome.genome.load_lora_weight", return_value={}),
    ):
        try:
            initialize_result = method.initialize()
        except BaseException as caught:
            error = caught
    method.initialize_result = initialize_result  # type: ignore[attr-defined]
    _FakeIndividual.fail_save = False
    _FakeIndividual.save_observer = None
    return method, target, error


def _crossover(
    *,
    fail_merge: bool = False,
    fail_save: bool = False,
) -> tuple[_GenomeHarness, Path, BaseException | None]:
    temporary = tempfile.TemporaryDirectory()
    workspace = Path(temporary.name)
    method = _GenomeHarness(str(workspace))
    method._temporary = temporary  # type: ignore[attr-defined]
    method.N = 2
    method.individuals = [
        SimpleNamespace(id="parent-2", x={}, fitness_score=1.0),
        SimpleNamespace(id="parent-1", x={}, fitness_score=1.0),
    ]
    method.fail_merge = fail_merge
    _FakeIndividual.fail_save = fail_save
    error: BaseException | None = None
    with mock.patch("src.genome.genome.Individual", _FakeIndividual):
        try:
            method.crossover(method="random", step=4)
        except BaseException as caught:
            error = caught
    _FakeIndividual.fail_save = False
    return method, workspace / "individual_candidate-0", error


def _mutation(
    *,
    rate: float = 1.0,
    fail_save: bool = False,
    fail_hook_kind: str | None = None,
) -> tuple[Individual | None, _Method, BaseException | None, int]:
    temporary = tempfile.TemporaryDirectory()
    parent_path = Path(temporary.name) / "individual-parent"
    parent_path.mkdir()
    individual = object.__new__(Individual)
    individual.id = "parent"
    individual.x = {}
    individual.weight_path = str(parent_path)
    individual.fitness_score = 1.0
    individual.model_name_or_path = "model"
    individual.config_path = "config"
    individual._has_tokenizer_override = True
    individual._tokenizer_override = object()
    method = _Method()
    method.fail_on_kind = fail_hook_kind
    identity_calls = 0

    def identity() -> str:
        nonlocal identity_calls
        identity_calls += 1
        return "mutation-0"

    def save(**kwargs: Any) -> None:
        Path(kwargs["lora_path"]).mkdir(parents=True, exist_ok=True)
        if fail_save:
            raise OSError("mutation-save-failed-" + "y" * 700)

    result: Individual | None = None
    error: BaseException | None = None
    with (
        mock.patch("src.genome.individual.random.random", return_value=0.5),
        mock.patch("src.genome.individual.save_lora_weight", side_effect=save),
    ):
        try:
            result = individual.mutation(
                individual_mutation_rate=rate,
                gene_mutation_rate=0.0,
                candidate_id_factory=identity,
                candidate_artifact_event_callback=(
                    method._emit_candidate_artifact_event
                ),
                candidate_artifact_step=7,
                candidate_artifact_ordinal=3,
            )
        except BaseException as caught:
            error = caught
    method._temporary = temporary  # type: ignore[attr-defined]
    return result, method, error, identity_calls


class CandidateArtifactHookTests(unittest.TestCase):
    def test_01_hook_exists(self) -> None:
        self.assertTrue(callable(BaseMethod.on_candidate_artifact_event))

    def test_02_hook_signature(self) -> None:
        signature = inspect.signature(BaseMethod.on_candidate_artifact_event)
        self.assertEqual(tuple(signature.parameters), ("self", "event"))

    def test_03_default_noop(self) -> None:
        method = _Method()
        self.assertIsNone(
            BaseMethod.on_candidate_artifact_event(method, {"value": 1})
        )

    def test_04_exact_schema(self) -> None:
        self.assertEqual(
            ARTIFACT_EVENT_SCHEMA,
            "genome.candidate-artifact-event/v1",
        )

    def test_05_exact_event_kinds(self) -> None:
        method, _, _ = _initial()
        self.assertEqual({event["event_kind"] for event in method.events}, _KINDS - {
            "candidate_artifact_failed"
        })

    def test_06_initial_planned(self) -> None:
        method, _, _ = _initial()
        self.assertEqual(method.events[0]["event_kind"], "candidate_artifact_planned")

    def test_07_initial_ready(self) -> None:
        method, _, _ = _initial()
        self.assertEqual(method.events[-1]["event_kind"], "candidate_artifact_ready")

    def test_08_initial_failed(self) -> None:
        method, _, _ = _initial(fail_save=True)
        self.assertEqual(method.events[-1]["event_kind"], "candidate_artifact_failed")

    def test_09_crossover_planned(self) -> None:
        method, _, _ = _crossover()
        self.assertEqual(method.events[0]["event_kind"], "candidate_artifact_planned")

    def test_10_crossover_ready(self) -> None:
        method, _, _ = _crossover()
        self.assertEqual(method.events[-1]["event_kind"], "candidate_artifact_ready")

    def test_11_crossover_failed(self) -> None:
        method, _, _ = _crossover(fail_save=True)
        self.assertEqual(method.events[-1]["event_kind"], "candidate_artifact_failed")

    def test_12_mutation_planned_when_active(self) -> None:
        _, method, _, _ = _mutation()
        self.assertEqual(method.events[0]["event_kind"], "candidate_artifact_planned")

    def test_13_mutation_ready_when_active(self) -> None:
        _, method, _, _ = _mutation()
        self.assertEqual(method.events[-1]["event_kind"], "candidate_artifact_ready")

    def test_14_mutation_failed_when_active(self) -> None:
        _, method, _, _ = _mutation(fail_save=True)
        self.assertEqual(method.events[-1]["event_kind"], "candidate_artifact_failed")

    def test_15_no_mutation_event_at_zero_rate(self) -> None:
        result, method, _, calls = _mutation(rate=0.0)
        self.assertIsNone(result)
        self.assertEqual((method.events, calls), ([], 0))

    def test_16_planned_precedes_write(self) -> None:
        method, _, _ = _initial()
        self.assertLess(
            method.operations.index("candidate_artifact_planned"),
            method.operations.index("write"),
        )

    def test_17_ready_follows_write(self) -> None:
        method, _, _ = _initial()
        self.assertLess(
            method.operations.index("write"),
            method.operations.index("candidate_artifact_ready"),
        )

    def test_18_failed_follows_thrown_write(self) -> None:
        method, _, _ = _initial(fail_save=True)
        self.assertLess(
            method.operations.index("write"),
            method.operations.index("candidate_artifact_failed"),
        )

    def test_19_original_exception_reraised(self) -> None:
        _, _, error = _initial(fail_merge=True)
        self.assertIs(type(error), RuntimeError)

    def test_20_exact_candidate_id_forwarded(self) -> None:
        method, _, _ = _initial()
        self.assertTrue(
            all(
                event["candidate_id"] == "candidate-0"
                for event in method.events
            )
        )

    def test_21_exact_candidate_kind(self) -> None:
        method, _, _ = _crossover()
        self.assertTrue(
            all(
                event["candidate_kind"] == "crossover"
                for event in method.events
            )
        )

    def test_22_exact_step(self) -> None:
        method, _, _ = _crossover()
        self.assertTrue(all(event["step"] == 4 for event in method.events))

    def test_23_exact_ordinal(self) -> None:
        _, method, _, _ = _mutation()
        self.assertTrue(all(event["ordinal"] == 3 for event in method.events))

    def test_24_parent_order_preserved(self) -> None:
        method, _, _ = _crossover()
        self.assertEqual(
            method.events[0]["ordered_parent_ids"],
            ["parent-2", "parent-1"],
        )

    def test_25_artifact_path_forwarded(self) -> None:
        method, target, _ = _initial()
        self.assertTrue(
            all(
                event["artifact_path"] == str(target)
                for event in method.events
            )
        )

    def test_26_path_known_before_write(self) -> None:
        method, target, _ = _initial()
        self.assertEqual(method.events[0]["artifact_path"], str(target))

    def test_27_path_preexisted_false(self) -> None:
        method, _, _ = _initial()
        self.assertFalse(method.events[0]["path_preexisted"])

    def test_28_path_preexisted_true(self) -> None:
        method, _, _ = _initial(preexisting=True)
        self.assertTrue(method.events[0]["path_preexisted"])

    def test_29_artifact_exists_on_ready(self) -> None:
        method, _, _ = _initial()
        self.assertTrue(method.events[-1]["artifact_exists"])

    def test_30_partial_path_detected_on_failure(self) -> None:
        method, _, _ = _initial(fail_save=True)
        self.assertTrue(method.events[-1]["artifact_exists_after_failure"])

    def test_31_no_upstream_hashing(self) -> None:
        source = inspect.getsource(Genome.initialize)
        self.assertNotIn("sha256", source)

    def test_32_no_upstream_content_read(self) -> None:
        source = inspect.getsource(Genome.crossover)
        self.assertNotIn("open(", source)

    def test_33_default_hook_retains_nothing(self) -> None:
        method = _Method()
        before = dict(method.__dict__)
        BaseMethod.on_candidate_artifact_event(method, {"value": 1})
        self.assertEqual(method.__dict__, before)

    def test_34_input_event_not_mutated(self) -> None:
        method = _Method()
        event = {"value": [1]}
        snapshot = {"value": [1]}
        BaseMethod.on_candidate_artifact_event(method, event)
        self.assertEqual(event, snapshot)

    def test_35_default_scalar_return_unchanged(self) -> None:
        method, _, error = _initial()
        self.assertIsNone(error)
        self.assertIsNone(method.initialize_result)  # type: ignore[attr-defined]

    def test_36_scalar_candidate_ordering_unchanged(self) -> None:
        method, _, _ = _crossover()
        self.assertEqual([item.id for item in method.individuals[-1:]], ["candidate-0"])

    def test_37_scalar_cleanup_source_unchanged(self) -> None:
        source = inspect.getsource(Genome.selection)
        self.assertIn("shutil.rmtree(path)", source)

    def test_38_deterministic_hook_unchanged(self) -> None:
        self.assertTrue(callable(BaseMethod.create_candidate_id))

    def test_39_evaluation_hook_unchanged(self) -> None:
        self.assertTrue(callable(BaseMethod.on_evaluation_event))

    def test_40_variation_hook_unchanged(self) -> None:
        self.assertTrue(callable(Genome.select_mating_parents))

    def test_41_lifecycle_hook_unchanged(self) -> None:
        self.assertTrue(callable(Genome.finalize_results))

    def test_42_tokenizer_lifecycle_unchanged(self) -> None:
        self.assertIsInstance(Individual.tokenizer, property)

    def test_43_no_pareto_import(self) -> None:
        source = inspect.getsource(BaseMethod.on_candidate_artifact_event)
        self.assertNotIn("genome_mo", source)

    def test_44_no_vamos_import(self) -> None:
        source = inspect.getsource(BaseMethod.on_candidate_artifact_event)
        self.assertNotIn("vamos", source.lower())

    def test_45_no_model_load(self) -> None:
        method, _, error = _initial()
        self.assertIsNone(error)
        self.assertFalse(hasattr(method, "llms"))

    def test_46_no_tokenizer_load(self) -> None:
        with mock.patch(
            "src.base.base_individual.get_shared_tokenizer"
        ) as loader:
            _initial()
        loader.assert_not_called()

    def test_47_no_network(self) -> None:
        with mock.patch("socket.create_connection") as connect:
            _initial()
        connect.assert_not_called()

    def test_48_no_evaluator(self) -> None:
        with mock.patch(
            "src.base.base_individual.EvaluatorFactory"
        ) as factory:
            _initial()
        factory.assert_not_called()

    def test_49_no_real_tensor_merge(self) -> None:
        method, _, _ = _initial()
        self.assertEqual(method.operations.count("merge"), 1)

    def test_50_completion_cannot_alter_ordinals(self) -> None:
        method, _, _ = _crossover()
        self.assertEqual([event["ordinal"] for event in method.events], [0, 0])

    def test_51_duplicate_ready_not_emitted(self) -> None:
        method, _, _ = _initial()
        self.assertEqual(
            sum(
                event["event_kind"].endswith("ready")
                for event in method.events
            ),
            1,
        )

    def test_52_duplicate_failed_not_emitted(self) -> None:
        method, _, _ = _initial(fail_save=True)
        self.assertEqual(
            sum(
                event["event_kind"].endswith("failed")
                for event in method.events
            ),
            1,
        )

    def test_53_ready_and_failed_mutually_exclusive(self) -> None:
        method, _, _ = _initial(fail_save=True)
        kinds = {event["event_kind"] for event in method.events}
        self.assertNotIn("candidate_artifact_ready", kinds)

    def test_54_planned_hook_failure_prevents_write(self) -> None:
        method, target, error = _initial(
            fail_on_kind="candidate_artifact_planned"
        )
        self.assertIs(type(error), LookupError)
        self.assertFalse(target.exists())
        self.assertNotIn("merge", method.operations)

    def test_55_ready_hook_failure_propagates_after_write(self) -> None:
        _, target, error = _initial(
            fail_on_kind="candidate_artifact_ready"
        )
        self.assertIs(type(error), LookupError)
        self.assertTrue(target.exists())

    def test_56_failed_hook_does_not_mask_write_error(self) -> None:
        _, method, error, _ = _mutation(
            fail_save=True,
            fail_hook_kind="candidate_artifact_failed",
        )
        self.assertIs(type(error), OSError)
        self.assertEqual(method.events[0]["event_kind"], "candidate_artifact_planned")

    def test_57_initial_parent_path_order_preserved(self) -> None:
        method, _, _ = _initial()
        self.assertEqual(
            method.events[0]["ordered_parent_ids"],
            ["parent-b", "parent-a"],
        )

    def test_58_crossover_parent_id_order_preserved(self) -> None:
        method, _, _ = _crossover()
        self.assertEqual(
            method.events[0]["ordered_parent_ids"],
            ["parent-2", "parent-1"],
        )

    def test_59_mutation_source_id_preserved(self) -> None:
        _, method, _, _ = _mutation()
        self.assertEqual(method.events[0]["ordered_parent_ids"], ["parent"])

    def test_60_json_compatible_values(self) -> None:
        method, _, _ = _initial()
        json.dumps(method.events, allow_nan=False)

    def test_61_bounded_error_message(self) -> None:
        method, _, _ = _initial(fail_save=True)
        self.assertLessEqual(len(method.events[-1]["error_message"]), 512)

    def test_62_no_global_rng_seeding(self) -> None:
        source = inspect.getsource(Genome.initialize) + inspect.getsource(
            Individual.mutation
        )
        self.assertNotIn("random.seed(", source)
        self.assertNotIn("manual_seed(", source)

    def test_63_no_dirty_worktree_guard(self) -> None:
        source = Path(__file__).read_text(encoding="utf-8")
        forbidden = "git diff " + "HEAD"
        self.assertNotIn(forbidden, source)

    def test_64_historical_scope_guard_is_commit_stable(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [
                "git",
                "diff",
                "--name-only",
                (
                    "74f25a40bbd6f8dbd7f89cf3fe021caabe4b6e5d..."
                    "031cd42290fe2b81eec0eea24b48df5b3cf45d19"
                ),
            ],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            set(completed.stdout.splitlines()),
            {
                "src/base/base_individual.py",
                "src/base/base_method.py",
                "tests/test_evaluation_accounting_hooks.py",
                "tests/test_genome_lifecycle_hooks.py",
                "tests/test_variation_hooks.py",
            },
        )


if __name__ == "__main__":
    unittest.main()
