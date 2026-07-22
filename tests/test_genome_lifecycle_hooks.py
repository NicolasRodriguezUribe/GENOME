import ast
import inspect
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.genome.genome import Genome


ROOT = Path(__file__).resolve().parents[1]
BASE_SHA = "0e46f7e4d057a83d7e937f07f1978bc3b8eb9c7e"
GENOME_SOURCE = ROOT / "src" / "genome" / "genome.py"
AUTHORIZED_PATHS = {
    "src/genome/genome.py",
    "tests/test_genome_lifecycle_hooks.py",
}


class FakeIndividual:
    events = []

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.__class__.events.append(("construct", self.id))

    def save_individual(self, save_path):
        self.__class__.events.append(("save_individual", save_path))


class HookOverrides(Genome):
    def update_evaluated_state(self, *, step, weighted_scores):
        return ("evaluated", step, weighted_scores)

    def update_optimization_state(
        self,
        *,
        step,
        elapsed_time,
        weighted_scores,
    ):
        return ("optimization", step, elapsed_time, weighted_scores)

    def report_progress(self, *, step):
        return ("report", step)

    def should_stop(self, *, step):
        return step == 3

    def finalize_results(self, *, elapsed_time):
        return ("final", elapsed_time)


def make_genome():
    genome = Genome.__new__(Genome)
    genome.state = {"state": "sentinel"}
    genome.individuals = ["survivor"]
    genome.patience_flag = True
    genome.global_patience_counter = 0
    genome.early_stop = True
    genome.early_stop_iter = 2
    genome.plot_enabled = False
    return genome


def scores():
    return {
        "candidate-a": {
            "weighted_score": 1.5,
            "path": "/weights/a",
            "task_scores": {"task": 1.0},
        },
        "candidate-b": {
            "weighted_score": 2.5,
            "path": "/weights/b",
            "task_scores": {"task": 2.0},
        },
    }


def reference_update_evaluated_state(owner, weighted_scores):
    for individual_id, result in weighted_scores.items():
        owner.update_global(
            id=individual_id,
            fitness_score=result["weighted_score"],
            path=result["path"],
            task_scores=result["task_scores"],
        )


def reference_update_optimization_state(
    owner,
    step,
    elapsed_time,
    weighted_scores,
):
    owner.update_optim_state(
        step=step,
        time=elapsed_time,
        weighted_scores=weighted_scores,
    )
    owner.save_optim_state(owner.state)


def reference_should_stop(owner):
    if owner.patience_flag == True:
        owner.global_patience_counter += 1
        if (
            owner.global_patience_counter > owner.early_stop_iter
            and owner.early_stop
        ):
            return True
    else:
        owner.global_patience_counter = 0
        owner.patience_flag = True
    return False


def run_should_stop(owner):
    return Genome.should_stop(owner, step=7)


def git_output(*arguments):
    completed = subprocess.run(
        ["git", *arguments],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout.decode("utf-8")


def normalized_worktree_text(relative_path):
    text = (ROOT / relative_path).read_text(encoding="utf-8")
    return text.replace("\r\n", "\n")


def committed_text(relative_path):
    return git_output("show", f"{BASE_SHA}:{relative_path}")


class LifecycleHookTests(unittest.TestCase):
    def assert_keyword_only(self, method, names):
        signature = inspect.signature(method)
        self.assertEqual(tuple(signature.parameters), ("self", *names))
        for name in names:
            self.assertIs(
                signature.parameters[name].kind,
                inspect.Parameter.KEYWORD_ONLY,
            )

    def test_01_all_five_hooks_exist(self):
        names = (
            "update_evaluated_state",
            "update_optimization_state",
            "report_progress",
            "should_stop",
            "finalize_results",
        )
        self.assertTrue(all(hasattr(Genome, name) for name in names))

    def test_02_update_evaluated_state_signature(self):
        self.assert_keyword_only(
            Genome.update_evaluated_state,
            ("step", "weighted_scores"),
        )

    def test_03_update_optimization_state_signature(self):
        self.assert_keyword_only(
            Genome.update_optimization_state,
            ("step", "elapsed_time", "weighted_scores"),
        )

    def test_04_report_progress_signature(self):
        self.assert_keyword_only(Genome.report_progress, ("step",))

    def test_05_should_stop_signature(self):
        self.assert_keyword_only(Genome.should_stop, ("step",))

    def test_06_finalize_results_signature(self):
        self.assert_keyword_only(
            Genome.finalize_results,
            ("elapsed_time",),
        )

    def test_07_update_global_called_once_per_item(self):
        genome = make_genome()
        genome.update_global = Mock()
        Genome.update_evaluated_state(
            genome,
            step=0,
            weighted_scores=scores(),
        )
        self.assertEqual(genome.update_global.call_count, 2)

    def test_08_weighted_score_iteration_order_is_preserved(self):
        genome = make_genome()
        identifiers = []
        genome.update_global = lambda **kwargs: identifiers.append(
            kwargs["id"]
        )
        Genome.update_evaluated_state(
            genome,
            step=0,
            weighted_scores=scores(),
        )
        self.assertEqual(identifiers, ["candidate-a", "candidate-b"])

    def test_09_exact_values_reach_update_global(self):
        genome = make_genome()
        genome.update_global = Mock()
        values = scores()
        Genome.update_evaluated_state(
            genome,
            step=4,
            weighted_scores=values,
        )
        genome.update_global.assert_any_call(
            id="candidate-a",
            fitness_score=1.5,
            path="/weights/a",
            task_scores=values["candidate-a"]["task_scores"],
        )

    def test_10_task_score_object_identity_is_preserved(self):
        genome = make_genome()
        captured = []
        genome.update_global = lambda **kwargs: captured.append(kwargs)
        values = scores()
        Genome.update_evaluated_state(
            genome,
            step=4,
            weighted_scores=values,
        )
        self.assertIs(
            captured[0]["task_scores"],
            values["candidate-a"]["task_scores"],
        )

    def test_11_update_global_exception_propagates(self):
        genome = make_genome()
        error = RuntimeError("global failure")
        genome.update_global = Mock(side_effect=error)
        with self.assertRaises(RuntimeError) as raised:
            Genome.update_evaluated_state(
                genome,
                step=0,
                weighted_scores=scores(),
            )
        self.assertIs(raised.exception, error)

    def test_12_empty_scores_make_no_global_calls(self):
        genome = make_genome()
        genome.update_global = Mock()
        Genome.update_evaluated_state(
            genome,
            step=0,
            weighted_scores={},
        )
        genome.update_global.assert_not_called()

    def test_13_update_evaluated_matches_reference_trace(self):
        reference = make_genome()
        actual = make_genome()
        reference_events = []
        actual_events = []
        reference.update_global = lambda **item: reference_events.append(item)
        actual.update_global = lambda **item: actual_events.append(item)
        values = scores()
        reference_update_evaluated_state(reference, values)
        Genome.update_evaluated_state(
            actual,
            step=8,
            weighted_scores=values,
        )
        self.assertEqual(actual_events, reference_events)

    def test_14_optimization_state_call_order(self):
        genome = make_genome()
        events = []
        genome.update_optim_state = lambda **kwargs: events.append(
            "update_optim_state"
        )
        genome.save_optim_state = lambda state: events.append(
            "save_optim_state"
        )
        Genome.update_optimization_state(
            genome,
            step=3,
            elapsed_time=2.5,
            weighted_scores=scores(),
        )
        self.assertEqual(events, ["update_optim_state", "save_optim_state"])

    def test_15_exact_step_reaches_update_optim_state(self):
        genome = make_genome()
        genome.update_optim_state = Mock()
        genome.save_optim_state = Mock()
        values = scores()
        Genome.update_optimization_state(
            genome,
            step=17,
            elapsed_time=2.5,
            weighted_scores=values,
        )
        self.assertEqual(genome.update_optim_state.call_args.kwargs["step"], 17)

    def test_16_exact_elapsed_time_reaches_update_optim_state(self):
        genome = make_genome()
        genome.update_optim_state = Mock()
        genome.save_optim_state = Mock()
        Genome.update_optimization_state(
            genome,
            step=1,
            elapsed_time=7.25,
            weighted_scores=scores(),
        )
        self.assertEqual(genome.update_optim_state.call_args.kwargs["time"], 7.25)

    def test_17_weighted_scores_identity_reaches_optimization_state(self):
        genome = make_genome()
        genome.update_optim_state = Mock()
        genome.save_optim_state = Mock()
        values = scores()
        Genome.update_optimization_state(
            genome,
            step=1,
            elapsed_time=1.0,
            weighted_scores=values,
        )
        self.assertIs(
            genome.update_optim_state.call_args.kwargs["weighted_scores"],
            values,
        )

    def test_18_state_identity_reaches_save_optim_state(self):
        genome = make_genome()
        genome.update_optim_state = Mock()
        genome.save_optim_state = Mock()
        Genome.update_optimization_state(
            genome,
            step=1,
            elapsed_time=1.0,
            weighted_scores=scores(),
        )
        genome.save_optim_state.assert_called_once_with(genome.state)

    def test_19_update_optim_exception_prevents_save(self):
        genome = make_genome()
        error = RuntimeError("state failure")
        genome.update_optim_state = Mock(side_effect=error)
        genome.save_optim_state = Mock()
        with self.assertRaises(RuntimeError) as raised:
            Genome.update_optimization_state(
                genome,
                step=1,
                elapsed_time=1.0,
                weighted_scores=scores(),
            )
        self.assertIs(raised.exception, error)
        genome.save_optim_state.assert_not_called()

    def test_20_optimization_state_matches_reference_trace(self):
        expected = make_genome()
        actual = make_genome()
        expected_events = []
        actual_events = []
        expected.update_optim_state = lambda **item: expected_events.append(item)
        expected.save_optim_state = lambda state: expected_events.append(state)
        actual.update_optim_state = lambda **item: actual_events.append(item)
        actual.save_optim_state = lambda state: actual_events.append(state)
        values = scores()
        reference_update_optimization_state(expected, 3, 4.5, values)
        Genome.update_optimization_state(
            actual,
            step=3,
            elapsed_time=4.5,
            weighted_scores=values,
        )
        self.assertEqual(actual_events, expected_events)

    def test_21_report_progress_delegates(self):
        genome = make_genome()
        genome.report_state = Mock()
        Genome.report_progress(genome, step=9)
        genome.report_state.assert_called_once_with(step=9)

    def test_22_report_exception_propagates(self):
        genome = make_genome()
        error = RuntimeError("report failure")
        genome.report_state = Mock(side_effect=error)
        with self.assertRaises(RuntimeError) as raised:
            Genome.report_progress(genome, step=9)
        self.assertIs(raised.exception, error)

    def test_23_disabled_early_stopping_returns_false(self):
        genome = make_genome()
        genome.early_stop = False
        self.assertFalse(run_should_stop(genome))

    def test_24_disabled_early_stopping_still_increments_counter(self):
        genome = make_genome()
        genome.early_stop = False
        run_should_stop(genome)
        self.assertEqual(genome.global_patience_counter, 1)

    def test_25_improving_state_resets_counter(self):
        genome = make_genome()
        genome.patience_flag = False
        genome.global_patience_counter = 9
        self.assertFalse(run_should_stop(genome))
        self.assertEqual(genome.global_patience_counter, 0)

    def test_26_nonimproving_state_increments_counter(self):
        genome = make_genome()
        self.assertFalse(run_should_stop(genome))
        self.assertEqual(genome.global_patience_counter, 1)

    def test_27_improving_state_restores_patience_flag(self):
        genome = make_genome()
        genome.patience_flag = False
        run_should_stop(genome)
        self.assertTrue(genome.patience_flag)

    def test_28_stop_predicate_remains_strict_greater_than(self):
        genome = make_genome()
        genome.early_stop_iter = 2
        genome.global_patience_counter = 1
        self.assertFalse(run_should_stop(genome))
        self.assertEqual(genome.global_patience_counter, 2)
        self.assertTrue(run_should_stop(genome))

    def test_29_limit_zero_stops_on_first_counted_observation(self):
        genome = make_genome()
        genome.early_stop_iter = 0
        self.assertTrue(run_should_stop(genome))

    def test_30_limit_one_stops_on_second_counted_observation(self):
        genome = make_genome()
        genome.early_stop_iter = 1
        self.assertFalse(run_should_stop(genome))
        self.assertTrue(run_should_stop(genome))

    def test_31_limit_two_stops_on_third_counted_observation(self):
        genome = make_genome()
        genome.early_stop_iter = 2
        self.assertFalse(run_should_stop(genome))
        self.assertFalse(run_should_stop(genome))
        self.assertTrue(run_should_stop(genome))

    def test_32_negative_limit_behavior_is_preserved(self):
        genome = make_genome()
        genome.early_stop_iter = -1
        self.assertTrue(run_should_stop(genome))

    def test_33_none_limit_still_raises_type_error(self):
        genome = make_genome()
        genome.early_stop_iter = None
        with self.assertRaises(TypeError):
            run_should_stop(genome)

    def test_34_should_stop_matches_reference_transitions(self):
        reference = make_genome()
        actual = make_genome()
        for _ in range(3):
            expected_decision = reference_should_stop(reference)
            actual_decision = run_should_stop(actual)
            self.assertEqual(actual_decision, expected_decision)
            self.assertEqual(actual.__dict__, reference.__dict__)

    def test_35_usual_limit_zero_completes_two_steps(self):
        self.assertEqual(self._usual_completed_steps(0), 2)

    def test_36_usual_limit_one_completes_three_steps(self):
        self.assertEqual(self._usual_completed_steps(1), 3)

    def test_37_usual_limit_two_completes_four_steps(self):
        self.assertEqual(self._usual_completed_steps(2), 4)

    def _usual_completed_steps(self, limit):
        genome = make_genome()
        genome.patience_flag = False
        genome.early_stop_iter = limit
        for step in range(1, 10):
            if run_should_stop(genome):
                return step
        self.fail("reference patience did not stop")

    def test_38_initialize_hook_order_and_step_zero(self):
        genome, events = self._run_initialize()
        lifecycle = [event for event in events if event[0] == "hook"]
        self.assertEqual(
            lifecycle,
            [
                ("hook", "evaluated", 0),
                ("hook", "optimization", 0, 3.0),
                ("hook", "report", 0),
            ],
        )
        self.assertEqual(len(genome.individuals), 1)

    def test_39_initialize_never_calls_should_stop(self):
        genome, _ = self._run_initialize()
        genome.should_stop.assert_not_called()

    def _run_initialize(self):
        genome = make_genome()
        events = []
        genome.pools = ["pool-a", "pool-b"]
        genome.N = 1
        genome.seed = 42
        genome.combine_method = "linear"
        genome.model_name_or_path = "model"
        genome.workspace = "/unused"
        genome.generate_pair_sequences = Mock(
            return_value=[("pool-a", "pool-b")]
        )
        genome.merge_lora_weights = Mock(return_value={"weight": 1})
        values = scores()
        values = {"candidate-a": values["candidate-a"]}
        genome.evaluate = Mock(side_effect=lambda **kwargs: (
            events.append(("evaluate", kwargs["split"])) or values
        ))
        genome.update_evaluated_state = Mock(
            side_effect=lambda **kwargs: events.append(
                ("hook", "evaluated", kwargs["step"])
            )
        )
        genome.update_optimization_state = Mock(
            side_effect=lambda **kwargs: events.append(
                (
                    "hook",
                    "optimization",
                    kwargs["step"],
                    kwargs["elapsed_time"],
                )
            )
        )
        genome.report_progress = Mock(
            side_effect=lambda **kwargs: events.append(
                ("hook", "report", kwargs["step"])
            )
        )
        genome.should_stop = Mock()
        FakeIndividual.events = []
        identifier = SimpleNamespace(hex="candidate-a")
        with patch("src.genome.genome.time.time", side_effect=[10.0, 13.0]):
            with patch("src.genome.genome.uuid.uuid4", return_value=identifier):
                with patch("src.genome.genome.load_lora_weight", return_value={}):
                    with patch("src.genome.genome.Individual", FakeIndividual):
                        Genome.initialize(genome)
        return genome, events

    def test_40_step_exact_lifecycle_order(self):
        genome, events = self._run_step(6)
        self.assertEqual(
            events,
            [
                ("crossover", 6),
                ("mutation",),
                ("evaluate", "valid"),
                ("evaluated", 6),
                ("selection", "tournament"),
                ("optimization", 6, 4.0),
                ("report", 6),
            ],
        )
        self.assertEqual(genome.individuals, ["selected"])

    def test_41_rejected_scalar_candidate_updates_before_selection(self):
        _, events = self._run_step(3)
        self.assertLess(events.index(("evaluated", 3)), events.index(
            ("selection", "tournament")
        ))

    def test_42_selection_precedes_optimization_state(self):
        _, events = self._run_step(3)
        self.assertLess(events.index(("selection", "tournament")), events.index(
            ("optimization", 3, 4.0)
        ))

    def test_43_optimization_state_precedes_report(self):
        _, events = self._run_step(3)
        self.assertLess(events.index(("optimization", 3, 4.0)), events.index(
            ("report", 3)
        ))

    def _run_step(self, step):
        genome = make_genome()
        events = []
        genome.crossover = lambda **kwargs: events.append(
            ("crossover", kwargs["step"])
        )
        genome.mutation = lambda: events.append(("mutation",))
        values = scores()
        genome.evaluate = lambda **kwargs: (
            events.append(("evaluate", kwargs["split"])) or values
        )
        genome.update_evaluated_state = lambda **kwargs: events.append(
            ("evaluated", kwargs["step"])
        )
        genome.selection = lambda **kwargs: (
            events.append(("selection", kwargs["method"])) or ["selected"]
        )
        genome.update_optimization_state = lambda **kwargs: events.append(
            ("optimization", kwargs["step"], kwargs["elapsed_time"])
        )
        genome.report_progress = lambda **kwargs: events.append(
            ("report", kwargs["step"])
        )
        with patch("src.genome.genome.time.time", side_effect=[20.0, 24.0]):
            Genome._step(genome, step=step, method="roulette")
        return genome, events

    def test_44_search_preserves_full_step_range(self):
        _, events, _ = self._run_search(epochs=3, decisions=[False] * 3)
        steps = [event[1] for event in events if event[0] == "step"]
        self.assertEqual(steps, [1, 2, 3])

    def test_45_should_stop_called_once_per_completed_step(self):
        _, events, _ = self._run_search(epochs=3, decisions=[False] * 3)
        stops = [event for event in events if event[0] == "stop"]
        self.assertEqual(stops, [("stop", 1), ("stop", 2), ("stop", 3)])

    def test_46_search_breaks_only_on_true(self):
        _, events, _ = self._run_search(
            epochs=5,
            decisions=[False, True],
        )
        steps = [event[1] for event in events if event[0] == "step"]
        self.assertEqual(steps, [1, 2])

    def test_47_search_continues_on_false(self):
        _, events, _ = self._run_search(
            epochs=2,
            decisions=[False, False],
        )
        self.assertIn(("step", 2), events)

    def test_48_finalization_occurs_after_loop(self):
        _, events, _ = self._run_search(epochs=2, decisions=[False, False])
        self.assertEqual(events[-1], ("final", 15.0))

    def test_49_finalize_results_called_exactly_once(self):
        genome, _, _ = self._run_search(epochs=2, decisions=[False, False])
        genome.finalize_results.assert_called_once_with(elapsed_time=15.0)

    def test_50_search_forwards_elapsed_time_unchanged(self):
        genome, _, _ = self._run_search(epochs=0, decisions=[])
        genome.finalize_results.assert_called_once_with(elapsed_time=15.0)

    def _run_search(self, epochs, decisions):
        genome = make_genome()
        events = []
        genome.epochs = epochs
        genome.method = "roulette"
        genome.print_config = lambda: events.append(("print_config",))
        genome.initialize = lambda: events.append(("initialize",))
        genome._step = lambda **kwargs: events.append(
            ("step", kwargs["step"])
        )
        decision_iterator = iter(decisions)
        genome.should_stop = Mock(
            side_effect=lambda **kwargs: (
                events.append(("stop", kwargs["step"]))
                or next(decision_iterator)
            )
        )
        result = object()
        genome.finalize_results = Mock(
            side_effect=lambda **kwargs: (
                events.append(("final", kwargs["elapsed_time"]))
                or result
            )
        )
        with patch("src.genome.genome.time.time", side_effect=[10.0, 25.0]):
            actual = Genome.search(genome)
        self.assertIs(actual, result)
        return genome, events, result

    def test_51_default_finalization_calls_ensemble_first(self):
        _, events, _ = self._run_default_finalization(plot_enabled=True)
        self.assertEqual(events[0], ("ensemble", ["survivor"], "test"))

    def test_52_save_final_state_follows_ensemble(self):
        _, events, _ = self._run_default_finalization(plot_enabled=True)
        self.assertEqual(events[1], ("save_final", ["survivor"], 12.5))

    def test_53_plot_generation_follows_final_state(self):
        _, events, _ = self._run_default_finalization(plot_enabled=True)
        self.assertEqual(events[2], ("plots",))

    def test_54_default_finalization_returns_none(self):
        _, _, result = self._run_default_finalization(plot_enabled=False)
        self.assertIsNone(result)

    def test_55_save_failure_preserves_fallback_and_plots(self):
        genome = make_genome()
        events = []
        genome.plot_enabled = True
        genome.ensemble_test = lambda **kwargs: events.append(("ensemble",))

        def fail_save(**kwargs):
            events.append(("save_final",))
            raise RuntimeError("save failure")

        genome.save_final_state = fail_save
        genome.save_optim_state = lambda state: events.append(("fallback", state))
        genome.generate_plots = lambda: events.append(("plots",))
        Genome.finalize_results(genome, elapsed_time=1.0)
        self.assertEqual(
            events,
            [
                ("ensemble",),
                ("save_final",),
                ("fallback", genome.state),
                ("plots",),
            ],
        )

    def test_56_ensemble_exception_propagates(self):
        genome = make_genome()
        error = RuntimeError("ensemble failure")
        genome.ensemble_test = Mock(side_effect=error)
        genome.save_final_state = Mock()
        with self.assertRaises(RuntimeError) as raised:
            Genome.finalize_results(genome, elapsed_time=1.0)
        self.assertIs(raised.exception, error)
        genome.save_final_state.assert_not_called()

    def test_57_direct_scalar_search_returns_none(self):
        genome = make_genome()
        genome.epochs = 0
        genome.method = "roulette"
        genome.print_config = Mock()
        genome.initialize = Mock()
        genome.ensemble_test = Mock()
        genome.save_final_state = Mock()
        genome.plot_enabled = False
        with patch("src.genome.genome.time.time", side_effect=[3.0, 5.0]):
            self.assertIsNone(Genome.search(genome))

    def _run_default_finalization(self, plot_enabled):
        genome = make_genome()
        events = []
        genome.plot_enabled = plot_enabled
        genome.ensemble_test = lambda **kwargs: events.append(
            ("ensemble", kwargs["individuals"], kwargs["split"])
        )
        genome.save_final_state = lambda **kwargs: events.append(
            ("save_final", kwargs["individuals"], kwargs["time"])
        )
        genome.save_optim_state = Mock()
        genome.generate_plots = lambda: events.append(("plots",))
        result = Genome.finalize_results(genome, elapsed_time=12.5)
        return genome, events, result

    def test_58_subclass_dispatch_works_for_all_hooks(self):
        genome = HookOverrides.__new__(HookOverrides)
        values = scores()
        self.assertEqual(
            genome.update_evaluated_state(step=1, weighted_scores=values),
            ("evaluated", 1, values),
        )
        self.assertEqual(
            genome.update_optimization_state(
                step=2,
                elapsed_time=3.0,
                weighted_scores=values,
            ),
            ("optimization", 2, 3.0, values),
        )
        self.assertEqual(genome.report_progress(step=2), ("report", 2))
        self.assertTrue(genome.should_stop(step=3))
        self.assertEqual(genome.finalize_results(elapsed_time=4.0), (
            "final",
            4.0,
        ))

    def test_59_no_pareto_or_indicator_import_exists(self):
        tree = ast.parse(GENOME_SOURCE.read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        forbidden = ("vamos", "pareto", "rank", "crowding", "archive", "hv")
        self.assertFalse(any(
            token in module.lower()
            for module in imported
            for token in forbidden
        ))

    def test_60_variation_hook_history_is_commit_stable(self):
        commit = "0e46f7e4d057a83d7e937f07f1978bc3b8eb9c7e"
        parent = "f33a9529757d6eef884dd5e6e1b7d6cba9d1a186"
        self.assertEqual(
            git_output("rev-list", "--parents", "-n", "1", commit).split(),
            [commit, parent],
        )
        self.assertEqual(
            git_output(
                "diff-tree",
                "--no-commit-id",
                "--name-status",
                "-r",
                commit,
            ).splitlines(),
            [
                "M\tsrc/genome/genome.py",
                "A\ttests/test_variation_hooks.py",
            ],
        )

    def test_61_tokenizer_lifecycle_file_is_unchanged(self):
        path = "tests/test_tokenizer_lifecycle.py"
        self.assertEqual(normalized_worktree_text(path), committed_text(path))

    def test_62_genomeplus_sources_are_unchanged(self):
        output = git_output(
            "diff",
            "--ignore-cr-at-eol",
            BASE_SHA,
            "--",
            "src/genomeplus",
        )
        self.assertEqual(output, "")

    def test_63_variation_hook_methods_remain_unchanged(self):
        parent_signature = inspect.signature(Genome.select_mating_parents)
        self.assertEqual(
            tuple(parent_signature.parameters),
            ("self", "method", "parent_count", "pair_count", "step"),
        )
        for name in ("method", "parent_count", "pair_count", "step"):
            self.assertIs(
                parent_signature.parameters[name].kind,
                inspect.Parameter.KEYWORD_ONLY,
            )

        weight_signature = inspect.signature(Genome.compute_crossover_weights)
        self.assertEqual(
            tuple(weight_signature.parameters),
            ("self", "parents", "pair_index", "step"),
        )
        for name in ("pair_index", "step"):
            self.assertIs(
                weight_signature.parameters[name].kind,
                inspect.Parameter.KEYWORD_ONLY,
            )

        tree = ast.parse(inspect.getsource(Genome.crossover).lstrip())
        calls = {
            node.func.attr: node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
        }
        for name in (
            "select_mating_parents",
            "create_candidate_id",
            "compute_crossover_weights",
            "merge_lora_weights",
        ):
            self.assertIn(name, calls)
        for name in ("select_mating_parents", "compute_crossover_weights"):
            forwarded = {
                keyword.arg: keyword.value
                for keyword in calls[name].keywords
            }
            self.assertEqual(
                ast.dump(forwarded["step"], include_attributes=False),
                "Name(id='step', ctx=Load())",
            )

        variation_tree = ast.parse(
            normalized_worktree_text("tests/test_variation_hooks.py")
        )
        variation_tests = {
            node.name
            for node in ast.walk(variation_tree)
            if isinstance(node, ast.FunctionDef)
        }
        self.assertIn(
            "test_51_roulette_matches_scalar_reference",
            variation_tests,
        )
        self.assertIn("test_52_random_matches_scalar_reference", variation_tests)
        source = inspect.getsource(Genome.crossover).lower()
        self.assertNotIn("pareto", source)
        self.assertNotIn("vamos", source)

    def test_64_only_two_authorized_paths_differ(self):
        lifecycle_sha = "65fd62b99b2bb12f4167ba79493c07017b9bac3d"
        ancestry = git_output(
            "rev-list",
            "--parents",
            "-n",
            "1",
            lifecycle_sha,
        ).split()
        self.assertEqual(ancestry, [lifecycle_sha, BASE_SHA])
        changed = git_output(
            "diff-tree",
            "--no-commit-id",
            "--name-only",
            "-r",
            lifecycle_sha,
        ).splitlines()
        self.assertEqual(set(changed), AUTHORIZED_PATHS)


if __name__ == "__main__":
    unittest.main()
