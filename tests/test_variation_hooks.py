import inspect
import math
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.genome.genome import Genome


ROOT = Path(__file__).resolve().parents[1]
GENOME_SOURCE = ROOT / "src" / "genome" / "genome.py"
AUTHORIZED_PATHS = {
    "src/genome/genome.py",
    "tests/test_variation_hooks.py",
}


class FakeParent:
    def __init__(self, identifier, fitness_score, x=None):
        self.id = identifier
        self.fitness_score = fitness_score
        self.x = x if x is not None else {"value": identifier}


class FakeChild:
    created = []
    saved = []

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.__class__.created.append(self)

    def save_individual(self, save_path):
        self.__class__.saved.append(save_path)


class RandomRecorder:
    def __init__(self, values, events=None):
        self.values = iter(values)
        self.calls = []
        self.events = events

    def __call__(self):
        value = next(self.values)
        self.calls.append(value)
        if self.events is not None:
            self.events.append(("random", value))
        return value


class ChoiceRecorder:
    def __init__(self, selections, events=None):
        self.selections = iter(selections)
        self.calls = []
        self.events = events

    def __call__(self, population, **kwargs):
        indexes = next(self.selections)
        call = {
            "population": population,
            "size": kwargs["size"],
            "replace": kwargs["replace"],
            "has_p": "p" in kwargs,
            "p": kwargs.get("p"),
            "indexes": indexes,
        }
        self.calls.append(call)
        if self.events is not None:
            self.events.append(("choice", indexes))
        return np.array([population[index] for index in indexes], dtype=object)


def scalar_reference(
    population,
    cross_rate,
    method,
    pair_count,
    random_fn,
    choice_fn,
):
    if method == "roulette":
        fitness_scores = [item.fitness_score for item in population]
        total_fitness = sum(fitness_scores)
        prob = [item / total_fitness for item in fitness_scores]

        pairs = []
        for _ in range(pair_count):
            if random_fn() <= cross_rate:
                parents = choice_fn(
                    population,
                    size=2,
                    p=prob,
                    replace=False,
                )
                pairs.append((parents[0], parents[1]))
    elif method == "random":
        pairs = []
        for _ in range(pair_count):
            parents = choice_fn(
                population,
                size=2,
                replace=False,
            )
            pairs.append((parents[0], parents[1]))
    else:
        raise ValueError(f"Invalid method: {method}")
    return pairs


def make_genome(population=None, cross_rate=1.0):
    genome = Genome.__new__(Genome)
    genome.individuals = list(population or [])
    genome.cross_rate = cross_rate
    genome.cross_method = "linear"
    genome.workspace = "/unused"
    genome.pools = ["pool"]
    genome.model_name_or_path = "model"
    return genome


def call_parent_hook(
    genome,
    method,
    pair_count,
    random_values=(),
    selections=(),
    step=None,
):
    random_recorder = RandomRecorder(random_values)
    choice_recorder = ChoiceRecorder(selections)
    with patch("src.genome.genome.random.random", random_recorder):
        with patch("src.genome.genome.np.random.choice", choice_recorder):
            pairs = genome.select_mating_parents(
                method=method,
                parent_count=2,
                pair_count=pair_count,
                step=step,
            )
    return pairs, random_recorder, choice_recorder


def call_crossover(genome, pairs, weights_by_pair):
    parent_hook = Mock(return_value=pairs)
    weight_hook = Mock(side_effect=weights_by_pair)
    merge_calls = []

    def fake_merge(**kwargs):
        merge_calls.append(kwargs)
        return {"merged": len(merge_calls)}

    genome.select_mating_parents = parent_hook
    genome.compute_crossover_weights = weight_hook
    genome.merge_lora_weights = fake_merge
    FakeChild.created = []
    FakeChild.saved = []
    identifiers = [
        SimpleNamespace(hex=f"child-{index}")
        for index in range(len(pairs))
    ]
    with patch("src.genome.genome.Individual", FakeChild):
        with patch("src.genome.genome.uuid.uuid4", side_effect=identifiers):
            genome.crossover(method="roulette", step=17)
    return parent_hook, weight_hook, merge_calls


class VariationHookTests(unittest.TestCase):
    def setUp(self):
        self.parents = [
            FakeParent("p0", 1.0),
            FakeParent("p1", 2.0),
            FakeParent("p2", 3.0),
            FakeParent("p3", 4.0),
            FakeParent("p4", 5.0),
        ]

    def test_01_parent_hook_exists(self):
        self.assertTrue(hasattr(Genome, "select_mating_parents"))

    def test_02_weight_hook_exists(self):
        self.assertTrue(hasattr(Genome, "compute_crossover_weights"))

    def test_03_parent_hook_signature(self):
        signature = inspect.signature(Genome.select_mating_parents)
        self.assertEqual(
            list(signature.parameters),
            ["self", "method", "parent_count", "pair_count", "step"],
        )
        for name in ("method", "parent_count", "pair_count", "step"):
            self.assertEqual(
                signature.parameters[name].kind,
                inspect.Parameter.KEYWORD_ONLY,
            )

    def test_04_weight_hook_signature(self):
        signature = inspect.signature(Genome.compute_crossover_weights)
        self.assertEqual(
            list(signature.parameters),
            ["self", "parents", "pair_index", "step"],
        )
        self.assertEqual(
            signature.parameters["pair_index"].kind,
            inspect.Parameter.KEYWORD_ONLY,
        )
        self.assertEqual(
            signature.parameters["step"].kind,
            inspect.Parameter.KEYWORD_ONLY,
        )

    def test_05_direct_default_crossover_is_callable(self):
        genome = make_genome()
        genome.select_mating_parents = Mock(return_value=[])
        genome.crossover()
        genome.select_mating_parents.assert_called_once()

    def test_06_direct_random_crossover_is_callable(self):
        genome = make_genome()
        genome.select_mating_parents = Mock(return_value=[])
        genome.crossover(method="random")
        call = genome.select_mating_parents.call_args.kwargs
        self.assertEqual(call["method"], "random")

    def test_07_step_forwards_to_crossover(self):
        genome = make_genome()
        genome.crossover = Mock()
        genome.mutation = Mock()
        genome.evaluate = Mock(return_value={})
        genome.selection = Mock(return_value=[])
        genome.update_optim_state = Mock()
        genome.save_optim_state = Mock()
        genome.report_state = Mock()
        genome.state = {}
        genome._step(step=9, method="random")
        genome.crossover.assert_called_once_with(method="random", step=9)

    def test_08_roulette_uses_complete_population(self):
        genome = make_genome(self.parents)
        _, _, choice = call_parent_hook(
            genome, "roulette", 1, [0.0], [(0, 1)]
        )
        self.assertIs(choice.calls[0]["population"], genome.individuals)

    def test_09_roulette_requests_two_parents(self):
        genome = make_genome(self.parents)
        _, _, choice = call_parent_hook(
            genome, "roulette", 1, [0.0], [(0, 1)]
        )
        self.assertEqual(choice.calls[0]["size"], 2)

    def test_10_roulette_samples_without_replacement(self):
        genome = make_genome(self.parents)
        _, _, choice = call_parent_hook(
            genome, "roulette", 1, [0.0], [(0, 1)]
        )
        self.assertFalse(choice.calls[0]["replace"])

    def test_11_roulette_forwards_probability_vector(self):
        genome = make_genome(self.parents)
        _, _, choice = call_parent_hook(
            genome, "roulette", 1, [0.0], [(0, 1)]
        )
        expected = [value / 15.0 for value in (1, 2, 3, 4, 5)]
        self.assertEqual(choice.calls[0]["p"], expected)

    def test_12_roulette_preserves_probability_formula(self):
        parents = [FakeParent("a", 2.5), FakeParent("b", 7.5)]
        genome = make_genome(parents)
        _, _, choice = call_parent_hook(
            genome, "roulette", 1, [0.0], [(1, 0)]
        )
        self.assertEqual(choice.calls[0]["p"], [0.25, 0.75])

    def test_13_roulette_preserves_cross_rate_acceptance(self):
        genome = make_genome(self.parents, cross_rate=0.5)
        pairs, _, _ = call_parent_hook(
            genome,
            "roulette",
            3,
            [0.5, 0.5001, 0.1],
            [(0, 1), (2, 3)],
        )
        self.assertEqual(len(pairs), 2)

    def test_14_acceptance_precedes_numpy_sampling(self):
        events = []
        random_recorder = RandomRecorder([0.2], events)
        choice_recorder = ChoiceRecorder([(0, 1)], events)
        genome = make_genome(self.parents)
        with patch("src.genome.genome.random.random", random_recorder):
            with patch(
                "src.genome.genome.np.random.choice",
                choice_recorder,
            ):
                genome.select_mating_parents(
                    method="roulette",
                    parent_count=2,
                    pair_count=1,
                )
        self.assertEqual(events, [("random", 0.2), ("choice", (0, 1))])

    def test_15_rejected_attempt_does_not_sample(self):
        genome = make_genome(self.parents, cross_rate=0.0)
        pairs, random_recorder, choice = call_parent_hook(
            genome, "roulette", 1, [0.1], []
        )
        self.assertEqual(pairs, [])
        self.assertEqual(random_recorder.calls, [0.1])
        self.assertEqual(choice.calls, [])

    def test_16_accepted_attempt_samples_once(self):
        genome = make_genome(self.parents, cross_rate=0.3)
        pairs, _, choice = call_parent_hook(
            genome, "roulette", 1, [0.3], [(1, 2)]
        )
        self.assertEqual(len(pairs), 1)
        self.assertEqual(len(choice.calls), 1)

    def test_17_random_sampling_has_no_probability_vector(self):
        genome = make_genome(self.parents)
        _, _, choice = call_parent_hook(
            genome, "random", 1, [], [(0, 1)]
        )
        self.assertFalse(choice.calls[0]["has_p"])

    def test_18_random_sampling_uses_replace_false(self):
        genome = make_genome(self.parents)
        _, _, choice = call_parent_hook(
            genome, "random", 1, [], [(0, 1)]
        )
        self.assertFalse(choice.calls[0]["replace"])

    def test_19_random_mating_ignores_cross_rate(self):
        genome = make_genome(self.parents, cross_rate=-1.0)
        pairs, random_recorder, choice = call_parent_hook(
            genome, "random", 2, [], [(0, 1), (2, 3)]
        )
        self.assertEqual(len(pairs), 2)
        self.assertEqual(random_recorder.calls, [])
        self.assertEqual(len(choice.calls), 2)

    def test_20_even_population_pair_count(self):
        genome = make_genome(self.parents[:4])
        genome.select_mating_parents = Mock(return_value=[])
        genome.crossover(method="random")
        kwargs = genome.select_mating_parents.call_args.kwargs
        self.assertEqual(kwargs["pair_count"], 2)

    def test_21_odd_population_uses_floor_division(self):
        genome = make_genome(self.parents)
        genome.select_mating_parents = Mock(return_value=[])
        genome.crossover(method="random")
        kwargs = genome.select_mating_parents.call_args.kwargs
        self.assertEqual(kwargs["pair_count"], 2)

    def test_22_population_order_is_unchanged(self):
        genome = make_genome(self.parents)
        before = list(genome.individuals)
        call_parent_hook(genome, "random", 2, [], [(4, 0), (3, 1)])
        self.assertEqual(genome.individuals, before)

    def test_23_parent_identities_are_preserved(self):
        genome = make_genome(self.parents)
        pairs, _, _ = call_parent_hook(
            genome, "random", 1, [], [(3, 1)]
        )
        self.assertIs(pairs[0][0], self.parents[3])
        self.assertIs(pairs[0][1], self.parents[1])

    def test_24_numpy_parent_order_is_preserved(self):
        genome = make_genome(self.parents)
        pairs, _, _ = call_parent_hook(
            genome, "random", 1, [], [(4, 0)]
        )
        self.assertEqual([item.id for item in pairs[0]], ["p4", "p0"])

    def test_25_candidate_may_recur_across_pairs(self):
        genome = make_genome(self.parents)
        pairs, _, _ = call_parent_hook(
            genome, "random", 2, [], [(0, 1), (0, 2)]
        )
        self.assertIs(pairs[0][0], pairs[1][0])

    def test_26_pair_members_follow_distinct_sample(self):
        genome = make_genome(self.parents)
        pairs, _, _ = call_parent_hook(
            genome, "random", 1, [], [(0, 1)]
        )
        self.assertIsNot(pairs[0][0], pairs[0][1])

    def test_27_unknown_method_matches_reference(self):
        genome = make_genome(self.parents)
        with self.assertRaisesRegex(ValueError, "^Invalid method: invalid$"):
            genome.select_mating_parents(
                method="invalid",
                parent_count=2,
                pair_count=1,
            )

    def test_28_unsupported_parent_count_raises_clearly(self):
        genome = make_genome(self.parents)
        with self.assertRaisesRegex(ValueError, "Unsupported parent count: 3"):
            genome.select_mating_parents(
                method="random",
                parent_count=3,
                pair_count=1,
            )

    def test_29_weight_hook_returns_raw_values_in_order(self):
        genome = make_genome()
        weights = genome.compute_crossover_weights(
            (self.parents[3], self.parents[0]),
            pair_index=0,
        )
        self.assertEqual(weights, [4.0, 1.0])

    def test_30_weight_hook_does_not_normalize(self):
        genome = make_genome()
        weights = genome.compute_crossover_weights(
            (FakeParent("a", 2.0), FakeParent("b", 6.0)),
            pair_index=0,
        )
        self.assertEqual(weights, [2.0, 6.0])

    def test_31_zero_weights_remain_zero(self):
        genome = make_genome()
        weights = genome.compute_crossover_weights(
            (FakeParent("a", 0.0), FakeParent("b", 0.0)),
            pair_index=0,
        )
        self.assertEqual(weights, [0.0, 0.0])

    def test_32_negative_weights_remain_negative(self):
        genome = make_genome()
        weights = genome.compute_crossover_weights(
            (FakeParent("a", -2.0), FakeParent("b", -1.0)),
            pair_index=0,
        )
        self.assertEqual(weights, [-2.0, -1.0])

    def test_33_nan_weight_is_returned_unchanged(self):
        genome = make_genome()
        nan_value = float("nan")
        weights = genome.compute_crossover_weights(
            (FakeParent("a", nan_value), FakeParent("b", 1.0)),
            pair_index=0,
        )
        self.assertIs(weights[0], nan_value)
        self.assertTrue(math.isnan(weights[0]))

    def test_34_crossover_calls_parent_hook_once_per_batch(self):
        genome = make_genome(self.parents[:2])
        parent_hook, _, _ = call_crossover(
            genome,
            [(self.parents[0], self.parents[1])],
            [[1.0, 2.0]],
        )
        parent_hook.assert_called_once()

    def test_35_crossover_calls_weight_hook_once_per_pair(self):
        genome = make_genome(self.parents[:4])
        pairs = [
            (self.parents[0], self.parents[1]),
            (self.parents[2], self.parents[3]),
        ]
        _, weight_hook, _ = call_crossover(
            genome, pairs, [[1.0, 2.0], [3.0, 4.0]]
        )
        self.assertEqual(weight_hook.call_count, 2)

    def test_36_pair_order_reaches_merge_unchanged(self):
        genome = make_genome(self.parents[:2])
        _, _, merge_calls = call_crossover(
            genome,
            [(self.parents[1], self.parents[0])],
            [[2.0, 1.0]],
        )
        expected = [self.parents[1].x, self.parents[0].x]
        self.assertEqual(merge_calls[0]["lora_state_dicts"], expected)

    def test_37_hook_weights_reach_merge_unchanged(self):
        genome = make_genome(self.parents[:2])
        weights = [91.0, -7.0]
        _, _, merge_calls = call_crossover(
            genome,
            [(self.parents[0], self.parents[1])],
            [weights],
        )
        self.assertIs(merge_calls[0]["weights"], weights)

    def test_38_crossover_has_no_direct_fitness_read(self):
        source = inspect.getsource(Genome.crossover)
        self.assertNotIn("fitness_score", source)

    def test_39_offspring_parent_order_is_preserved(self):
        genome = make_genome(self.parents[:2])
        call_crossover(
            genome,
            [(self.parents[1], self.parents[0])],
            [[2.0, 1.0]],
        )
        self.assertEqual(FakeChild.created[0].parent[0].id, "p1")
        self.assertEqual(FakeChild.created[0].parent[1].id, "p0")

    def test_40_offspring_count_equals_pair_count(self):
        genome = make_genome(self.parents[:4])
        original_count = len(genome.individuals)
        pairs = [
            (self.parents[0], self.parents[1]),
            (self.parents[2], self.parents[3]),
        ]
        call_crossover(genome, pairs, [[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(len(genome.individuals) - original_count, 2)

    def test_41_input_population_objects_are_not_copied(self):
        genome = make_genome(self.parents[:2])
        original = list(genome.individuals)
        call_crossover(
            genome,
            [(self.parents[0], self.parents[1])],
            [[1.0, 2.0]],
        )
        self.assertIs(genome.individuals[0], original[0])
        self.assertIs(genome.individuals[1], original[1])

    def test_42_parent_hook_override_dispatches(self):
        class OverrideGenome(Genome):
            def select_mating_parents(self, **kwargs):
                return [(self.individuals[1], self.individuals[0])]

        genome = OverrideGenome.__new__(OverrideGenome)
        genome.individuals = self.parents[:2]
        pairs = genome.select_mating_parents(
            method="roulette",
            parent_count=2,
            pair_count=1,
        )
        self.assertEqual([item.id for item in pairs[0]], ["p1", "p0"])

    def test_43_weight_hook_override_dispatches(self):
        class OverrideGenome(Genome):
            def compute_crossover_weights(self, parents, **kwargs):
                return [8.0, 9.0]

        genome = OverrideGenome.__new__(OverrideGenome)
        weights = genome.compute_crossover_weights(
            tuple(self.parents[:2]),
            pair_index=0,
        )
        self.assertEqual(weights, [8.0, 9.0])

    def test_44_equal_weight_override_uses_existing_merge_boundary(self):
        genome = make_genome(self.parents[:2])
        _, _, merge_calls = call_crossover(
            genome,
            [(self.parents[0], self.parents[1])],
            [[0.5, 0.5]],
        )
        self.assertEqual(merge_calls[0]["weights"], [0.5, 0.5])
        self.assertEqual(merge_calls[0]["method"], "linear")

    def test_45_step_reaches_both_hooks(self):
        genome = make_genome(self.parents[:2])
        parent_hook, weight_hook, _ = call_crossover(
            genome,
            [(self.parents[0], self.parents[1])],
            [[1.0, 2.0]],
        )
        self.assertEqual(parent_hook.call_args.kwargs["step"], 17)
        self.assertEqual(weight_hook.call_args.kwargs["step"], 17)

    def test_46_scalar_output_is_invariant_to_step(self):
        genome = make_genome(self.parents)
        first, _, _ = call_parent_hook(
            genome, "random", 1, [], [(2, 4)], step=1
        )
        second, _, _ = call_parent_hook(
            genome, "random", 1, [], [(2, 4)], step=999
        )
        self.assertEqual(first, second)
        first_weights = genome.compute_crossover_weights(
            first[0], pair_index=0, step=1
        )
        second_weights = genome.compute_crossover_weights(
            second[0], pair_index=0, step=999
        )
        self.assertEqual(first_weights, second_weights)

    def test_47_tokenizer_lifecycle_source_is_unmodified(self):
        result = subprocess.run(
            [
                "git",
                "diff",
                "--ignore-cr-at-eol",
                "--exit-code",
                "--",
                "tests/test_tokenizer_lifecycle.py",
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_48_genomeplus_source_is_unmodified(self):
        result = subprocess.run(
            [
                "git",
                "diff",
                "--ignore-cr-at-eol",
                "--exit-code",
                "--",
                "src/genomeplus",
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_49_only_authorized_paths_may_differ(self):
        tracked = subprocess.run(
            ["git", "ls-files"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        unauthorized = [
            path
            for path in tracked.stdout.splitlines()
            if path not in AUTHORIZED_PATHS
        ]
        unchanged = subprocess.run(
            [
                "git",
                "diff",
                "--ignore-cr-at-eol",
                "--exit-code",
                "--",
                *unauthorized,
            ],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            unchanged.returncode,
            0,
            unchanged.stdout + unchanged.stderr,
        )
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertLessEqual(
            set(untracked.stdout.splitlines()),
            AUTHORIZED_PATHS,
        )

    def test_50_hooks_have_no_multiobjective_imports(self):
        source = "\n".join(
            (
                inspect.getsource(Genome.select_mating_parents),
                inspect.getsource(Genome.compute_crossover_weights),
            )
        ).lower()
        for word in ("pareto", "vamos", "rank", "crowding"):
            self.assertNotIn(word, source)

    def test_51_roulette_matches_scalar_reference(self):
        random_values = [0.2, 0.8, 0.4, 0.9]
        selections = [(4, 0), (2, 1)]
        reference_random = RandomRecorder(random_values)
        reference_choice = ChoiceRecorder(selections)
        reference_pairs = scalar_reference(
            self.parents,
            0.5,
            "roulette",
            4,
            reference_random,
            reference_choice,
        )
        genome = make_genome(self.parents, cross_rate=0.5)
        pairs, new_random, new_choice = call_parent_hook(
            genome,
            "roulette",
            4,
            random_values,
            selections,
        )
        self.assertEqual(new_random.calls, reference_random.calls)
        self.assertEqual(len(new_choice.calls), len(reference_choice.calls))
        self.assertEqual(
            [call["p"] for call in new_choice.calls],
            [call["p"] for call in reference_choice.calls],
        )
        self.assertEqual(
            [[item.id for item in pair] for pair in pairs],
            [[item.id for item in pair] for pair in reference_pairs],
        )

    def test_52_random_matches_scalar_reference(self):
        selections = [(3, 0), (1, 4)]
        reference_random = RandomRecorder([])
        reference_choice = ChoiceRecorder(selections)
        reference_pairs = scalar_reference(
            self.parents,
            0.0,
            "random",
            2,
            reference_random,
            reference_choice,
        )
        genome = make_genome(self.parents, cross_rate=0.0)
        pairs, new_random, new_choice = call_parent_hook(
            genome, "random", 2, [], selections
        )
        self.assertEqual(new_random.calls, reference_random.calls)
        self.assertEqual(
            [call["indexes"] for call in new_choice.calls],
            [call["indexes"] for call in reference_choice.calls],
        )
        self.assertEqual(
            [[item.id for item in pair] for pair in pairs],
            [[item.id for item in pair] for pair in reference_pairs],
        )


if __name__ == "__main__":
    unittest.main()
