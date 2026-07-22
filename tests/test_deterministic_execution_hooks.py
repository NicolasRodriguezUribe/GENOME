import inspect
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.base.base_method import BaseMethod
from src.genome.genome import Genome
from src.genome.individual import Individual


ROOT = Path(__file__).resolve().parents[1]
AUTHORIZED_PATHS = {
    "src/base/base_method.py",
    "src/genome/genome.py",
    "src/genome/individual.py",
    "tests/test_deterministic_execution_hooks.py",
    "tests/test_genome_lifecycle_hooks.py",
}


class FakeIndividual:
    created = []

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.__class__.created.append(self)

    def save_individual(self, save_path):
        self.saved_path = save_path


class MutationSource:
    def __init__(self, identifier, produce):
        self.id = identifier
        self.produce = produce
        self.factories = []

    def mutation(self, *, candidate_id_factory, **kwargs):
        self.factories.append(candidate_id_factory)
        if not self.produce:
            return None
        return SimpleNamespace(id=candidate_id_factory())


def make_genome():
    genome = Genome.__new__(Genome)
    genome.N = 2
    genome.seed = 17
    genome.pools = ["adapter-a", "adapter-b"]
    genome.combine_method = "linear"
    genome.cross_method = "linear"
    genome.workspace = "/unused"
    genome.model_name_or_path = "model"
    genome.individuals = []
    genome.max_workers = 2
    genome.individual_mutation_rate = 0.0
    genome.gene_mutation_rate = 0.0
    genome.sigma = 0.0
    genome.global_max_fitness_score = 1.0
    return genome


def run_initialization(genome, pairs, identifiers, weights):
    genome.generate_pair_sequences = Mock(return_value=pairs)
    genome.create_candidate_id = Mock(side_effect=identifiers)
    genome.compute_initial_merge_weights = Mock(side_effect=weights)
    genome.merge_lora_weights = Mock(side_effect=lambda **kwargs: kwargs)
    genome.evaluate = Mock(return_value={})
    genome.update_evaluated_state = Mock()
    genome.update_optimization_state = Mock()
    genome.report_progress = Mock()
    FakeIndividual.created = []
    with patch("src.genome.genome.load_lora_weight", side_effect=lambda path: path):
        with patch("src.genome.genome.Individual", FakeIndividual):
            genome.initialize()
    return FakeIndividual.created


def run_crossover(genome, pairs, identifiers):
    genome.individuals = list(
        {id(item): item for pair in pairs for item in pair}.values()
    )
    genome.select_mating_parents = Mock(return_value=pairs)
    genome.create_candidate_id = Mock(side_effect=identifiers)
    genome.compute_crossover_weights = Mock(return_value=[1.0, 1.0])
    genome.merge_lora_weights = Mock(return_value={})
    FakeIndividual.created = []
    with patch("src.genome.genome.Individual", FakeIndividual):
        genome.crossover(method="random", step=7)
    return FakeIndividual.created


class DeterministicExecutionHookTests(unittest.TestCase):
    def test_01_workspace_hook_exists(self):
        self.assertTrue(callable(BaseMethod.create_workspace_id))

    def test_02_collision_hook_exists(self):
        self.assertTrue(callable(BaseMethod.allow_existing_workspace))

    def test_03_candidate_hook_exists(self):
        self.assertTrue(callable(BaseMethod.create_candidate_id))

    def test_04_initial_weight_hook_exists(self):
        self.assertTrue(callable(BaseMethod.compute_initial_merge_weights))

    def test_05_workspace_signature(self):
        self.assertEqual(
            str(inspect.signature(BaseMethod.create_workspace_id)),
            "(self) -> str",
        )

    def test_06_collision_signature(self):
        self.assertEqual(
            str(inspect.signature(BaseMethod.allow_existing_workspace)),
            "(self) -> bool",
        )

    def test_07_candidate_signature_is_keyword_only(self):
        parameters = inspect.signature(BaseMethod.create_candidate_id).parameters
        self.assertEqual(parameters["kind"].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_08_candidate_signature_has_exact_context(self):
        self.assertEqual(
            tuple(inspect.signature(BaseMethod.create_candidate_id).parameters),
            ("self", "kind", "step", "ordinal", "parent_ids"),
        )

    def test_09_initial_weight_signature_is_keyword_only(self):
        parameters = inspect.signature(
            BaseMethod.compute_initial_merge_weights
        ).parameters
        self.assertEqual(parameters["pair_index"].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_10_default_workspace_id_format(self):
        value = make_genome().create_workspace_id()
        self.assertEqual(len(value), 32)
        int(value, 16)

    def test_11_default_candidate_id_format(self):
        value = make_genome().create_candidate_id(
            kind="initial",
            step=0,
            ordinal=0,
            parent_ids=("a", "b"),
        )
        self.assertEqual(len(value), 32)
        int(value, 16)

    def test_12_default_candidate_ids_are_independent(self):
        genome = make_genome()
        first = genome.create_candidate_id(
            kind="initial",
            step=0,
            ordinal=0,
            parent_ids=("a", "b"),
        )
        second = genome.create_candidate_id(
            kind="initial",
            step=0,
            ordinal=0,
            parent_ids=("a", "b"),
        )
        self.assertNotEqual(first, second)

    def test_13_default_initial_weights_are_empty(self):
        self.assertEqual(
            make_genome().compute_initial_merge_weights(
                pair_index=0,
                parent_paths=("a", "b"),
            ),
            [],
        )

    def test_14_default_collision_policy_is_true(self):
        self.assertIs(make_genome().allow_existing_workspace(), True)

    def test_15_workspace_hook_called_once(self):
        genome = make_genome()
        genome.model_name_or_path = "org/model"
        genome.tasks = ["task"]
        genome.config = SimpleNamespace(workspace_prefix="/tmp", N=2)
        genome.combine_method = SimpleNamespace(value="linear")
        genome.create_workspace_id = Mock(return_value="workspace")
        genome.allow_existing_workspace = Mock(return_value=True)
        with patch("src.base.base_method.os.makedirs"):
            genome.init_workspace()
        genome.create_workspace_id.assert_called_once_with()

    def test_16_collision_hook_reaches_makedirs(self):
        genome = make_genome()
        genome.model_name_or_path = "model"
        genome.tasks = ["task"]
        genome.config = SimpleNamespace(workspace_prefix="/tmp", N=2)
        genome.combine_method = SimpleNamespace(value="linear")
        genome.create_workspace_id = Mock(return_value="workspace")
        genome.allow_existing_workspace = Mock(return_value=False)
        with patch("src.base.base_method.os.makedirs") as makedirs:
            genome.init_workspace()
        self.assertIs(makedirs.call_args.kwargs["exist_ok"], False)

    def test_17_workspace_override_dispatches(self):
        class Override(Genome):
            def create_workspace_id(self):
                return "fixed"
        self.assertEqual(Override.__new__(Override).create_workspace_id(), "fixed")

    def test_18_collision_override_dispatches(self):
        class Override(Genome):
            def allow_existing_workspace(self):
                return False
        self.assertIs(Override.__new__(Override).allow_existing_workspace(), False)

    def test_19_candidate_override_dispatches(self):
        class Override(Genome):
            def create_candidate_id(self, **kwargs):
                return kwargs["kind"]
        self.assertEqual(
            Override.__new__(Override).create_candidate_id(kind="initial"),
            "initial",
        )

    def test_20_weight_override_dispatches(self):
        class Override(Genome):
            def compute_initial_merge_weights(self, **kwargs):
                return [0.5, 0.5]
        self.assertEqual(
            Override.__new__(Override).compute_initial_merge_weights(
                pair_index=0
            ),
            [0.5, 0.5],
        )

    def test_21_initial_id_called_once_per_candidate(self):
        genome = make_genome()
        run_initialization(genome, [("a", "b"), ("c", "d")], ["i0", "i1"], [[], []])
        self.assertEqual(genome.create_candidate_id.call_count, 2)

    def test_22_initial_kind_and_step_forwarded(self):
        genome = make_genome()
        run_initialization(genome, [("a", "b")], ["i0"], [[]])
        self.assertEqual(genome.create_candidate_id.call_args.kwargs["kind"], "initial")
        self.assertEqual(genome.create_candidate_id.call_args.kwargs["step"], 0)

    def test_23_initial_pair_ordinals_are_stable(self):
        genome = make_genome()
        run_initialization(genome, [("a", "b"), ("c", "d")], ["i0", "i1"], [[], []])
        self.assertEqual(
            [
                call.kwargs["ordinal"]
                for call in genome.create_candidate_id.call_args_list
            ],
            [0, 1],
        )

    def test_24_initial_parent_order_is_preserved(self):
        genome = make_genome()
        run_initialization(genome, [("b", "a")], ["i0"], [[]])
        self.assertEqual(
            genome.create_candidate_id.call_args.kwargs["parent_ids"],
            ("b", "a"),
        )

    def test_25_initial_weight_hook_called_once_per_pair(self):
        genome = make_genome()
        run_initialization(genome, [("a", "b"), ("c", "d")], ["i0", "i1"], [[], []])
        self.assertEqual(genome.compute_initial_merge_weights.call_count, 2)

    def test_26_initial_weight_pair_indices_are_stable(self):
        genome = make_genome()
        run_initialization(genome, [("a", "b"), ("c", "d")], ["i0", "i1"], [[], []])
        self.assertEqual(
            [
                call.kwargs["pair_index"]
                for call in (
                    genome.compute_initial_merge_weights.call_args_list
                )
            ],
            [0, 1],
        )

    def test_27_initial_weight_parent_order_is_preserved(self):
        genome = make_genome()
        run_initialization(genome, [("b", "a")], ["i0"], [[]])
        self.assertEqual(
            genome.compute_initial_merge_weights.call_args.kwargs[
                "parent_paths"
            ],
            ("b", "a"),
        )

    def test_28_initial_weights_reach_merge_by_identity(self):
        genome = make_genome()
        weights = [0.25, 0.75]
        run_initialization(genome, [("a", "b")], ["i0"], [weights])
        self.assertIs(genome.merge_lora_weights.call_args.kwargs["weights"], weights)

    def test_29_initial_hook_exception_propagates(self):
        genome = make_genome()
        genome.generate_pair_sequences = Mock(return_value=[("a", "b")])
        genome.create_candidate_id = Mock(side_effect=RuntimeError("identity"))
        with self.assertRaisesRegex(RuntimeError, "identity"):
            genome.initialize()

    def test_30_initial_ordering_is_unchanged(self):
        genome = make_genome()
        created = run_initialization(
            genome,
            [("a", "b"), ("c", "d")],
            ["i0", "i1"],
            [[], []],
        )
        self.assertEqual([item.id for item in created], ["i0", "i1"])

    def test_31_default_empty_weights_reach_merge(self):
        genome = make_genome()
        run_initialization(genome, [("a", "b")], ["i0"], [[]])
        self.assertEqual(genome.merge_lora_weights.call_args.kwargs["weights"], [])

    def test_32_crossover_id_called_once_per_child(self):
        genome = make_genome()
        parents = (SimpleNamespace(id="p0", x={}), SimpleNamespace(id="p1", x={}))
        run_crossover(genome, [parents, parents], ["c0", "c1"])
        self.assertEqual(genome.create_candidate_id.call_count, 2)

    def test_33_crossover_context_is_forwarded(self):
        genome = make_genome()
        parents = (SimpleNamespace(id="p0", x={}), SimpleNamespace(id="p1", x={}))
        run_crossover(genome, [parents], ["c0"])
        self.assertEqual(
            genome.create_candidate_id.call_args.kwargs,
            {
                "kind": "crossover",
                "step": 7,
                "ordinal": 0,
                "parent_ids": ("p0", "p1"),
            },
        )

    def test_34_crossover_pair_indices_are_stable(self):
        genome = make_genome()
        pairs = [
            (
                SimpleNamespace(id=f"p{i}", x={}),
                SimpleNamespace(id=f"q{i}", x={}),
            )
            for i in range(2)
        ]
        run_crossover(genome, pairs, ["c0", "c1"])
        self.assertEqual(
            [
                call.kwargs["ordinal"]
                for call in genome.create_candidate_id.call_args_list
            ],
            [0, 1],
        )

    def test_35_crossover_parent_order_is_preserved(self):
        genome = make_genome()
        parents = (SimpleNamespace(id="right", x={}), SimpleNamespace(id="left", x={}))
        run_crossover(genome, [parents], ["c0"])
        self.assertEqual(
            genome.create_candidate_id.call_args.kwargs["parent_ids"],
            ("right", "left"),
        )

    def test_36_crossover_ordering_is_unchanged(self):
        genome = make_genome()
        pairs = [
            (
                SimpleNamespace(id=f"p{i}", x={}),
                SimpleNamespace(id=f"q{i}", x={}),
            )
            for i in range(2)
        ]
        created = run_crossover(genome, pairs, ["c0", "c1"])
        self.assertEqual([item.id for item in created], ["c0", "c1"])

    def test_37_mutation_context_is_preassigned_by_source_order(self):
        genome = make_genome()
        genome.individuals = [MutationSource("p0", True), MutationSource("p1", True)]
        genome.create_candidate_id = Mock(
            side_effect=lambda **kwargs: f"m{kwargs['ordinal']}"
        )
        genome.mutation(step=9)
        self.assertEqual(
            [
                call.kwargs["ordinal"]
                for call in genome.create_candidate_id.call_args_list
            ],
            [0, 1],
        )

    def test_38_mutation_context_contains_parent_and_step(self):
        genome = make_genome()
        genome.individuals = [MutationSource("parent", True)]
        genome.create_candidate_id = Mock(return_value="mutation")
        genome.mutation(step=9)
        self.assertEqual(
            genome.create_candidate_id.call_args.kwargs,
            {
                "kind": "mutation",
                "step": 9,
                "ordinal": 0,
                "parent_ids": ("parent",),
            },
        )

    def test_39_nonproduced_mutation_does_not_request_identity(self):
        genome = make_genome()
        genome.individuals = [MutationSource("parent", False)]
        genome.create_candidate_id = Mock()
        genome.mutation(step=9)
        genome.create_candidate_id.assert_not_called()

    def test_40_direct_individual_nonmutation_keeps_factory_lazy(self):
        individual = Individual.__new__(Individual)
        factory = Mock(side_effect=AssertionError("must remain lazy"))
        with patch("src.genome.individual.random.random", return_value=1.0):
            result = individual.mutation(0.0, 0.0, candidate_id_factory=factory)
        self.assertIsNone(result)
        factory.assert_not_called()

    def test_41_mutation_factory_exception_propagates(self):
        genome = make_genome()
        genome.individuals = [MutationSource("parent", True)]
        genome.create_candidate_id = Mock(side_effect=RuntimeError("mutation identity"))
        with self.assertRaisesRegex(RuntimeError, "mutation identity"):
            genome.mutation(step=1)

    def test_42_no_pareto_or_vamos_import(self):
        source = "\n".join(
            (
                inspect.getsource(BaseMethod.create_candidate_id),
                inspect.getsource(Genome.initialize),
                inspect.getsource(Genome.crossover),
                inspect.getsource(Genome.mutation),
            )
        ).lower()
        self.assertNotIn("pareto", source)
        self.assertNotIn("vamos", source)

    def test_43_no_global_rng_seeding_added(self):
        sources = "\n".join(
            (
                Path(ROOT / "src/base/base_method.py").read_text(),
                Path(ROOT / "src/genome/genome.py").read_text(),
                Path(ROOT / "src/genome/individual.py").read_text(),
            )
        )
        self.assertNotIn("random.seed(", sources)
        self.assertNotIn("np.random.seed(", sources)
        self.assertNotIn("torch.manual_seed(", sources)

    def test_44_no_model_tokenizer_network_or_merge_in_test_helpers(self):
        source = inspect.getsource(run_initialization)
        for forbidden in ("init_models", "tokenizer", "OpenAI", "requests", "search("):
            self.assertNotIn(forbidden, source)

    def test_45_variation_hooks_remain_present(self):
        self.assertTrue(callable(Genome.select_mating_parents))
        self.assertTrue(callable(Genome.compute_crossover_weights))

    def test_46_lifecycle_hooks_remain_present(self):
        for name in (
            "update_evaluated_state",
            "update_optimization_state",
            "report_progress",
            "should_stop",
            "finalize_results",
        ):
            self.assertTrue(callable(getattr(Genome, name)))

    def test_47_search_return_contract_is_unchanged(self):
        source = inspect.getsource(Genome.search)
        self.assertIn("return self.finalize_results", source)

    def test_48_exact_authorized_path_guard(self):
        implementation_sha = "e628246c47b7154263b278d4900c948ab46581cf"
        implementation_parent = "65fd62b99b2bb12f4167ba79493c07017b9bac3d"
        ancestry = subprocess.run(
            [
                "git",
                "rev-list",
                "--parents",
                "-n",
                "1",
                implementation_sha,
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            ancestry.stdout.split(),
            [implementation_sha, implementation_parent],
        )

        changes = subprocess.run(
            [
                "git",
                "diff-tree",
                "--no-commit-id",
                "--name-status",
                "-r",
                implementation_sha,
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        actual = {
            tuple(line.split("\t", maxsplit=1))
            for line in changes.stdout.splitlines()
        }
        expected = {
            ("M", "src/base/base_method.py"),
            ("M", "src/genome/genome.py"),
            ("M", "src/genome/individual.py"),
            ("A", "tests/test_deterministic_execution_hooks.py"),
            ("M", "tests/test_genome_lifecycle_hooks.py"),
        }
        self.assertEqual(actual, expected)
        self.assertEqual({path for _, path in actual}, AUTHORIZED_PATHS)


if __name__ == "__main__":
    unittest.main()
