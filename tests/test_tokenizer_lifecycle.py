"""Offline tests for the process-local shared tokenizer lifecycle."""

from __future__ import annotations

import ast
import inspect
import multiprocessing
import os
import pickle
import re
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src import utils as root_utils
from src.base import base_method as base_method_module
from src.base import tokenizer_provider as provider
from src.evaluate.FLORES101 import flores101 as flores_module
from src.genome.individual import Individual as GenomeIndividual
from src.genomeplus.individual import Individual as GenomePlusIndividual
from src.swarms import utils as swarm_utils


ROOT = Path(__file__).resolve().parents[1]
MODEL = "ExampleOrg/ExampleModel"


class SentinelTokenizer:
    def __init__(self, label: str) -> None:
        self.label = label
        self.saved_paths: list[str] = []

    def save_pretrained(self, path: str) -> None:
        self.saved_paths.append(path)


class UnpicklableTokenizer(SentinelTokenizer):
    def __reduce__(self) -> object:
        raise TypeError("tokenizer must not be pickled")


def _fork_child_probe(connection: object) -> None:
    child = SentinelTokenizer("child")
    provider._load_tokenizer = lambda source: child
    resolved = provider.get_shared_tokenizer(MODEL)
    connection.send((resolved.label, provider._cache_pid, os.getpid()))
    connection.close()


def _genome_individual(
    identifier: str = "candidate-a",
    model: str = MODEL,
) -> GenomeIndividual:
    return GenomeIndividual(
        id=identifier,
        x={},
        parent=[],
        weight_path=f"/tmp/{identifier}",
        model_name_or_path=model,
        lora_config_path="/tmp/config",
    )


def _genomeplus_individual(
    identifier: str = "candidate-plus",
    model: str = MODEL,
) -> GenomePlusIndividual:
    return GenomePlusIndividual(
        id=identifier,
        x={},
        parent=[],
        weight_path=f"/tmp/{identifier}",
        model_name_or_path=model,
        lora_config_path="/tmp/config",
    )


class TokenizerLifecycleTestCase(unittest.TestCase):
    def setUp(self) -> None:
        provider.clear_tokenizer_cache()
        patcher = patch.object(
            provider.AutoTokenizer,
            "from_pretrained",
            side_effect=AssertionError("real tokenizer loader called"),
        )
        self.addCleanup(patcher.stop)
        self.loader = patcher.start()

    def tearDown(self) -> None:
        provider.clear_tokenizer_cache()

    def allow_loader(self, *objects: object) -> None:
        self.loader.side_effect = list(objects)

    def test_huggingface_identity_kind(self) -> None:
        identity = provider._tokenizer_identity(MODEL)
        self.assertEqual(identity.source_kind, "huggingface")
        self.assertEqual(identity.loader, "AutoTokenizer")

    def test_huggingface_identifier_case_is_preserved(self) -> None:
        identity = provider._tokenizer_identity("ExampleOrg/MixedCase")
        self.assertEqual(identity.canonical_source, "ExampleOrg/MixedCase")

    def test_different_huggingface_identities_differ(self) -> None:
        first = provider._tokenizer_identity("org/model-a")
        second = provider._tokenizer_identity("org/model-b")
        self.assertNotEqual(first, second)

    def test_existing_file_is_local(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory, "tokenizer.json")
            path.touch()
            identity = provider._tokenizer_identity(str(path))
        self.assertEqual(identity.source_kind, "local")

    def test_existing_directory_is_local(self) -> None:
        with TemporaryDirectory() as directory:
            identity = provider._tokenizer_identity(directory)
        self.assertEqual(identity.source_kind, "local")

    def test_equivalent_local_aliases_share_identity(self) -> None:
        with TemporaryDirectory() as directory:
            alias = os.path.join(directory, "child", "..")
            first = provider._tokenizer_identity(directory)
            second = provider._tokenizer_identity(alias)
        self.assertEqual(first, second)

    def test_nonexistent_absolute_path_is_local(self) -> None:
        source = os.path.abspath("definitely-absent-tokenizer")
        identity = provider._tokenizer_identity(source)
        self.assertEqual(identity.source_kind, "local")

    def test_dot_slash_path_is_local(self) -> None:
        identity = provider._tokenizer_identity("./tokenizer")
        self.assertEqual(identity.source_kind, "local")

    def test_dotdot_path_is_local(self) -> None:
        identity = provider._tokenizer_identity("../tokenizer")
        self.assertEqual(identity.source_kind, "local")

    def test_tilde_path_is_expanded(self) -> None:
        with TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"HOME": directory}):
                identity = provider._tokenizer_identity("~/tokenizer")
        expected = os.path.realpath(os.path.join(directory, "tokenizer"))
        self.assertEqual(identity.canonical_source, expected)

    def test_windows_drive_absolute_path_is_local(self) -> None:
        identity = provider._tokenizer_identity(r"C:\models\tokenizer")
        self.assertEqual(identity.source_kind, "local")

    def test_non_string_source_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a string"):
            provider.get_shared_tokenizer(123)  # type: ignore[arg-type]

    def test_empty_source_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            provider.get_shared_tokenizer("")

    def test_original_source_reaches_loader(self) -> None:
        token = SentinelTokenizer("original")
        self.allow_loader(token)
        source = "./tokenizer-source"
        provider.get_shared_tokenizer(source)
        self.loader.assert_called_once_with(source)

    def test_first_access_loads_once(self) -> None:
        token = SentinelTokenizer("first")
        self.allow_loader(token)
        self.assertIs(provider.get_shared_tokenizer(MODEL), token)
        self.loader.assert_called_once_with(MODEL)

    def test_repeated_access_does_not_reload(self) -> None:
        token = SentinelTokenizer("repeat")
        self.allow_loader(token)
        provider.get_shared_tokenizer(MODEL)
        provider.get_shared_tokenizer(MODEL)
        self.loader.assert_called_once_with(MODEL)

    def test_same_identity_shares_exact_object(self) -> None:
        token = SentinelTokenizer("shared")
        self.allow_loader(token)
        first = provider.get_shared_tokenizer(MODEL)
        second = provider.get_shared_tokenizer(MODEL)
        self.assertIs(first, second)

    def test_different_identifiers_load_separately(self) -> None:
        first = SentinelTokenizer("first")
        second = SentinelTokenizer("second")
        self.allow_loader(first, second)
        self.assertIs(provider.get_shared_tokenizer("org/a"), first)
        self.assertIs(provider.get_shared_tokenizer("org/b"), second)
        self.assertEqual(self.loader.call_count, 2)

    def test_loader_exception_propagates_unchanged(self) -> None:
        error = RuntimeError("loader failed")
        self.loader.side_effect = error
        with self.assertRaises(RuntimeError) as raised:
            provider.get_shared_tokenizer(MODEL)
        self.assertIs(raised.exception, error)

    def test_failed_load_is_not_cached(self) -> None:
        self.loader.side_effect = RuntimeError("loader failed")
        with self.assertRaises(RuntimeError):
            provider.get_shared_tokenizer(MODEL)
        identity = provider._tokenizer_identity(MODEL)
        self.assertNotIn(identity, provider._tokenizer_cache)

    def test_access_after_failure_retries(self) -> None:
        self.loader.side_effect = RuntimeError("loader failed")
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                provider.get_shared_tokenizer(MODEL)
        self.assertEqual(self.loader.call_count, 2)

    def test_retry_can_succeed(self) -> None:
        token = SentinelTokenizer("recovered")
        self.loader.side_effect = [RuntimeError("failed"), token]
        with self.assertRaises(RuntimeError):
            provider.get_shared_tokenizer(MODEL)
        self.assertIs(provider.get_shared_tokenizer(MODEL), token)

    def test_cache_clear_causes_reload(self) -> None:
        first = SentinelTokenizer("first")
        second = SentinelTokenizer("second")
        self.allow_loader(first, second)
        provider.get_shared_tokenizer(MODEL)
        provider.clear_tokenizer_cache()
        self.assertIs(provider.get_shared_tokenizer(MODEL), second)

    def test_cache_clear_performs_no_load(self) -> None:
        provider.clear_tokenizer_cache()
        self.loader.assert_not_called()

    def test_genome_construction_performs_no_load(self) -> None:
        _genome_individual()
        self.loader.assert_not_called()

    def test_genomeplus_construction_performs_no_load(self) -> None:
        _genomeplus_individual()
        self.loader.assert_not_called()

    def test_empty_x_remains_valid(self) -> None:
        individual = _genome_individual()
        self.assertEqual(individual.x, {})

    def test_genome_constructor_signature_is_unchanged(self) -> None:
        parameters = tuple(inspect.signature(GenomeIndividual).parameters)
        self.assertEqual(
            parameters,
            (
                "id",
                "x",
                "parent",
                "weight_path",
                "model_name_or_path",
                "lora_config_path",
                "seed",
                "from_mutation",
            ),
        )

    def test_genomeplus_constructor_signature_is_unchanged(self) -> None:
        parameters = tuple(inspect.signature(GenomePlusIndividual).parameters)
        self.assertEqual(
            parameters,
            (
                "id",
                "x",
                "parent",
                "weight_path",
                "model_name_or_path",
                "lora_config_path",
                "seed",
                "from_mutation",
            ),
        )

    def test_explicit_assignment_performs_no_load(self) -> None:
        individual = _genome_individual()
        individual.tokenizer = SentinelTokenizer("injected")
        self.loader.assert_not_called()

    def test_injected_object_identity_is_preserved(self) -> None:
        individual = _genome_individual()
        token = SentinelTokenizer("injected")
        individual.tokenizer = token
        self.assertIs(individual.tokenizer, token)

    def test_explicit_none_is_an_override(self) -> None:
        individual = _genome_individual()
        individual.tokenizer = None
        self.assertIsNone(individual.tokenizer)
        self.assertTrue(individual._has_tokenizer_override)
        self.loader.assert_not_called()

    def test_pickle_before_access_performs_no_load(self) -> None:
        pickle.dumps(_genome_individual())
        self.loader.assert_not_called()

    def test_pickle_after_access_excludes_shared_tokenizer(self) -> None:
        token = UnpicklableTokenizer("shared")
        self.allow_loader(token)
        individual = _genome_individual()
        self.assertIs(individual.tokenizer, token)
        pickle.dumps(individual)

    def test_unpickle_performs_no_eager_load(self) -> None:
        payload = pickle.dumps(_genome_individual())
        self.loader.reset_mock()
        pickle.loads(payload)
        self.loader.assert_not_called()

    def test_unpickled_object_resolves_lazily(self) -> None:
        payload = pickle.dumps(_genome_individual())
        token = SentinelTokenizer("after-unpickle")
        self.allow_loader(token)
        restored = pickle.loads(payload)
        self.assertIs(restored.tokenizer, token)

    def test_injected_object_uses_ordinary_pickle(self) -> None:
        individual = _genome_individual()
        individual.tokenizer = SentinelTokenizer("injected")
        restored = pickle.loads(pickle.dumps(individual))
        self.assertEqual(restored.tokenizer.label, "injected")

    def test_task_scores_are_tokenizer_independent(self) -> None:
        individual = _genome_individual()
        scores = {"task-1": 4.0, "task-2": 0.0}
        individual.task_scores = scores.copy()
        self.assertEqual(individual.task_scores, scores)
        self.loader.assert_not_called()

    def test_default_access_does_not_store_loaded_object(self) -> None:
        token = SentinelTokenizer("shared")
        self.allow_loader(token)
        individual = _genome_individual()
        self.assertIs(individual.tokenizer, token)
        self.assertNotIn(token, individual.__dict__.values())

    def test_selection_compatible_access_performs_no_load(self) -> None:
        individual = _genome_individual()
        individual.task_scores = {"task-1": 1.0}
        self.assertEqual((individual.id, individual.task_scores), (
            "candidate-a",
            {"task-1": 1.0},
        ))
        self.loader.assert_not_called()

    def test_concurrent_same_identity_loads_once(self) -> None:
        token = SentinelTokenizer("concurrent")
        entered = threading.Event()
        release = threading.Event()

        def load(source: str) -> object:
            entered.set()
            release.wait(timeout=5)
            return token

        self.loader.side_effect = load
        results: list[object] = []
        threads = [
            threading.Thread(
                target=lambda: results.append(
                    provider.get_shared_tokenizer(MODEL)
                )
            )
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        self.assertTrue(entered.wait(timeout=5))
        release.set()
        for thread in threads:
            thread.join(timeout=5)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(self.loader.call_count, 1)
        self.assertEqual(len(results), 8)
        self.assertTrue(all(result is token for result in results))

    def test_concurrent_callers_receive_exact_identity(self) -> None:
        token = SentinelTokenizer("concurrent")
        caller_barrier = threading.Barrier(5)
        self.loader.side_effect = None
        self.loader.return_value = token
        results: list[object] = []

        def access() -> None:
            caller_barrier.wait(timeout=5)
            results.append(provider.get_shared_tokenizer(MODEL))

        threads = [threading.Thread(target=access) for _ in range(4)]
        for thread in threads:
            thread.start()
        caller_barrier.wait(timeout=5)
        for thread in threads:
            thread.join(timeout=5)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(self.loader.call_count, 1)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(result is token for result in results))

    def test_concurrent_failure_publishes_no_partial_object(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        errors: list[BaseException] = []

        def fail(source: str) -> object:
            entered.set()
            release.wait(timeout=5)
            raise RuntimeError("failed")

        def access() -> None:
            try:
                provider.get_shared_tokenizer(MODEL)
            except BaseException as error:
                errors.append(error)

        self.loader.side_effect = fail
        threads = [threading.Thread(target=access) for _ in range(3)]
        for thread in threads:
            thread.start()
        self.assertTrue(entered.wait(timeout=5))
        release.set()
        for thread in threads:
            thread.join(timeout=5)
        identity = provider._tokenizer_identity(MODEL)
        self.assertEqual(len(errors), 3)
        self.assertNotIn(identity, provider._tokenizer_cache)

    def test_distinct_identities_can_load_concurrently(self) -> None:
        barrier = threading.Barrier(2)

        def load(source: str) -> object:
            barrier.wait(timeout=5)
            return SentinelTokenizer(source)

        self.loader.side_effect = load
        results: list[object] = []
        threads = [
            threading.Thread(
                target=lambda source=source: results.append(
                    provider.get_shared_tokenizer(source)
                )
            )
            for source in ("org/a", "org/b")
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
        self.assertEqual({token.label for token in results}, {"org/a", "org/b"})

    def test_pid_change_resets_cache(self) -> None:
        first = SentinelTokenizer("parent")
        second = SentinelTokenizer("new-process")
        self.allow_loader(first, second)
        provider.get_shared_tokenizer(MODEL)
        provider._cache_pid -= 1
        self.assertIs(provider.get_shared_tokenizer(MODEL), second)

    def test_fork_child_has_independent_cache(self) -> None:
        try:
            context = multiprocessing.get_context("fork")
        except ValueError:
            self.skipTest("fork multiprocessing context is unavailable")
        self.allow_loader(SentinelTokenizer("parent"))
        provider.get_shared_tokenizer(MODEL)
        parent_connection, child_connection = context.Pipe(duplex=False)
        process = context.Process(
            target=_fork_child_probe,
            args=(child_connection,),
        )
        process.start()
        child_connection.close()
        label, cache_pid, process_pid = parent_connection.recv()
        process.join(timeout=5)
        self.assertEqual(process.exitcode, 0)
        self.assertEqual((label, cache_pid), ("child", process_pid))

    def test_root_utils_string_uses_provider(self) -> None:
        tokenizer = SentinelTokenizer("root")
        config = Mock()
        with patch.object(
            root_utils,
            "get_shared_tokenizer",
            return_value=tokenizer,
        ) as shared, patch.object(root_utils, "save_file"), patch.object(
            root_utils.time,
            "sleep",
        ):
            root_utils.save_lora_weight({}, "/tmp/root", MODEL, config)
        shared.assert_called_once_with(MODEL)

    def test_root_utils_object_bypasses_provider(self) -> None:
        tokenizer = SentinelTokenizer("root")
        config = Mock()
        with patch.object(root_utils, "get_shared_tokenizer") as shared, (
            patch.object(root_utils, "save_file")
        ), patch.object(root_utils.time, "sleep"):
            root_utils.save_lora_weight({}, "/tmp/root", tokenizer, config)
        shared.assert_not_called()
        self.assertEqual(tokenizer.saved_paths, ["/tmp/root"])

    def test_swarm_utils_string_uses_provider(self) -> None:
        tokenizer = SentinelTokenizer("swarm")
        config = Mock()
        with patch.object(
            swarm_utils,
            "get_shared_tokenizer",
            return_value=tokenizer,
        ) as shared, patch.object(swarm_utils, "save_file"), patch.object(
            swarm_utils.time,
            "sleep",
        ):
            swarm_utils.save_lora_weight({}, "/tmp/swarm", MODEL, config)
        shared.assert_called_once_with(MODEL)

    def test_swarm_utils_object_bypasses_provider(self) -> None:
        tokenizer = SentinelTokenizer("swarm")
        config = Mock()
        with patch.object(swarm_utils, "get_shared_tokenizer") as shared, (
            patch.object(swarm_utils, "save_file")
        ), patch.object(swarm_utils.time, "sleep"):
            swarm_utils.save_lora_weight({}, "/tmp/swarm", tokenizer, config)
        shared.assert_not_called()
        self.assertEqual(tokenizer.saved_paths, ["/tmp/swarm"])

    def test_both_utilities_preserve_object_identity(self) -> None:
        tokenizer = SentinelTokenizer("both")
        config = Mock()
        with patch.object(root_utils, "save_file"), patch.object(
            root_utils.time,
            "sleep",
        ), patch.object(swarm_utils, "save_file"), patch.object(
            swarm_utils.time,
            "sleep",
        ):
            root_utils.save_lora_weight({}, "/tmp/root", tokenizer, config)
            swarm_utils.save_lora_weight({}, "/tmp/swarm", tokenizer, config)
        self.assertEqual(tokenizer.saved_paths, ["/tmp/root", "/tmp/swarm"])

    def test_base_method_similarity_uses_provider(self) -> None:
        tokenizer = SentinelTokenizer("base-method")
        owner = SimpleNamespace(
            model_name_or_path=MODEL,
            workspace=self._testMethodName,
        )
        results = [{
            "question": {
                "reference_answer": "reference",
                "predicted_answer": "prediction",
            }
        }]
        with TemporaryDirectory() as directory:
            owner.workspace = directory
            with patch.object(
                base_method_module,
                "get_shared_tokenizer",
                return_value=tokenizer,
            ) as shared, patch.object(
                base_method_module,
                "get_best_sentence",
                return_value={"best_sentence": ("prediction", 1.0)},
            ), patch.object(
                base_method_module,
                "calcuate_bleu_score",
                return_value=1.0,
            ):
                base_method_module.BaseMethod._majority_vote_similarity(
                    owner,
                    "task",
                    results,
                )
        shared.assert_called_once_with(MODEL)

    def test_flores_constructor_uses_provider(self) -> None:
        tokenizer = SentinelTokenizer("flores")
        with patch.dict(os.environ, {"GENOME_MODEL_PATH": MODEL}), patch.object(
            flores_module,
            "get_shared_tokenizer",
            return_value=tokenizer,
        ) as shared:
            evaluator = flores_module.FLORES101()
        shared.assert_called_once_with(MODEL)
        self.assertIs(evaluator.tokenizer, tokenizer)

    def test_production_source_has_one_direct_loader_site(self) -> None:
        pattern = re.compile(r"AutoTokenizer\.from_pretrained")
        matches = []
        for path in Path(ROOT, "src").rglob("*.py"):
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                if pattern.search(line):
                    matches.append((path.relative_to(ROOT).as_posix(), number))
        self.assertEqual(matches, [("src/base/tokenizer_provider.py", 87)])

    def test_seven_individual_construction_sites_are_unchanged(self) -> None:
        paths = (
            Path(ROOT, "src/genome/genome.py"),
            Path(ROOT, "src/genome/individual.py"),
            Path(ROOT, "src/genomeplus/genomeplus.py"),
            Path(ROOT, "src/genomeplus/individual.py"),
        )
        count = 0
        for path in paths:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            count += sum(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "Individual"
                for node in ast.walk(tree)
            )
        self.assertEqual(count, 7)


if __name__ == "__main__":
    unittest.main()
