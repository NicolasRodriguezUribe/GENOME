import os
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple

import numpy as np
from loguru import logger
from src.genome.config import GenomeConfig
from src.genome.individual import Individual
from src.utils import load_lora_weight
from src.base.base_method import BaseMethod

class Genome(BaseMethod):
    def __init__(self, config: GenomeConfig):
        """
        Initialize the Genome.
        """
        
        # order is important.
        self.cross_method = config.cross_method
        super().__init__(config)
        config.validate()
        
        self.N = config.N
        self.epochs = config.max_iter

        # hyper params
        self.cross_rate = config.cross_rate
        self.individual_mutation_rate = config.individual_mutation_rate
        self.gene_mutation_rate = config.gene_mutation_rate
        self.sigma = config.sigma
        self.elite_percent = config.elite_percent
        self.elite_number = int(self.elite_percent * self.N)

        self.method = config.method

    def update_evaluated_state(
        self,
        *,
        step: int,
        weighted_scores: Dict[str, Dict[str, Any]],
    ) -> None:
        for individual_id, result in weighted_scores.items():
            self.update_global(
                id=individual_id,
                fitness_score=result['weighted_score'],
                path=result['path'],
                task_scores=result['task_scores']
            )

    def update_optimization_state(
        self,
        *,
        step: int,
        elapsed_time: float,
        weighted_scores: Dict[str, Dict[str, Any]],
    ) -> None:
        self.update_optim_state(
            step=step,
            time=elapsed_time,
            weighted_scores=weighted_scores,
        )
        self.save_optim_state(self.state)

    def report_progress(self, *, step: int) -> None:
        self.report_state(step=step)

    def should_stop(self, *, step: int) -> bool:
        if self.patience_flag == True:
            self.global_patience_counter += 1
            if (
                self.global_patience_counter > self.early_stop_iter
                and self.early_stop
            ):
                logger.info("Early stop triggered.")
                return True
        else:
            self.global_patience_counter = 0
            self.patience_flag = True
        return False

    def finalize_results(self, *, elapsed_time: float) -> Any:
        # test performance
        self.ensemble_test(individuals=self.individuals, split="test")
        try:
            self.save_final_state(
                individuals=self.individuals,
                time=elapsed_time,
            )
        except Exception as e:
            self.save_optim_state(self.state)
            logger.error(f"Error saving final state: {e}")

        if self.plot_enabled:
            try:
                self.generate_plots()
            except Exception as e:
                logger.error(f"Error generating plots: {e}")
        return None

    def initialize(self) -> None:
        logger.info(f"Initializing population...")
        start_time = time.time()

        self.individuals = []

        expert_pairs = self.generate_pair_sequences(pools=self.pools, n_samples=self.N, seed=self.seed)
        for pair_index, expert_pair in enumerate(expert_pairs):
            individual_id = self.create_candidate_id(
                kind="initial",
                step=0,
                ordinal=pair_index,
                parent_ids=expert_pair,
            )
            individual_path = os.path.join(
                self.workspace,
                f"individual_{individual_id}",
            )
            parent_ids = tuple(str(parent) for parent in expert_pair)
            self._emit_candidate_artifact_event(
                "candidate_artifact_planned",
                candidate_id=individual_id,
                candidate_kind="initial",
                step=0,
                ordinal=pair_index,
                ordered_parent_ids=parent_ids,
                artifact_path=individual_path,
                path_preexisted=os.path.exists(individual_path),
                write_started=False,
            )
            try:
                initial_weights = self.compute_initial_merge_weights(
                    pair_index=pair_index,
                    parent_paths=expert_pair,
                )
                individual_weight = self.merge_lora_weights(
                    lora_state_dicts=[
                        load_lora_weight(expert_pair[0]),
                        load_lora_weight(expert_pair[1]),
                    ],
                    weights=initial_weights,
                    method=self.combine_method,
                    density=0.7,
                    majority_sign_method="total",
                )
                individual = Individual(
                    id=individual_id,
                    x=individual_weight,
                    weight_path=individual_path,
                    parent=expert_pair,
                    lora_config_path=self.pools[0],
                    model_name_or_path=self.model_name_or_path,
                )
                individual.save_individual(save_path=individual.weight_path)
                self.individuals.append(individual)
            except Exception as error:
                try:
                    self._emit_candidate_artifact_event(
                        "candidate_artifact_failed",
                        candidate_id=individual_id,
                        candidate_kind="initial",
                        step=0,
                        ordinal=pair_index,
                        ordered_parent_ids=parent_ids,
                        artifact_path=individual_path,
                        error_type=type(error).__name__,
                        error_message=self._bounded_candidate_artifact_error(error),
                        artifact_exists_after_failure=os.path.exists(individual_path),
                        partial_artifact_possible=True,
                        write_completed=False,
                    )
                except Exception:
                    pass
                raise
            self._emit_candidate_artifact_event(
                "candidate_artifact_ready",
                candidate_id=individual_id,
                candidate_kind="initial",
                step=0,
                ordinal=pair_index,
                ordered_parent_ids=parent_ids,
                artifact_path=individual_path,
                write_completed=True,
                artifact_exists=os.path.exists(individual_path),
                candidate_registered=True,
            )
        
        weighted_scores = self.evaluate(individuals=self.individuals, split="valid")
        self.update_evaluated_state(step=0, weighted_scores=weighted_scores)
        end_time = time.time()
        logger.info(f"Init time: {(end_time - start_time):.2f} seconds.")

        self.update_optimization_state(
            step=0,
            elapsed_time=end_time-start_time,
            weighted_scores=weighted_scores,
        )
        self.report_progress(step=0)

    def selection(self, method: str) -> List[Individual]:
        # check if the population is full
        if len(self.individuals) == self.N:
            logger.info(f"Population size is equal to N (N={self.N}).")
            return self.individuals
        
        logger.info(f"Start selection, method: {method}")
        all_individual_paths = {ind.weight_path for ind in self.individuals}

        # reserve elite individuals
        sorted_individuals = sorted(
            self.individuals, key=lambda x: x.fitness_score, reverse=True
        )
        elites = sorted_individuals[:self.elite_number]
        remaining_individuals = sorted_individuals[self.elite_number:]
        remaining_size = self.N - self.elite_number

        # method: roulette, tournament, rank, random, elite
        # 选择种群
        if method == "roulette":
            fitness_scores = [i.fitness_score for i in remaining_individuals]
            # compute the probability of each individual
            prob = [score/sum(fitness_scores) for score in fitness_scores]
            selected_remaining = np.random.choice(
                remaining_individuals,
                size=remaining_size,
                p=prob,
                replace=False
            )
            selected_individuals = np.concatenate(
                [elites, selected_remaining]
            )
        elif method == "tournament":
            tournament_size = 3
            selected_remaining = []
            available_individuals = remaining_individuals.copy()
            while len(selected_remaining) < remaining_size and len(available_individuals) > 0:
                current_tournament_size = min(tournament_size, len(available_individuals))
                tournament_candidates = np.random.choice(
                    available_individuals,
                    size=current_tournament_size,
                    replace=False
                )
                winner = max(tournament_candidates, key=lambda x: x.fitness_score)
                selected_remaining.append(winner)
                available_individuals.remove(winner)
        elif method == "rank":
            ranks = range(1, len(remaining_individuals)+1)
            prob = [rank/sum(ranks) for rank in ranks]
            selected_remaining = np.random.choice(
                remaining_individuals,
                size=remaining_size,
                replace=False,
                p=prob
            )
        elif method == "elite":
            selected_remaining = sorted_individuals[self.elite_number:self.N]
        elif method == "random":
            selected_remaining = np.random.choice(
                remaining_individuals,
                size=remaining_size,
                replace=False
            )
        else:
            raise ValueError(f"Unknown selection method: {method}")
        
        selected_individuals = np.concatenate(
            [elites, selected_remaining]
        )
        selected_paths = {ind.weight_path for ind in selected_individuals}
        paths_to_remove = all_individual_paths - selected_paths
        for path in paths_to_remove:
            if os.path.exists(path):
                try:
                    import shutil
                    shutil.rmtree(path)
                    logger.info(f"Removed unselected individual: {path}")
                except Exception as e:
                    logger.warning(f"Failed to remove {path}: {str(e)}")

        return selected_individuals.tolist()

    def select_mating_parents(
        self,
        *,
        method: str,
        parent_count: int,
        pair_count: int,
        step: int | None = None,
    ) -> List[Tuple[Individual, ...]]:
        if parent_count != 2:
            raise ValueError(
                f"Unsupported parent count: {parent_count}; expected 2"
            )

        if method == "roulette":
            fitness_scores = [i.fitness_score for i in self.individuals]
            total_fitness = sum(fitness_scores)
            prob = [i / total_fitness for i in fitness_scores]

            pairs = []
            for _ in range(pair_count):
                if random.random() <= self.cross_rate:
                    parents = np.random.choice(
                        self.individuals,
                        size=parent_count,
                        p=prob,
                        replace=False,
                    )
                    pairs.append((parents[0], parents[1]))
        elif method == "random":
            pairs = []
            for _ in range(pair_count):
                parents = np.random.choice(
                    self.individuals,
                    size=parent_count,
                    replace=False,
                )
                pairs.append((parents[0], parents[1]))
        else:
            raise ValueError(f"Invalid method: {method}")

        return pairs

    def compute_crossover_weights(
        self,
        parents: Tuple[Individual, ...],
        *,
        pair_index: int,
        step: int | None = None,
    ) -> List[float]:
        return [parent.fitness_score for parent in parents]

    def crossover(
        self,
        method: str = "roulette",
        *,
        step: int | None = None,
    ) -> None:
        logger.info(f"Start Crossover, method: {method}")
        num_pairs = len(self.individuals) // 2
        pairs = self.select_mating_parents(
            method=method,
            parent_count=2,
            pair_count=num_pairs,
            step=step,
        )

        for pair_index, pair in enumerate(pairs):
            individual_id = self.create_candidate_id(
                kind="crossover",
                step=0 if step is None else step,
                ordinal=pair_index,
                parent_ids=tuple(parent.id for parent in pair),
            )
            crossover_step = 0 if step is None else step
            individual_path = os.path.join(
                self.workspace,
                f"individual_{individual_id}",
            )
            parent_ids = tuple(str(parent.id) for parent in pair)
            self._emit_candidate_artifact_event(
                "candidate_artifact_planned",
                candidate_id=individual_id,
                candidate_kind="crossover",
                step=crossover_step,
                ordinal=pair_index,
                ordered_parent_ids=parent_ids,
                artifact_path=individual_path,
                path_preexisted=os.path.exists(individual_path),
                write_started=False,
            )
            try:
                weights = self.compute_crossover_weights(
                    pair,
                    pair_index=pair_index,
                    step=step,
                )
                individual_weight = self.merge_lora_weights(
                    lora_state_dicts=[pair[0].x, pair[1].x],
                    weights=weights,
                    method=self.cross_method,
                    density=0.7,
                    majority_sign_method="total",
                    alpha=1.2,
                )
                individual = Individual(
                    id=individual_id,
                    x=individual_weight,
                    weight_path=individual_path,
                    parent=pair,
                    lora_config_path=self.pools[0],
                    model_name_or_path=self.model_name_or_path,
                )
                individual.save_individual(save_path=individual.weight_path)
                self.individuals.append(individual)
            except Exception as error:
                try:
                    self._emit_candidate_artifact_event(
                        "candidate_artifact_failed",
                        candidate_id=individual_id,
                        candidate_kind="crossover",
                        step=crossover_step,
                        ordinal=pair_index,
                        ordered_parent_ids=parent_ids,
                        artifact_path=individual_path,
                        error_type=type(error).__name__,
                        error_message=self._bounded_candidate_artifact_error(error),
                        artifact_exists_after_failure=os.path.exists(individual_path),
                        partial_artifact_possible=True,
                        write_completed=False,
                    )
                except Exception:
                    pass
                raise
            self._emit_candidate_artifact_event(
                "candidate_artifact_ready",
                candidate_id=individual_id,
                candidate_kind="crossover",
                step=crossover_step,
                ordinal=pair_index,
                ordered_parent_ids=parent_ids,
                artifact_path=individual_path,
                write_completed=True,
                artifact_exists=os.path.exists(individual_path),
                candidate_registered=True,
            )

        logger.info(f"Crossover completed, current population size: {len(self.individuals)}")

    def mutation(self, *, step: int | None = None):
        logger.info(f"Start mutation...")
        mutation_step = (
            getattr(self, "_genome_mutation_step", 0)
            if step is None
            else step
        )
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [
                executor.submit(
                    individual.mutation,
                    individual_mutation_rate=self.individual_mutation_rate,
                    gene_mutation_rate=self.gene_mutation_rate,
                    sigma=self.sigma,
                    best_fitness_score=self.global_max_fitness_score,
                    candidate_id_factory=(
                        lambda individual=individual, ordinal=ordinal: (
                            self.create_candidate_id(
                                kind="mutation",
                                step=mutation_step,
                                ordinal=ordinal,
                                parent_ids=(individual.id,),
                            )
                        )
                    ),
                    candidate_artifact_event_callback=(
                        self._emit_candidate_artifact_event
                    ),
                    candidate_artifact_step=mutation_step,
                    candidate_artifact_ordinal=ordinal,
                ) for ordinal, individual in enumerate(self.individuals)
            ]

            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    self.individuals.append(result)

        logger.info(f"Mutation completed, current population size: {len(self.individuals)}")

    def _step(self, step: int, method: str):
        start_time = time.time()
        # 1. crossover
        self.crossover(method=method, step=step)
        # 2. mutation, mutation create new individual
        self._genome_mutation_step = step
        try:
            self.mutation()
        finally:
            del self._genome_mutation_step
        # 3. evaluate
        ## 3.1 get weighted scores
        weighted_scores = self.evaluate(individuals=self.individuals, split="valid")
        ## 3.2 update global
        self.update_evaluated_state(
            step=step,
            weighted_scores=weighted_scores,
        )
        # 4. selection
        self.individuals = self.selection(method="tournament")
        end_time = time.time()
        logger.info(f"Step {step} takes {(end_time - start_time):.2f} seconds.")
        # 5. save state
        self.update_optimization_state(
            step=step,
            elapsed_time=end_time - start_time,
            weighted_scores=weighted_scores,
        )
        self.report_progress(step=step)
    
    def print_config(self):
        logger.info(f"GA config: ")
        logger.info(
            f"Tasks = {self.tasks}, Task weights = {self.task_weights}, "
            f"Seed = {self.seed}, N = {self.N}, Epochs = {self.epochs}, "
            f"Combine method = {self.combine_method}, "
            f"Cross method = {self.cross_method}, "
            f"cross rate = {self.cross_rate}, mutation rate = {self.individual_mutation_rate}, "
            f"gene mutation rate = {self.gene_mutation_rate}, sigma = {self.sigma}\n"
            f"Early Stop = {self.early_stop}, Early Stop Iter = {self.early_stop_iter}\n"
        )
    
    def search(self):
        start_time = time.time()
        logger.info("Start GA search.")
        self.print_config()

        method = self.method
        self.initialize()
        for step in range(1, self.epochs+1):
            self._step(step=step, method=method)

            if self.should_stop(step=step):
                break

        end_time = time.time()
        return self.finalize_results(elapsed_time=end_time-start_time)
