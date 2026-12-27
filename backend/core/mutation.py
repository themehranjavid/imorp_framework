"""
Module 9: Permutation Mutation Engine
Implements standard permutation mutation operators adapted for requirements prioritization
with guaranteed hard-dependency feasibility via topological repair:
  - Swap Mutation (exchanges two genes)
  - Insertion Mutation (removes a gene and inserts it at another position — Tonella-compatible)
  - Inversion Mutation (reverses a sub-segment)
  - Hybrid Adaptive Mutation (randomly selects among the three)
"""
from __future__ import annotations

from enum import Enum
import numpy as np

from .population import HardConstraintRepairer


class MutationType(str, Enum):
    SWAP = "swap"
    INSERTION = "insertion"
    INVERSION = "inversion"
    HYBRID = "hybrid"


class MutationEngine:
    """Applies permutation-preserving mutations and repairs hard dependencies."""

    def __init__(self, repairer: HardConstraintRepairer, mutation_type: MutationType = MutationType.HYBRID) -> None:
        self.repairer = repairer
        self.mutation_type = mutation_type

    @staticmethod
    def swap_mutation(chrom: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(chrom)
        if n < 2:
            return chrom.copy()
        out = chrom.copy()
        i, j = rng.choice(n, size=2, replace=False)
        out[i], out[j] = out[j], out[i]
        return out

    @staticmethod
    def insertion_mutation(chrom: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(chrom)
        if n < 2:
            return chrom.copy()
        i, j = rng.choice(n, size=2, replace=False)
        gene = chrom[i]
        reduced = np.delete(chrom, i)
        out = np.insert(reduced, j, gene).astype(np.int32)
        return out

    @staticmethod
    def inversion_mutation(chrom: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(chrom)
        if n < 2:
            return chrom.copy()
        out = chrom.copy()
        i, j = sorted(int(x) for x in rng.choice(n, size=2, replace=False))
        out[i : j + 1] = out[i : j + 1][::-1]
        return out

    def mutate(self, chrom: np.ndarray, prob: float, rng: np.random.Generator) -> np.ndarray:
        if rng.random() >= prob:
            return chrom.copy()

        mtype = self.mutation_type
        if mtype == MutationType.HYBRID:
            choice = int(rng.integers(0, 3))
            if choice == 0:
                mutated = self.swap_mutation(chrom, rng)
            elif choice == 1:
                mutated = self.insertion_mutation(chrom, rng)
            else:
                mutated = self.inversion_mutation(chrom, rng)
        elif mtype == MutationType.SWAP:
            mutated = self.swap_mutation(chrom, rng)
        elif mtype == MutationType.INSERTION:
            mutated = self.insertion_mutation(chrom, rng)
        elif mtype == MutationType.INVERSION:
            mutated = self.inversion_mutation(chrom, rng)
        else:
            raise ValueError(f"Unsupported mutation type: {mtype}")

        return self.repairer.repair(mutated)
