"""Multi-step algorithmic reasoning tasks for evaluating looped transformers.

Both tasks require multi-step latent computation before emitting a single-token
answer (no chain-of-thought scratchpad), making the effect of loop depth
(`loop=N` vs `loop=M`) clear and measurable across problem difficulty:

1. `var_chase`: Shuffled multi-hop variable/pointer chasing with competing
   chains so the model cannot cheat by copying the sole digit in the prompt.
   Example (hops=3):
       d = c ; a = 7 ; x = 2 ; c = b ; z = y ; b = a ; y = x ; ? d =   -> 7

2. `mod_chain`: Sequential non-commutative modular arithmetic (mod P) combining
   additions, subtractions, and multiplications.
   Example (steps=4, mod 11):
       x = 3 ; + 4 ; * 2 ; - 5 ; * 3 ; =   -> 5
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass
from typing import Sequence

import torch
from torch.utils.data import Dataset


class ReasoningVocab:
    """Compact shared vocabulary for algorithmic reasoning tasks."""

    PAD = "<pad>"
    BOS = "<bos>"

    def __init__(self, modulus: int = 11) -> None:
        self.modulus = modulus
        tokens: list[str] = [
            self.PAD,
            self.BOS,
            "=",
            ";",
            "?",
            "+",
            "-",
            "*",
        ]
        # Digits 0..max(9, modulus-1)
        num_digits = max(10, modulus)
        tokens.extend(str(i) for i in range(num_digits))
        # Variable names a..z and A..Z (52 distinct variables)
        tokens.extend(list(string.ascii_lowercase))
        tokens.extend(list(string.ascii_uppercase))

        self.itos: list[str] = tokens
        self.stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(tokens)}

    @property
    def pad_id(self) -> int:
        return self.stoi[self.PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[self.BOS]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        return [self.stoi[t] for t in tokens]

    def decode(self, ids: Sequence[int]) -> list[str]:
        return [self.itos[i] for i in ids if i != self.pad_id]

    def decode_str(self, ids: Sequence[int]) -> str:
        return " ".join(self.decode(ids))

    def answer_token_ids(self, task: str) -> list[int]:
        if task == "var_chase":
            return [self.stoi[str(i)] for i in range(10)]
        if task == "mod_chain":
            return [self.stoi[str(i)] for i in range(self.modulus)]
        raise ValueError(f"Unknown task: {task}")


@dataclass(frozen=True)
class ReasoningExample:
    prompt_tokens: tuple[str, ...]
    answer_token: str
    difficulty: int  # hops (var_chase) or steps (mod_chain)

    @property
    def prompt_text(self) -> str:
        return " ".join(self.prompt_tokens)


def generate_var_chase_example(
    rng: random.Random,
    hops: int,
    num_chains: int = 2,
    num_values: int = 10,
) -> ReasoningExample:
    """Generate a shuffled multi-hop pointer chasing problem.

    Creates `num_chains` disjoint chains of length `hops` with distinct root
    values, shuffles all assignments, and queries the tail of one chain.
    """
    if hops < 1:
        raise ValueError("hops must be >= 1")
    var_pool = list(string.ascii_lowercase) + list(string.ascii_uppercase)
    needed = num_chains * (hops + 1)
    if needed > len(var_pool):
        raise ValueError(
            f"Need {needed} variables for num_chains={num_chains}, hops={hops}, "
            f"but only {len(var_pool)} available"
        )

    chosen_vars = rng.sample(var_pool, needed)
    root_vals = rng.sample(range(num_values), num_chains)

    statements: list[tuple[str, str, str, str]] = []
    chain_tails: list[tuple[str, int]] = []

    offset = 0
    for c in range(num_chains):
        chain = chosen_vars[offset : offset + hops + 1]
        offset += hops + 1
        val = root_vals[c]
        statements.append((chain[0], "=", str(val), ";"))
        for i in range(1, hops + 1):
            statements.append((chain[i], "=", chain[i - 1], ";"))
        chain_tails.append((chain[-1], val))

    rng.shuffle(statements)
    query_var, answer_val = rng.choice(chain_tails)

    tokens: list[str] = [ReasoningVocab.BOS]
    for stmt in statements:
        tokens.extend(stmt)
    tokens.extend(["?", query_var, "="])

    return ReasoningExample(
        prompt_tokens=tuple(tokens),
        answer_token=str(answer_val),
        difficulty=hops,
    )


def generate_mod_chain_example(
    rng: random.Random,
    steps: int,
    modulus: int = 11,
) -> ReasoningExample:
    """Generate a sequential non-commutative modular arithmetic chain (mod P).

    Because `+`, `-`, and `*` are interleaved, naive order-independent summing
    fails and the model must compose operations sequentially.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")

    val = rng.randrange(modulus)
    tokens: list[str] = [ReasoningVocab.BOS, "x", "=", str(val)]

    ops = ["+", "-", "*"]
    for _ in range(steps):
        op = rng.choice(ops)
        if op == "*":
            # Avoid trivial *0 or *1 so every multiplication changes state meaningfully
            operand = rng.randrange(2, modulus)
            val = (val * operand) % modulus
        else:
            operand = rng.randrange(1, modulus)
            val = (val + operand) % modulus if op == "+" else (val - operand) % modulus
        tokens.extend([";", op, str(operand)])

    tokens.extend([";", "="])
    return ReasoningExample(
        prompt_tokens=tuple(tokens),
        answer_token=str(val),
        difficulty=steps,
    )


class ReasoningDataset(Dataset):
    """Padded PyTorch dataset of algorithmic reasoning examples.

    Sequences are right-padded with `<pad>`, and `query_pos` points to the exact
    index of the final `=` token. Because causal attention only looks backward,
    prediction at `query_pos` never attends to padding tokens.
    """

    def __init__(
        self,
        examples: list[ReasoningExample],
        vocab: ReasoningVocab,
        max_len: int | None = None,
    ) -> None:
        self.examples = examples
        self.vocab = vocab

        encoded = [vocab.encode(ex.prompt_tokens) for ex in examples]
        self.max_len = max_len or max(len(seq) for seq in encoded)

        n = len(examples)
        self.input_ids = torch.full((n, self.max_len), vocab.pad_id, dtype=torch.long)
        self.query_pos = torch.zeros(n, dtype=torch.long)
        self.targets = torch.zeros(n, dtype=torch.long)
        self.difficulties = torch.zeros(n, dtype=torch.long)

        for i, (seq, ex) in enumerate(zip(encoded, examples)):
            if len(seq) > self.max_len:
                raise ValueError(
                    f"Sequence length {len(seq)} exceeds max_len={self.max_len}"
                )
            self.input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            self.query_pos[i] = len(seq) - 1
            self.targets[i] = vocab.stoi[ex.answer_token]
            self.difficulties[i] = ex.difficulty

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "query_pos": self.query_pos[idx],
            "target": self.targets[idx],
            "difficulty": self.difficulties[idx],
        }


def build_datasets(
    task: str,
    train_size: int = 8000,
    test_size: int = 1200,
    train_difficulties: Sequence[int] = (1, 2, 3, 4, 5, 6),
    test_difficulties: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8),
    seed: int = 42,
    modulus: int = 11,
    num_chains: int = 2,
) -> tuple[ReasoningVocab, ReasoningDataset, ReasoningDataset]:
    """Generate disjoint train and test datasets with balanced difficulties."""
    vocab = ReasoningVocab(modulus=modulus)
    rng = random.Random(seed)

    def _gen_one(diff: int) -> ReasoningExample:
        if task == "var_chase":
            return generate_var_chase_example(rng, hops=diff, num_chains=num_chains)
        if task == "mod_chain":
            return generate_mod_chain_example(rng, steps=diff, modulus=modulus)
        raise ValueError(f"Unknown task '{task}'. Choose from: var_chase, mod_chain")

    seen: set[tuple[str, ...]] = set()

    def _gen_split(total: int, diffs: Sequence[int]) -> list[ReasoningExample]:
        items: list[ReasoningExample] = []
        per_diff = max(1, total // len(diffs))
        remainder = total - per_diff * len(diffs)
        for idx, d in enumerate(diffs):
            count = per_diff + (1 if idx < remainder else 0)
            attempts = 0
            collected = 0
            while collected < count:
                attempts += 1
                ex = _gen_one(d)
                # Deduplicate to prevent exact prompt leakage between splits
                if ex.prompt_tokens not in seen or attempts > count * 20:
                    seen.add(ex.prompt_tokens)
                    items.append(ex)
                    collected += 1
        rng.shuffle(items)
        return items

    train_examples = _gen_split(train_size, train_difficulties)
    test_examples = _gen_split(test_size, test_difficulties)

    max_len = max(
        max(len(ex.prompt_tokens) for ex in train_examples),
        max(len(ex.prompt_tokens) for ex in test_examples),
    )

    train_ds = ReasoningDataset(train_examples, vocab, max_len=max_len)
    test_ds = ReasoningDataset(test_examples, vocab, max_len=max_len)
    return vocab, train_ds, test_ds
