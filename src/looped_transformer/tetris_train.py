"""Generate expert Tetris datasets and train TetrisMiniInkling.

Supports two training modes for loop=N vs loop=M experiments:
  - `deep_sup` (default, variable-loop ready): supervises every loop pass 1..max_loops
    so a single checkpoint can be evaluated at ANY test-time loop count K (1, 2, 3, 4, 6, 8...).
  - `fixed`: trains with a fixed `num_loops=N` (e.g., compare a loop=1 model vs a loop=4
    model with the exact same physical parameter count).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from looped_transformer.model import TetrisLoopedConfig, TetrisMiniInkling
from looped_transformer.tetris_env import ExpertTeacher, TetrisEnv


def collect_tetris_dataset(
    num_samples: int = 12000,
    height: int = 20,
    width: int = 10,
    lookahead: int = 1,
    teacher_style: str = "combo",
    explore_eps: float = 0.15,
    max_steps_per_game: int = 300,
    seed: int = 42,
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Collect (board, cur_piece, next_piece, valid_mask, q_values, best_action) tuples.

    Uses epsilon-greedy trajectory perturbation (`explore_eps`) so the dataset
    covers both clean expert play and messy recovery states, while ALWAYS
    recording the exact expert teacher's Q-values and optimal action as labels.
    """
    if cache_path is not None and cache_path.exists():
        data = np.load(cache_path)
        if (
            int(data["boards"].shape[0]) == num_samples
            and int(data["boards"].shape[1]) == height
            and int(data["boards"].shape[2]) == width
        ):
            print(f"[data] Loaded cached dataset ({num_samples} samples) from {cache_path}")
            return {k: data[k] for k in data.files}

    t0 = time.perf_counter()
    rng = random.Random(seed)
    teacher = ExpertTeacher(
        height=height, width=width, lookahead=lookahead, style=teacher_style
    )
    num_actions = 4 * width

    boards = np.zeros((num_samples, height, width), dtype=np.float32)
    cur_pieces = np.zeros(num_samples, dtype=np.int64)
    next_pieces = np.zeros(num_samples, dtype=np.int64)
    valid_masks = np.zeros((num_samples, num_actions), dtype=bool)
    q_values = np.zeros((num_samples, num_actions), dtype=np.float32)
    best_actions = np.zeros(num_samples, dtype=np.int64)

    env = TetrisEnv(height=height, width=width, seed=rng.randrange(1 << 30))
    idx = 0
    games = 1
    steps_in_game = 0

    while idx < num_samples:
        board, cur_p, nxt_p, vmask = env.observe()
        q, best_act = teacher.score_actions(env.rows, cur_p, nxt_p)

        boards[idx] = board
        cur_pieces[idx] = cur_p
        next_pieces[idx] = nxt_p
        valid_masks[idx] = vmask
        q_values[idx] = q
        best_actions[idx] = best_act
        idx += 1

        # Perturb trajectory occasionally so student learns recovery on messy boards
        if rng.random() < explore_eps:
            valid_ids = np.flatnonzero(vmask)
            # Pick a random top-k or random valid move for realistic mistakes
            if rng.random() < 0.7 and len(valid_ids) > 3:
                top_k = valid_ids[np.argsort(q[valid_ids])[-min(5, len(valid_ids)) :]]
                exec_act = int(rng.choice(top_k.tolist()))
            else:
                exec_act = int(rng.choice(valid_ids.tolist()))
        else:
            exec_act = best_act

        _, _, done = env.step(exec_act)
        steps_in_game += 1
        if done or steps_in_game >= max_steps_per_game:
            env.reset(seed=rng.randrange(1 << 30))
            games += 1
            steps_in_game = 0

    dt = time.perf_counter() - t0
    print(
        f"[data] Collected {num_samples} Tetris states across {games} games "
        f"({lookahead}-ply teacher) in {dt:.1f}s"
    )

    dataset = {
        "boards": boards,
        "cur_pieces": cur_pieces,
        "next_pieces": next_pieces,
        "valid_masks": valid_masks,
        "q_values": q_values,
        "best_actions": best_actions,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **dataset)
        print(f"[data] Cached dataset to {cache_path}")
    return dataset


def distillation_loss(
    logits: torch.Tensor,
    q_values: torch.Tensor,
    valid_mask: torch.Tensor,
    best_actions: torch.Tensor,
    temperature: float = 2.0,
    kl_weight: float = 0.7,
) -> torch.Tensor:
    """Combined soft-Q KL distillation + hard top-1 cross-entropy loss."""
    masked_q = q_values.masked_fill(~valid_mask, -1e9)
    q_shifted = masked_q - masked_q.max(dim=-1, keepdim=True).values
    teacher_probs = F.softmax(q_shifted / temperature, dim=-1)

    log_probs = F.log_softmax(logits, dim=-1)
    # KL(teacher || student) = sum p * (log p - log q)
    # Compute stably only over valid entries
    safe_teacher_log = torch.where(
        teacher_probs > 1e-12,
        torch.log(teacher_probs.clamp_min(1e-12)),
        torch.zeros_like(teacher_probs),
    )
    kl = (teacher_probs * (safe_teacher_log - log_probs)).sum(dim=-1).mean()
    ce = F.cross_entropy(logits, best_actions)
    return kl_weight * kl + (1.0 - kl_weight) * ce


def evaluate_offline_accuracy(
    model: TetrisMiniInkling,
    loader: DataLoader,
    loop_counts: list[int],
    device: torch.device,
) -> dict[int, dict[str, float]]:
    """Measure top-1 expert agreement, top-3 agreement, and mean Q-regret per loop count."""
    model.eval()
    stats: dict[int, dict[str, float]] = {}
    max_k = max(loop_counts)

    top1_hits = {k: 0 for k in loop_counts}
    top3_hits = {k: 0 for k in loop_counts}
    regret_sum = {k: 0.0 for k in loop_counts}
    total = 0

    with torch.no_grad():
        for boards, cur_p, nxt_p, vmask, q_vals, best_act in loader:
            boards = boards.to(device)
            cur_p = cur_p.to(device)
            nxt_p = nxt_p.to(device)
            vmask = vmask.to(device)
            q_vals = q_vals.to(device)
            best_act = best_act.to(device)

            out = model(
                boards, cur_p, nxt_p, valid_mask=vmask, num_loops=max_k, return_loop_logits=True
            )
            loop_logits = out["loop_logits"]
            best_q = q_vals.gather(1, best_act.unsqueeze(1)).squeeze(1)

            bsz = boards.size(0)
            total += bsz
            for k in loop_counts:
                logits_k = loop_logits[k - 1]
                pred = logits_k.argmax(dim=-1)
                top1_hits[k] += int((pred == best_act).sum().item())

                top3 = logits_k.topk(k=min(3, logits_k.size(-1)), dim=-1).indices
                top3_hits[k] += int((top3 == best_act.unsqueeze(1)).any(dim=-1).sum().item())

                pred_q = q_vals.gather(1, pred.unsqueeze(1)).squeeze(1)
                regret_sum[k] += float((best_q - pred_q).clamp_min(0.0).sum().item())

    for k in loop_counts:
        stats[k] = {
            "top1": top1_hits[k] / max(1, total),
            "top3": top3_hits[k] / max(1, total),
            "mean_regret": regret_sum[k] / max(1, total),
        }
    return stats


def train_tetris_model(
    dataset: dict[str, np.ndarray],
    config: TetrisLoopedConfig,
    loop_mode: str = "deep_sup",
    max_train_loops: int = 4,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    val_fraction: float = 0.1,
    seed: int = 42,
    save_path: Path | None = None,
    device_str: str = "cpu",
) -> tuple[TetrisMiniInkling, dict[str, Any]]:
    """Train TetrisMiniInkling and optionally save checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)

    n = dataset["boards"].shape[0]
    perm = np.random.RandomState(seed).permutation(n)
    val_n = max(256, int(n * val_fraction))
    val_idx = perm[:val_n]
    train_idx = perm[val_n:]

    def _make_loader(indices: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(dataset["boards"][indices]),
            torch.from_numpy(dataset["cur_pieces"][indices]),
            torch.from_numpy(dataset["next_pieces"][indices]),
            torch.from_numpy(dataset["valid_masks"][indices]),
            torch.from_numpy(dataset["q_values"][indices]),
            torch.from_numpy(dataset["best_actions"][indices]),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = _make_loader(train_idx, shuffle=True)
    val_loader = _make_loader(val_idx, shuffle=False)

    model = TetrisMiniInkling(config).to(device)
    params = model.parameter_summary()
    print(
        f"[model] TetrisMiniInkling | total={params['total']:,} params | "
        f"physical_layers={config.physical_layers} "
        f"(prelude={config.n_prelude}, core={config.n_core}, coda={config.n_coda}) | "
        f"mode={loop_mode} | train_loops={max_train_loops if loop_mode != 'fixed' else config.num_loops}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader)
    warmup_steps = max(1, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    eval_loops = (
        sorted(set([1, 2, max_train_loops]))
        if loop_mode != "fixed"
        else [config.num_loops]
    )

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        batches = 0

        for boards, cur_p, nxt_p, vmask, q_vals, best_act in train_loader:
            boards = boards.to(device)
            cur_p = cur_p.to(device)
            nxt_p = nxt_p.to(device)
            vmask = vmask.to(device)
            q_vals = q_vals.to(device)
            best_act = best_act.to(device)

            optimizer.zero_grad(set_to_none=True)

            if loop_mode == "fixed":
                logits = model(boards, cur_p, nxt_p, valid_mask=vmask, num_loops=config.num_loops)
                loss = distillation_loss(logits, q_vals, vmask, best_act)
            elif loop_mode == "deep_sup":
                out = model(
                    boards,
                    cur_p,
                    nxt_p,
                    valid_mask=vmask,
                    num_loops=max_train_loops,
                    return_loop_logits=True,
                )
                loop_logits = out["loop_logits"]
                # Linear weighting across loops 1..K: every loop learns a valid policy,
                # while deeper loops get stronger gradient signal to refine further.
                weights = [float(i + 1) for i in range(len(loop_logits))]
                w_sum = sum(weights)
                loss = sum(
                    (w / w_sum) * distillation_loss(lg, q_vals, vmask, best_act)
                    for w, lg in zip(weights, loop_logits)
                )
            elif loop_mode == "random":
                k = random.randint(1, max_train_loops)
                logits = model(boards, cur_p, nxt_p, valid_mask=vmask, num_loops=k)
                loss = distillation_loss(logits, q_vals, vmask, best_act)
            else:
                raise ValueError(f"Unknown loop_mode: {loop_mode}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            batches += 1

        val_stats = evaluate_offline_accuracy(model, val_loader, eval_loops, device)
        elapsed = time.perf_counter() - t_start
        val_summary = " | ".join(
            f"L={k}: top1={val_stats[k]['top1']*100:.1f}% regret={val_stats[k]['mean_regret']:.2f}"
            for k in eval_loops
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:5.1f}s) | "
            f"loss={running_loss / max(1, batches):.4f} | {val_summary}"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(1, batches),
                "val": val_stats,
            }
        )

    meta: dict[str, Any] = {
        "config": config.to_dict(),
        "loop_mode": loop_mode,
        "max_train_loops": max_train_loops,
        "epochs": epochs,
        "num_samples": n,
        "history": history,
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "meta": meta}, save_path)
        print(f"[ckpt] Saved checkpoint to {save_path}")

    return model, meta


def load_tetris_checkpoint(
    path: Path | str, device: str = "cpu"
) -> tuple[TetrisMiniInkling, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    meta = payload["meta"]
    config = TetrisLoopedConfig.from_dict(meta["config"])
    model = TetrisMiniInkling(config).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny Looped Transformer to play Tetris.")
    parser.add_argument("--samples", type=int, default=16000, help="Expert state-action samples")
    parser.add_argument("--height", type=int, default=20)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--lookahead", type=int, default=1, choices=[1, 2])
    parser.add_argument(
        "--teacher-style",
        type=str,
        default="combo",
        choices=["combo", "flat"],
        help="combo optimizes quadratic Tetris multi-line scoring; flat uses linear El-Tetris",
    )
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-prelude", type=int, default=1)
    parser.add_argument("--n-core", type=int, default=2)
    parser.add_argument("--n-coda", type=int, default=1)
    parser.add_argument("--gate-rank", type=int, default=24)
    parser.add_argument(
        "--loop-mode",
        type=str,
        default="deep_sup",
        choices=["deep_sup", "fixed", "random"],
        help="deep_sup trains one model for all loop counts; fixed trains at --num-loops",
    )
    parser.add_argument("--num-loops", type=int, default=4, help="Fixed or default loop count")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-cache", type=Path, default=Path("data/tetris_expert.npz"))
    parser.add_argument("--save", type=Path, default=Path("checkpoints/tetris_varloop.pt"))
    args = parser.parse_args()

    dataset = collect_tetris_dataset(
        num_samples=args.samples,
        height=args.height,
        width=args.width,
        lookahead=args.lookahead,
        teacher_style=args.teacher_style,
        seed=args.seed,
        cache_path=args.data_cache,
    )
    config = TetrisLoopedConfig(
        board_height=args.height,
        board_width=args.width,
        d_model=args.d_model,
        n_heads=args.n_heads,
        d_ff=args.d_model * 3,
        n_prelude=args.n_prelude,
        n_core=args.n_core,
        n_coda=args.n_coda,
        num_loops=args.num_loops,
        gate_rank=args.gate_rank,
    )
    train_tetris_model(
        dataset=dataset,
        config=config,
        loop_mode=args.loop_mode,
        max_train_loops=args.num_loops,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
