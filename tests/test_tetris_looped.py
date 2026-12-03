"""Unit tests for the bitboard Tetris engine and TetrisMiniInkling looped transformer."""

from __future__ import annotations

import numpy as np
import torch

from looped_transformer.model import (
    LoopedTransformerConfig,
    MiniInkling,
    TetrisLoopedConfig,
    TetrisMiniInkling,
)
from looped_transformer.tetris_compare import play_games
from looped_transformer.tetris_env import (
    PIECE_ROTATIONS,
    ExpertTeacher,
    TetrisEnv,
    get_tables,
    simulate_placement,
)
from looped_transformer.tetris_train import collect_tetris_dataset, train_tetris_model


def test_tetromino_rotations_have_four_cells() -> None:
    for pid, rotations in enumerate(PIECE_ROTATIONS):
        assert len(rotations) in (1, 2, 4), f"Unexpected rotation count for piece {pid}"
        seen = set()
        for cells in rotations:
            assert len(cells) == 4
            assert len(set(cells)) == 4
            assert min(r for r, _ in cells) == 0
            assert min(c for _, c in cells) == 0
            canonical = tuple(sorted(cells))
            assert canonical not in seen, f"Duplicate rotation in piece {pid}"
            seen.add(canonical)


def test_line_clear_and_top_out() -> None:
    tables = get_tables(height=8, width=4)
    # Place horizontal I-piece (pid=0, rot=0, col=0) on an empty 4-wide board -> clears 1 line!
    spec_i = tables.spec_by_piece_action[0][0]
    rows = [0] * 8
    new_rows, cleared, _, over = simulate_placement(rows, spec_i, tables)
    assert not over
    assert cleared == 1
    assert all(r == 0 for r in new_rows)

    # Top-out when top row is already occupied
    full_top = [tables.full_mask] + [0] * 7
    _, _, _, over2 = simulate_placement(full_top, spec_i, tables)
    assert over2


def test_seven_bag_and_matched_seeds() -> None:
    env1 = TetrisEnv(height=20, width=10, seed=123)
    env2 = TetrisEnv(height=20, width=10, seed=123)
    seq1 = [env1.current_piece, env1.next_piece] + [env1._draw_piece() for _ in range(12)]
    seq2 = [env2.current_piece, env2.next_piece] + [env2._draw_piece() for _ in range(12)]
    assert seq1 == seq2
    # First 7 pieces must be a permutation of 0..6, next 7 also a permutation of 0..6
    assert sorted(seq1[:7]) == list(range(7))
    assert sorted(seq1[7:14]) == list(range(7))


def test_tetris_model_param_invariance_and_loop_extrapolation() -> None:
    cfg1 = TetrisLoopedConfig(d_model=64, n_heads=4, d_ff=192, num_loops=1)
    cfg6 = TetrisLoopedConfig(d_model=64, n_heads=4, d_ff=192, num_loops=6)
    m1 = TetrisMiniInkling(cfg1)
    m6 = TetrisMiniInkling(cfg6)

    # Physical parameter count MUST be identical regardless of num_loops
    assert m1.parameter_summary()["total"] == m6.parameter_summary()["total"]
    assert cfg1.effective_layers(1) == 4
    assert cfg1.effective_layers(3) == 8
    assert cfg1.effective_layers(6) == 14

    # Dynamic loop override + diagnostics
    board = torch.randint(0, 2, (3, 20, 10)).float()
    cur = torch.tensor([0, 1, 2])
    nxt = torch.tensor([3, 4, 5])
    vmask = torch.from_numpy(get_tables(20, 10).valid_masks[cur.numpy()])

    out = m1(
        board,
        cur,
        nxt,
        valid_mask=vmask,
        num_loops=5,
        return_loop_logits=True,
        return_loop_stats=True,
    )
    assert out["logits"].shape == (3, 40)
    assert len(out["loop_logits"]) == 5
    assert len(out["rel_deltas"]) == 5
    assert len(out["gate_means"]) == 4  # Applied on passes 2..5
    # Masked invalid actions must have strongly negative logits
    assert (out["logits"][~vmask] <= -1e8).all()


def test_gradients_flow_through_loop_gate_and_core() -> None:
    cfg = TetrisLoopedConfig(d_model=32, n_heads=2, d_ff=64, num_loops=3, gate_rank=8)
    model = TetrisMiniInkling(cfg)

    board = torch.rand(4, 20, 10)
    cur = torch.randint(0, 7, (4,))
    nxt = torch.randint(0, 7, (4,))
    out = model(board, cur, nxt, num_loops=3, return_loop_logits=True)
    loss = sum(lg.pow(2).mean() for lg in out["loop_logits"])
    loss.backward()

    assert model.inter_loop_gate is not None
    assert model.inter_loop_gate.msg_up.weight.grad is not None
    assert model.inter_loop_gate.msg_up.weight.grad.abs().sum().item() > 0
    assert model.core[0].attn.qkv.weight.grad is not None
    assert model.core[0].attn.qkv.weight.grad.abs().sum().item() > 0


def test_causal_mini_inkling_smoke() -> None:
    cfg = LoopedTransformerConfig(vocab_size=32, d_model=32, n_heads=2, d_ff=64, num_loops=2)
    m = MiniInkling(cfg)
    x = torch.randint(0, 32, (2, 12))
    out = m(x, num_loops=4, return_loop_logits=True, return_loop_stats=True)
    assert out["logits"].shape == (2, 12, 32)
    assert len(out["loop_logits"]) == 4


def test_end_to_end_mini_train_and_arena() -> None:
    dataset = collect_tetris_dataset(
        num_samples=320,
        height=12,
        width=6,
        lookahead=1,
        seed=7,
    )
    cfg = TetrisLoopedConfig(
        board_height=12,
        board_width=6,
        d_model=32,
        n_heads=2,
        d_ff=64,
        num_loops=3,
        gate_rank=8,
    )
    model, _ = train_tetris_model(
        dataset=dataset,
        config=cfg,
        loop_mode="deep_sup",
        max_train_loops=3,
        epochs=1,
        batch_size=64,
        val_fraction=0.2,
        seed=7,
    )
    teacher = ExpertTeacher(height=12, width=6, lookahead=1)
    r1 = play_games(model, num_loops=1, seeds=[1, 2], max_pieces=15, eval_teacher=teacher)
    r3 = play_games(model, num_loops=3, seeds=[1, 2], max_pieces=15, eval_teacher=teacher)
    assert r1.effective_layers < r3.effective_layers
    assert r1.total_params == r3.total_params
    assert len(r1.lines_per_game) == 2


def test_side_by_side_arena_match_and_garbage() -> None:
    from looped_transformer.tetris_app import ArenaMatch

    cfg = TetrisLoopedConfig(
        board_height=12,
        board_width=6,
        d_model=32,
        n_heads=2,
        d_ff=64,
        num_loops=4,
        gate_rank=8,
    )
    model = TetrisMiniInkling(cfg)
    match = ArenaMatch(
        model=model,
        checkpoint_name="test.pt",
        left_loops=1,
        right_loops=4,
        seed=99,
        garbage_rows=3,
    )
    snap0 = match.snapshot()
    # Both boards start with identical garbage and identical pieces
    assert snap0["left"]["board"] == snap0["right"]["board"]
    assert snap0["left"]["current_piece"] == snap0["right"]["current_piece"]
    assert snap0["left"]["effective_layers"] == 4
    assert snap0["right"]["effective_layers"] == 10

    snap1 = match.step()
    assert snap1["meta"]["step"] == 1
    assert len(snap1["left"]["last_move"]["trace"]) == 1
    assert len(snap1["right"]["last_move"]["trace"]) == 4

    snap_reset = match.reset(seed=7, left_loops=2, right_loops=5, garbage_rows=0)
    assert snap_reset["meta"]["step"] == 0
    assert snap_reset["left"]["num_loops"] == 2
    assert snap_reset["right"]["num_loops"] == 5
    assert all(cell == 0 for row in snap_reset["left"]["board"] for cell in row)
