"""MiniInkling: A tiny Inkling-2-inspired Looped Transformer architecture.

Structure mirrors Inkling-2-Mini / TML-d24-varloop-research in a 1:2:1 physical
layer ratio:
    Embeddings -> Prelude (runs 1x) -> Looped Core (runs K times with shared weights
    and a low-rank inter-loop gate) -> Coda (runs 1x) -> LM Head

Effective depth = n_prelude + n_core * num_loops + n_coda
Physical parameter count is completely independent of `num_loops`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoopedTransformerConfig:
    vocab_size: int = 64
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 384
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    num_loops: int = 3
    gate_rank: int = 32
    use_loop_gate: bool = True
    max_seq_len: int = 256
    dropout: float = 0.0
    tie_embeddings: bool = True
    rope_theta: float = 10000.0
    is_causal: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.num_loops < 1:
            raise ValueError("num_loops must be >= 1")
        if self.n_core < 1:
            raise ValueError("n_core must be >= 1")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def physical_layers(self) -> int:
        return self.n_prelude + self.n_core + self.n_coda

    def effective_layers(self, num_loops: int | None = None) -> int:
        loops = self.num_loops if num_loops is None else num_loops
        return self.n_prelude + self.n_core * loops + self.n_coda

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoopedTransformerConfig":
        return cls(**data)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def _build_rope_cache(
    seq_len: int, head_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, n_heads, T, head_dim)
    seq_len = x.size(2)
    c = cos[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim/2)
    s = sin[:seq_len].unsqueeze(0).unsqueeze(0)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class SelfAttention(nn.Module):
    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.is_causal = config.is_causal
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, rope_cos, rope_sin)
        k = _apply_rope(k, rope_cos, rope_sin)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.is_causal,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.out_proj(attn_out)


class SwiGLUMLP(nn.Module):
    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = SelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope_cos, rope_sin)
        x = x + self.mlp(self.norm2(x))
        return x


class LowRankInterLoopGate(nn.Module):
    """Low-rank learned gate integrating current latent state with prelude anchor.

    Inspired by Inkling-2-Mini's between-pass low-rank gating and Huginn's
    input-injection adapter. Because it uses no fixed loop-index table, the
    model generalizes cleanly to arbitrary test-time loop counts M > N_train.
    """

    def __init__(self, d_model: int, rank: int) -> None:
        super().__init__()
        self.norm_state = RMSNorm(d_model)
        self.norm_anchor = RMSNorm(d_model)
        self.msg_down = nn.Linear(2 * d_model, rank, bias=False)
        self.msg_up = nn.Linear(rank, d_model, bias=False)
        self.gate_down = nn.Linear(2 * d_model, rank, bias=False)
        self.gate_up = nn.Linear(rank, d_model, bias=True)

        # Start near identity residual update for stable multi-loop training
        nn.init.zeros_(self.msg_up.weight)
        nn.init.constant_(self.gate_up.bias, -1.0)

    def forward(
        self, h_state: torch.Tensor, h_anchor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat([self.norm_state(h_state), self.norm_anchor(h_anchor)], dim=-1)
        message = self.msg_up(F.silu(self.msg_down(combined)))
        gate = torch.sigmoid(self.gate_up(F.silu(self.gate_down(combined))))
        return h_state + gate * message, gate


class MiniInkling(nn.Module):
    """Small Inkling-2-inspired Looped Transformer (Prelude -> Core x K -> Coda)."""

    def __init__(self, config: LoopedTransformerConfig) -> None:
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)

        self.prelude = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_prelude)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_core)]
        )
        self.inter_loop_gate = (
            LowRankInterLoopGate(config.d_model, config.gate_rank)
            if config.use_loop_gate
            else None
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_coda)]
        )

        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self._init_weights()
        if config.tie_embeddings:
            self.lm_head.weight = self.token_emb.weight

        cos, sin = _build_rope_cache(
            config.max_seq_len, config.head_dim, config.rope_theta, torch.device("cpu")
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                # Keep LowRankInterLoopGate's custom zero/bias initialization intact
                if "inter_loop_gate" in name:
                    if name.endswith(("msg_down", "gate_down", "gate_up")):
                        nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    continue
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.rope_cos.size(0) or self.rope_cos.device != device:
            new_len = max(seq_len, self.rope_cos.size(0))
            cos, sin = _build_rope_cache(
                new_len, self.config.head_dim, self.config.rope_theta, device
            )
            self.rope_cos = cos
            self.rope_sin = sin
        return self.rope_cos, self.rope_sin

    def _run_coda(
        self, h: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        for block in self.coda:
            h = block(h, rope_cos, rope_sin)
        return self.lm_head(self.final_norm(h))

    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: int | None = None,
        return_loop_logits: bool = False,
        return_loop_stats: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        """Run Prelude -> Looped Core (K passes) -> Coda.

        Args:
            input_ids: Token IDs of shape (B, T).
            num_loops: Override the number of core loop passes for this call.
            return_loop_logits: If True, also apply Coda+LM head after every loop
                pass (useful for deep supervision or logit-lens inspection).
            return_loop_stats: If True, return relative hidden-state deltas and
                gate activations per loop.
        """
        loops = self.config.num_loops if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")

        _, seq_len = input_ids.shape
        rope_cos, rope_sin = self._get_rope(seq_len, input_ids.device)

        h = self.emb_drop(self.token_emb(input_ids))

        # 1. Prelude (runs once)
        for block in self.prelude:
            h = block(h, rope_cos, rope_sin)
        h_prelude = h

        # 2. Looped Core (shared weights, runs `loops` times)
        loop_logits: list[torch.Tensor] = []
        rel_deltas: list[float] = []
        gate_means: list[float] = []

        for loop_idx in range(loops):
            h_prev = h
            if loop_idx > 0 and self.inter_loop_gate is not None:
                h, gate = self.inter_loop_gate(h, h_prelude)
                if return_loop_stats:
                    gate_means.append(float(gate.detach().mean().item()))
            elif loop_idx > 0 and return_loop_stats:
                gate_means.append(0.0)

            for block in self.core:
                h = block(h, rope_cos, rope_sin)

            if return_loop_stats:
                with torch.no_grad():
                    denom = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                    delta = (h - h_prev).float().norm(dim=-1) / denom
                    rel_deltas.append(float(delta.mean().item()))

            if return_loop_logits:
                loop_logits.append(self._run_coda(h, rope_cos, rope_sin))

        # 3. Coda (runs once on the final core state)
        final_logits = loop_logits[-1] if return_loop_logits else self._run_coda(
            h, rope_cos, rope_sin
        )

        if not return_loop_logits and not return_loop_stats:
            return final_logits

        result: dict[str, Any] = {"logits": final_logits, "num_loops": loops}
        if return_loop_logits:
            result["loop_logits"] = loop_logits
        if return_loop_stats:
            result["rel_deltas"] = rel_deltas
            result["gate_means"] = gate_means
        return result

    def parameter_summary(self) -> dict[str, int]:
        def _count(module: nn.Module | None) -> int:
            if module is None:
                return 0
            return sum(p.numel() for p in module.parameters())

        # Avoid double-counting tied lm_head weights
        unique_total = sum(p.numel() for p in self.parameters())
        lm_head_extra = 0 if self.config.tie_embeddings else _count(self.lm_head)
        return {
            "embeddings": _count(self.token_emb),
            "prelude": _count(self.prelude),
            "core_shared": _count(self.core),
            "inter_loop_gate": _count(self.inter_loop_gate),
            "coda": _count(self.coda),
            "final_norm_and_head": _count(self.final_norm) + lm_head_extra,
            "total": unique_total,
        }


@dataclass
class TetrisLoopedConfig:
    """Configuration for TetrisMiniInkling (Inkling-2-style looped Tetris policy)."""

    board_height: int = 20
    board_width: int = 10
    num_pieces: int = 7
    num_rotations: int = 4
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 384
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    num_loops: int = 3
    gate_rank: int = 32
    use_loop_gate: bool = True
    dropout: float = 0.0
    rope_theta: float = 10000.0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.num_loops < 1:
            raise ValueError("num_loops must be >= 1")
        if self.n_core < 1:
            raise ValueError("n_core must be >= 1")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def num_actions(self) -> int:
        return self.num_rotations * self.board_width

    @property
    def seq_len(self) -> int:
        # W column tokens + H row tokens + current piece + next piece
        return self.board_width + self.board_height + 2

    @property
    def physical_layers(self) -> int:
        return self.n_prelude + self.n_core + self.n_coda

    def effective_layers(self, num_loops: int | None = None) -> int:
        loops = self.num_loops if num_loops is None else num_loops
        return self.n_prelude + self.n_core * loops + self.n_coda

    def to_backbone_config(self) -> LoopedTransformerConfig:
        return LoopedTransformerConfig(
            vocab_size=self.num_pieces,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            n_prelude=self.n_prelude,
            n_core=self.n_core,
            n_coda=self.n_coda,
            num_loops=self.num_loops,
            gate_rank=self.gate_rank,
            use_loop_gate=self.use_loop_gate,
            max_seq_len=self.seq_len,
            dropout=self.dropout,
            rope_theta=self.rope_theta,
            is_causal=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TetrisLoopedConfig":
        return cls(**data)


class TetrisMiniInkling(nn.Module):
    """Inkling-2-inspired Looped Transformer policy for Tetris.

    Board tokenization (32 tokens for standard 10x20 Tetris):
      - Tokens [0 .. W-1]:   Column tokens (each projects the H cells of that column)
      - Tokens [W .. W+H-1]: Row tokens (each projects the W cells of that row)
      - Token  [W+H]:        Current piece embedding
      - Token  [W+H+1]:      Next piece (lookahead) embedding

    Backbone:
      Prelude (1x) -> Looped Core (K passes, shared weights + low-rank gate) -> Coda (1x)

    Action Head:
      Each column token c in [0 .. W-1] predicts logits for the 4 rotations dropped
      at column c, yielding `4 * W` placement logits (`action = rot * W + col`).
    """

    def __init__(self, config: TetrisLoopedConfig) -> None:
        super().__init__()
        self.config = config
        bb_cfg = config.to_backbone_config()

        # Spatial & piece encoders
        self.col_proj = nn.Linear(config.board_height, config.d_model)
        self.row_proj = nn.Linear(config.board_width, config.d_model)
        self.col_pos = nn.Parameter(torch.randn(1, config.board_width, config.d_model) * 0.02)
        self.row_pos = nn.Parameter(torch.randn(1, config.board_height, config.d_model) * 0.02)

        self.piece_emb = nn.Embedding(config.num_pieces, config.d_model)
        self.piece_role = nn.Parameter(torch.randn(2, config.d_model) * 0.02)
        self.emb_drop = nn.Dropout(config.dropout)

        # Inkling-2-style Prelude -> Looped Core -> Coda
        self.prelude = nn.ModuleList(
            [TransformerBlock(bb_cfg) for _ in range(config.n_prelude)]
        )
        self.core = nn.ModuleList(
            [TransformerBlock(bb_cfg) for _ in range(config.n_core)]
        )
        self.inter_loop_gate = (
            LowRankInterLoopGate(config.d_model, config.gate_rank)
            if config.use_loop_gate
            else None
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(bb_cfg) for _ in range(config.n_coda)]
        )

        self.final_norm = RMSNorm(config.d_model)
        # Shared per-column head predicting 4 rotation scores for each column
        self.action_head = nn.Linear(config.d_model, config.num_rotations)

        self._init_weights()

        cos, sin = _build_rope_cache(
            config.seq_len, config.head_dim, config.rope_theta, torch.device("cpu")
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if "inter_loop_gate" in name:
                    if name.endswith(("msg_down", "gate_down", "gate_up")):
                        nn.init.normal_(module.weight, mean=0.0, std=0.02)
                    continue
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _encode_inputs(
        self,
        board: torch.Tensor,
        current_piece: torch.Tensor,
        next_piece: torch.Tensor,
    ) -> torch.Tensor:
        # board: (B, H, W)
        col_feats = board.transpose(1, 2)  # (B, W, H)
        col_tokens = self.col_proj(col_feats) + self.col_pos
        row_tokens = self.row_proj(board) + self.row_pos

        cur_tok = (self.piece_emb(current_piece) + self.piece_role[0]).unsqueeze(1)
        nxt_tok = (self.piece_emb(next_piece) + self.piece_role[1]).unsqueeze(1)

        tokens = torch.cat([col_tokens, row_tokens, cur_tok, nxt_tok], dim=1)
        return self.emb_drop(tokens)

    def _run_coda_and_head(
        self,
        h: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for block in self.coda:
            h = block(h, rope_cos, rope_sin)
        h = self.final_norm(h)
        # Extract the W column tokens -> (B, W, 4) -> (B, 4, W) -> (B, 4*W)
        col_h = h[:, : self.config.board_width, :]
        logits = self.action_head(col_h).transpose(1, 2).contiguous()
        logits = logits.view(h.size(0), self.config.num_actions)
        if valid_mask is not None:
            logits = logits.masked_fill(~valid_mask, -1e9)
        return logits

    def forward(
        self,
        board: torch.Tensor,
        current_piece: torch.Tensor,
        next_piece: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        return_loop_logits: bool = False,
        return_loop_stats: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        loops = self.config.num_loops if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")

        device = board.device
        if self.rope_cos.device != device:
            self.rope_cos = self.rope_cos.to(device)
            self.rope_sin = self.rope_sin.to(device)

        h = self._encode_inputs(board, current_piece, next_piece)

        # 1. Prelude (runs once)
        for block in self.prelude:
            h = block(h, self.rope_cos, self.rope_sin)
        h_prelude = h

        # 2. Looped Core (shared weights, runs `loops` times)
        loop_logits: list[torch.Tensor] = []
        rel_deltas: list[float] = []
        gate_means: list[float] = []

        for loop_idx in range(loops):
            h_prev = h
            if loop_idx > 0 and self.inter_loop_gate is not None:
                h, gate = self.inter_loop_gate(h, h_prelude)
                if return_loop_stats:
                    gate_means.append(float(gate.detach().mean().item()))
            elif loop_idx > 0 and return_loop_stats:
                gate_means.append(0.0)

            for block in self.core:
                h = block(h, self.rope_cos, self.rope_sin)

            if return_loop_stats:
                with torch.no_grad():
                    denom = h_prev.float().norm(dim=-1).clamp_min(1e-6)
                    delta = (h - h_prev).float().norm(dim=-1) / denom
                    rel_deltas.append(float(delta.mean().item()))

            if return_loop_logits:
                loop_logits.append(
                    self._run_coda_and_head(h, self.rope_cos, self.rope_sin, valid_mask)
                )

        # 3. Coda (runs once on final core state)
        final_logits = (
            loop_logits[-1]
            if return_loop_logits
            else self._run_coda_and_head(h, self.rope_cos, self.rope_sin, valid_mask)
        )

        if not return_loop_logits and not return_loop_stats:
            return final_logits

        result: dict[str, Any] = {"logits": final_logits, "num_loops": loops}
        if return_loop_logits:
            result["loop_logits"] = loop_logits
        if return_loop_stats:
            result["rel_deltas"] = rel_deltas
            result["gate_means"] = gate_means
        return result

    def parameter_summary(self) -> dict[str, int]:
        def _count(module: nn.Module | None) -> int:
            if module is None:
                return 0
            return sum(p.numel() for p in module.parameters())

        enc_params = (
            _count(self.col_proj)
            + _count(self.row_proj)
            + self.col_pos.numel()
            + self.row_pos.numel()
            + _count(self.piece_emb)
            + self.piece_role.numel()
        )
        return {
            "board_and_piece_encoder": enc_params,
            "prelude": _count(self.prelude),
            "core_shared": _count(self.core),
            "inter_loop_gate": _count(self.inter_loop_gate),
            "coda": _count(self.coda),
            "action_head": _count(self.final_norm) + _count(self.action_head),
            "total": sum(p.numel() for p in self.parameters()),
        }
