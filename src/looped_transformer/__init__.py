"""Tiny Inkling-2-inspired Looped Transformer (for Tetris and algorithmic reasoning)."""

from looped_transformer.model import (
    LoopedTransformerConfig,
    MiniInkling,
    TetrisLoopedConfig,
    TetrisMiniInkling,
)
from looped_transformer.tetris_env import ExpertTeacher, TetrisEnv

__all__ = [
    "ExpertTeacher",
    "LoopedTransformerConfig",
    "MiniInkling",
    "TetrisEnv",
    "TetrisLoopedConfig",
    "TetrisMiniInkling",
]
