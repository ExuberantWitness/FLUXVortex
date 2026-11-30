"""Phase-2 M1 + M2 GPU Co-Design Platform:
  - M1: Zero-Copy GPU Newton 1.4 (Warp) <-> FLUXVortex (3D GPU UVLM + Hirato-v2 LEV + Free Wake)
        plus Massive-Parallel Batched GPU Multi-World Engine (N = 1..256 on RTX 4090 D).
  - M2: GPU-Native Warp Timoshenko Composite Beam FEM (Tsai-Wu, Brazier Buckling, Modal Guard)
        + Bi-Level Morphology / Structural-Strength / Control Co-Design Engine.
"""

from __future__ import annotations

__all__ = [
    "newton_fluxvortex_m1",
    "warp_structural_fem_m2",
    "bilevel_codesign_m2",
]
