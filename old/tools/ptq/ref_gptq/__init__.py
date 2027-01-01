"""Vendored REFERENCE GPTQ (IST-DASLab/gptq, Apache-2.0, commit
2d65066eeb06a5c9ff5184d8cebdf33662c67faf, files gptq.py + quant.py,
unmodified except the package-relative import). Used ONLY as a textbook
control (P2_ALGO=ref_gptq in tools/ptq/gpu_ptq_search.py) so codec cells
sit next to the reference algorithm, not our re-implementation of it.
Never edit; re-vendor to update."""
from .gptq import GPTQ          # noqa: F401
from .quant import Quantizer    # noqa: F401
