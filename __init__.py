"""
AI-Based Reservoir Characterization of Carbonate Rocks.

Modular scientific Python package integrating:
- Multi-well petrophysics & carbonate pore-type evaluation
- Well-to-seismic tie & deterministic/statistical wavelet extraction
- Complex trace, spectral, texture, and structural seismic attributes
- Horizon-guided Low-Frequency Model (LFM) & Model-Based Acoustic Impedance Inversion
- Leave-One-Well-Out (LOWO) Machine Learning & SHAP physical interpretability
"""

import os

os.environ.setdefault("KMP_AFFINITY", "disabled")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "1.0.0"

