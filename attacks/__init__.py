"""
Attacks module for IFD-Fintech.

Includes locked scope attacks:
- A1: Oracle White-Box PGD
- A2: Temporal Grinding
- A3: Spectral Matching
"""

from attacks.a1_oracle_whitebox import OracleWhiteBoxPGD
from attacks.a2_grinding import TemporalGrinding
from attacks.a3_spectral_matching import SpectralMatching

# Note: Advanced attacks A1 (OracleWhiteBoxPGD), A2 (TemporalGrinding), and
# A3 (SpectralMatching) in attacks/ are standalone reference implementations
# and not wired into train.py/run_experiments.py due to requiring server-side
# defense state and multi-client gradient visibility at attack time.

__all__ = [
    "OracleWhiteBoxPGD",
    "SpectralMatching",
    "TemporalGrinding",
]
