"""CANDOR: observation certificates for contact-ready reconstruction from RGB images.

Classical multi-view reconstruction (COLMAP SfM + PatchMatch MVS + screened
Poisson) produces a watertight visual mesh M_v. A per-face certificate computed
from the same multi-view evidence decides which faces were actually observed;
only certified faces enter the collision mesh M_c, and a grasp is executed only
when both finger pads land on certified surface.
"""

__version__ = "0.2.0"
