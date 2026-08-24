"""Contact-Ready Real2Sim + Honest Observation Certificates.

Defensible claim (not "we are first at contact/uncertainty Real2Sim"):
Prior contact-aware reconstruction (Van der Merwe et al., GraspFoM) and
uncertainty-aware grasping (vMF-Contact, Phys2Real) rely on learned confidence
coupled to a specific policy or foundation model. We expose calibrated per-face
contact-relevant uncertainty already latent in classical multi-view geometry as
an explicit certificate, decoupled from any grasping method.

Short tagline: Real2Sim should not look good — it should contact correctly,
and admit what it did not see.
"""

__version__ = "0.1.0"

from .certificates import CertificateConfig, compute_face_certificates
from .contact_metrics import ContactEvalConfig, evaluate_contact_ready
from .contact_refine import RefineConfig, build_contact_ready_assets

__all__ = [
    "CertificateConfig",
    "compute_face_certificates",
    "ContactEvalConfig",
    "evaluate_contact_ready",
    "RefineConfig",
    "build_contact_ready_assets",
]
