"""CPU block sparse affine layers with portable weight artifacts."""
from .affine import Affine
from .artifact import export, restore
from .calibration import (
    CalibrationCoordinator,
    CalibrationNode,
    CalibrationSession,
    GradientContribution,
    ReconstructionModel,
    UpdateReport,
    calibrate,
    collaborative_calibration,
    pairs,
)
from .compress import compress
from .geometry import Geometry
from .handoff import Handoff, export_handoff, load_handoff, restore_handoff, save_handoff
from .layout import choose_layout
from .matvec import multiply, transpose_multiply
from .network import Network
