"""Federated/node-coordinated calibration entry points.

Re-exports the node protocol and coordinator from :mod:`blockharbor.calibration`
under the federated vocabulary.
"""

from .calibration import (
    CalibrationCoordinator,
    CalibrationNode,
    CalibrationSession,
    GradientContribution,
    Node,
    FederatedCalibrator,
    DistributedCalibrator,
    collaborative_calibration,
    pooled_gradient,
)

__all__ = (
    'CalibrationNode',
    'Node',
    'GradientContribution',
    'CalibrationCoordinator',
    'FederatedCalibrator',
    'DistributedCalibrator',
    'CalibrationSession',
    'collaborative_calibration',
    'pooled_gradient',
)
