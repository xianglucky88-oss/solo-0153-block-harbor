"""Tied-weight ReLU reconstruction model and collaborative calibration.

Thin vocabulary module re-exporting :mod:`blockharbor.calibration` so that
callers can import the reconstruction calibrator under the model-oriented
name.
"""

from .calibration import (
    CalibrationCoordinator,
    CalibrationNode,
    CalibrationSession,
    GradientContribution,
    ReconstructionModel,
    UpdateReport,
    calibrate,
    collaborative_calibration,
    enumerate_slots,
    flat_coefficients,
    pooled_gradient,
    with_coefficients,
)

ReconstructionAutoencoder = ReconstructionModel
TiedReconstructor = ReconstructionModel
CalibrationTrainer = CalibrationSession
ReconstructionCalibrator = ReconstructionModel

__all__ = (
    'ReconstructionModel',
    'ReconstructionAutoencoder',
    'TiedReconstructor',
    'ReconstructionCalibrator',
    'CalibrationTrainer',
    'CalibrationSession',
    'CalibrationCoordinator',
    'CalibrationNode',
    'GradientContribution',
    'UpdateReport',
    'calibrate',
    'collaborative_calibration',
    'enumerate_slots',
    'flat_coefficients',
    'with_coefficients',
    'pooled_gradient',
)
