"""Training/calibration convenience API for Block Harbor reconstructors."""

from .calibration import (
    CalibrationCoordinator,
    CalibrationModel,
    CalibrationNode,
    CalibrationSession,
    GradientContribution,
    ReconstructionModel,
    UpdateReport,
    calibrate,
    collaborative_calibration,
    pairs,
    pooled_gradient,
)
from .handoff import (
    Handoff,
    export_handoff,
    load_handoff,
    restore_handoff,
    save_handoff,
)


def run_calibration(weights, samples, *, learning_rate=0.1, steps=1,
                    encoder_bias=None, decoder_bias=None, network=None):
    """Alias for :func:`calibrate`: centralized calibration of one batch."""
    return calibrate(weights, samples, encoder_bias=encoder_bias,
                     decoder_bias=decoder_bias, learning_rate=learning_rate,
                     steps=steps, network=network)


def run_federated_calibration(target, node_samples, *, learning_rate=None,
                              rounds=1, encoder_bias=None, decoder_bias=None):
    """Alias for :func:`collaborative_calibration`."""
    return collaborative_calibration(
        target, node_samples, learning_rate=learning_rate, rounds=rounds,
        encoder_bias=encoder_bias, decoder_bias=decoder_bias)


Trainer = CalibrationSession
FederatedTrainer = CalibrationCoordinator
Calibrator = CalibrationSession

__all__ = (
    'ReconstructionModel',
    'CalibrationModel',
    'CalibrationSession',
    'CalibrationCoordinator',
    'CalibrationNode',
    'GradientContribution',
    'UpdateReport',
    'calibrate',
    'run_calibration',
    'collaborative_calibration',
    'run_federated_calibration',
    'pairs',
    'pooled_gradient',
    'Trainer',
    'Calibrator',
    'FederatedTrainer',
    'Handoff',
    'export_handoff',
    'restore_handoff',
    'save_handoff',
    'load_handoff',
)
