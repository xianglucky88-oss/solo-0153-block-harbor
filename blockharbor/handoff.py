"""Versioned handoff artifacts for calibration progress.

A handoff bundles everything the receiving party needs to keep working:

* the current calibrated block-sparse encoder weights (embedded as a standard
  Block Harbor weight artifact, so the on-disk weight format stays the
  canonical one);
* the fixed encoder/decoder biases;
* the calibration settings (learning rate, loss variant);
* the number of completed updates (the resume progress).

Raw node samples are intentionally *not* embedded: samples remain on their
nodes and the successor re-attaches the local node datasets.

The container is a strict little-endian binary format.  Bad magic, truncated
payloads and trailing bytes are rejected with :class:`ValueError`, matching
the weight artifact contract.
"""

from dataclasses import dataclass
from struct import Struct

from .artifact import export, restore
from .artifact_reader import Reader
from .calibration import LOSS_MSE, ReconstructionModel
from .wire_format import COEFFICIENT, COUNT

HANDOFF_MAGIC = b'BHHC\x01\x00'
# magic, matrix rows (latent), matrix cols (input), geometry rows,
# geometry cols, learning rate, completed updates, loss variant.
HANDOFF_HEADER = Struct('<6sIIII d Q B')
_WEIGHT_LENGTH = COUNT


@dataclass(frozen=True)
class Handoff:
    """A restored handoff: ready-to-infer model plus resume progress."""

    model: ReconstructionModel
    updates: int
    learning_rate: float
    loss: int = LOSS_MSE

    def session(self, nodes=()):
        """Build a calibration session around the restored model."""
        from .calibration import CalibrationSession
        return CalibrationSession(self.model, nodes)


def _coerce_model(target):
    """Accept a model, session/coordinator or Handoff and return the model."""
    if isinstance(target, ReconstructionModel):
        return target
    model = getattr(target, 'model', None)
    if isinstance(model, ReconstructionModel):
        return model
    if isinstance(target, Handoff):
        return target.model
    raise ValueError('handoff requires a ReconstructionModel or calibration session')


def export_handoff(target):
    """Serialize the current calibration state to handoff artifact bytes."""
    model = _coerce_model(target)
    weights = model.weights
    payload = bytearray(HANDOFF_HEADER.pack(
        HANDOFF_MAGIC,
        weights.rows,
        weights.cols,
        weights.geometry.rows,
        weights.geometry.cols,
        model.learning_rate,
        model.updates,
        LOSS_MSE,
    ))
    weight_blob = export(weights)
    payload.extend(_WEIGHT_LENGTH.pack(len(weight_blob)))
    payload.extend(weight_blob)
    for value in model.encoder_bias:
        payload.extend(COEFFICIENT.pack(float(value)))
    for value in model.decoder_bias:
        payload.extend(COEFFICIENT.pack(float(value)))
    return bytes(payload)


def restore_handoff(blob):
    """Parse and validate a handoff artifact, rebuilding the live model."""
    reader = Reader(blob)
    try:
        magic, rows, cols, geometry_rows, geometry_cols, learning_rate, updates, loss = \
            reader.read(HANDOFF_HEADER)
    except ValueError as exc:
        raise ValueError('truncated handoff header') from exc
    if magic != HANDOFF_MAGIC:
        raise ValueError('invalid handoff magic or version')
    if loss != LOSS_MSE:
        raise ValueError('unsupported handoff calibration loss')
    if not rows or not cols:
        raise ValueError('invalid handoff model dimensions')

    weight_length, = reader.read(_WEIGHT_LENGTH)
    if weight_length > reader.remaining:
        raise ValueError('truncated handoff weight payload')
    weight_blob = bytes(reader.read(Struct(f'<{weight_length}s'))[0])
    weights = restore(weight_blob)
    if (weights.rows, weights.cols, weights.geometry.rows, weights.geometry.cols) != \
            (rows, cols, geometry_rows, geometry_cols):
        raise ValueError('handoff header does not match embedded weights')

    encoder_bias = tuple(reader.read(COEFFICIENT)[0] for _ in range(rows))
    decoder_bias = tuple(reader.read(COEFFICIENT)[0] for _ in range(cols))
    if reader.remaining:
        raise ValueError('trailing handoff data')

    model = ReconstructionModel(
        weights, encoder_bias, decoder_bias, learning_rate=learning_rate)
    model.updates = updates
    return Handoff(model=model, updates=updates, learning_rate=learning_rate, loss=loss)


def save_handoff(path, target):
    """Write a handoff artifact to ``path`` and return the bytes written."""
    blob = export_handoff(target)
    with open(path, 'wb') as handle:
        handle.write(blob)
    return blob


def load_handoff(path):
    """Read and restore a handoff artifact from ``path``."""
    with open(path, 'rb') as handle:
        return restore_handoff(handle.read())


# Checkpoint-style aliases.
export_checkpoint = export_handoff
restore_checkpoint = restore_handoff
save_checkpoint = save_handoff
load_checkpoint = load_handoff

# Calibration-artifact style aliases.
export_calibration_artifact = export_handoff
restore_calibration_artifact = restore_handoff
save_calibration_artifact = save_handoff
load_calibration_artifact = load_handoff

