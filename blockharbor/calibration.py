"""Collaborative calibration of the tied-weight ReLU reconstruction model.

The calibrated model is a small block-sparse autoencoder:

* the encoder is ``h = ReLU(W x + b_enc)``;
* the decoder reuses the *transpose* of the same block-sparse weights,
  ``y = W^T h + b_dec``;
* both biases are fixed and are never part of the update;
* only coefficient slots that already exist inside stored blocks are
  trainable.  Positions belonging to missing blocks are structurally zero
  and stay zero forever.

Calibration is vanilla full-batch gradient descent on the mean squared
reconstruction error.  A distributed update pools the *sum* of the local
per-sample gradients from every node and divides by the total number of
participating samples, so partitioning one fixed batch across any number of
nodes (with any unequal local counts) produces exactly the same update as
processing the batch centrally.

The trainer keeps the live :class:`~blockharbor.network.Network` (and the
:class:`~blockharbor.affine.Affine` layers it was built from) up to date:
after every completed update the existing batch inference entry evaluates
the newest calibrated coefficients.
"""

from dataclasses import dataclass
from math import fsum, isfinite, sqrt

from .affine import Affine
from .bias import add_bias, bias_terms
from .expand import expand
from .input_vector import vector
from .matvec import multiply, transpose_multiply
from .network import Network
from .sparse import Sparse
from .tile import Tile
from .transpose_index import transposed

#: Loss variant serialized inside handoff artifacts.  ``mse`` is the mean
#: squared error averaged over every output coordinate and every sample.
LOSS_MSE = 0


def _validate_learning_rate(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('learning rate must be a finite non-negative number')
    value = float(value)
    if not isfinite(value) or value < 0.0:
        raise ValueError('learning rate must be a finite non-negative number')
    return value


def _prepare_samples(samples):
    """Normalize a sequence of ``(noisy_input, clean_target)`` pairs."""
    if samples is None:
        return ()
    try:
        iterator = iter(samples)
    except TypeError as exc:
        raise ValueError('calibration samples must be (input, target) pairs') from exc
    prepared = []
    for pair in iterator:
        try:
            noisy, clean = pair
        except (TypeError, ValueError) as exc:
            raise ValueError('each calibration sample must be a (noisy_input, clean_target) pair') from exc
        prepared.append((noisy, clean))
    return tuple(prepared)


@dataclass(frozen=True)
class Slot:
    """One trainable coefficient position inside an existing stored tile."""

    index: int
    stripe: int
    tile_column: int
    local: int
    offset: int
    row: int
    col: int


def enumerate_slots(sparse):
    """Return every stored coefficient slot in canonical storage order."""
    slots = []
    index = 0
    block_rows = sparse.geometry.rows
    block_cols = sparse.geometry.cols
    for i, stripe in enumerate(sparse.stripes):
        for tile in stripe:
            height, width = sparse.geometry.extents(sparse.rows, sparse.cols, i, tile.column)
            column_start = tile.column * block_cols
            for local in range(height):
                for offset in range(width):
                    slots.append(Slot(
                        index=index,
                        stripe=i,
                        tile_column=tile.column,
                        local=local,
                        offset=offset,
                        row=i * block_rows + local,
                        col=column_start + offset,
                    ))
                    index += 1
    return tuple(slots)


def flat_coefficients(sparse):
    """All stored coefficients as one flat tuple in slot order."""
    return tuple(value for stripe in sparse.stripes for tile in stripe for value in tile.values)


def with_coefficients(sparse, values):
    """Rebuild ``sparse`` with replacement tile values, keeping its layout."""
    values = tuple(values)
    expected = sum(len(tile.values) for stripe in sparse.stripes for tile in stripe)
    if len(values) != expected:
        raise ValueError('coefficient vector length does not match stored slots')
    position = 0
    stripes = []
    for stripe in sparse.stripes:
        new_stripe = []
        for tile in stripe:
            size = len(tile.values)
            new_stripe.append(Tile(tile.column, values[position:position + size]))
            position += size
        stripes.append(tuple(new_stripe))
    return Sparse(sparse.rows, sparse.cols, sparse.geometry, tuple(stripes))


@dataclass(frozen=True)
class UpdateReport:
    """Outcome of one completed calibration update."""

    step: int
    samples: int
    mse_before: float
    mse_after: float
    gradient_norm: float


@dataclass(frozen=True)
class GradientContribution:
    """A node's contribution to one pooled update.

    ``sums`` holds the coordinate-wise *sum* of the per-sample gradients of
    the per-sample mean squared error (the ``1/N`` pooling is applied by the
    coordinator).  ``count`` is the number of samples represented.
    """

    node: str
    count: int
    sums: tuple[float, ...]


class ReconstructionModel:
    """Tied-weight ReLU reconstruction model with fixed biases.

    Parameters
    ----------
    weights:
        The block-sparse encoder matrix ``W`` with shape ``(latent, input)``.
        Its stored tile slots are the only trainable parameters; absent
        blocks remain zero.
    encoder_bias, decoder_bias:
        Fixed biases of lengths ``weights.rows`` and ``weights.cols``.
        ``None`` means zero bias, matching :class:`Affine` semantics.
    learning_rate:
        Gradient descent step size.
    network:
        Optionally an existing two-layer :class:`Network` built as
        ``((Affine(W, encoder_bias), 'relu'),
          (Affine(transposed(W), decoder_bias), 'linear'))``.  The model then
        drives that very network, so ``Network.run`` always observes the
        latest calibrated weights.  When omitted a matching network is
        created internally and exposed as :attr:`network`.
    """

    def __init__(self, weights=None, encoder_bias=None, decoder_bias=None,
                 learning_rate=0.1, *, network=None):
        self._learning_rate = _validate_learning_rate(learning_rate)
        self.updates = 0
        self.history = []

        if network is not None:
            self._adopt_network(network, weights)
        else:
            if not isinstance(weights, Sparse):
                raise ValueError('weights must be a block-sparse Sparse matrix')
            self._weights = weights
            self._encoder_bias = bias_terms(encoder_bias, weights.rows)
            self._decoder_bias = bias_terms(decoder_bias, weights.cols)
            self._encoder = Affine(weights, self._encoder_bias)
            self._decoder = Affine(transposed(weights), self._decoder_bias)
            self._network = Network(((self._encoder, 'relu'),
                                     (self._decoder, 'linear')))

        self._slots = enumerate_slots(self._weights)
        if len(self._slots) != self.parameter_count:
            raise ValueError('parameter layout does not match stored coefficients')

    def _adopt_network(self, network, weights):
        if not isinstance(network, Network):
            raise ValueError('network must be a blockharbor.Network')
        steps = getattr(network, '_steps', None)
        if not steps or len(steps) != 2:
            raise ValueError('calibration requires a two-layer reconstruction Network')
        (encoder_layer, _encoder_activation), (decoder_layer, _decoder_activation) = steps
        if not isinstance(encoder_layer, Affine) or not isinstance(decoder_layer, Affine):
            raise ValueError('network layers must be Affine layers')
        encoder_weights = encoder_layer.weights
        if weights is not None and weights is not encoder_weights:
            # Allow passing the canonical W explicitly only when it is the
            # same object the encoder layer already holds.
            raise ValueError('network encoder weights do not match the supplied weights')
        if decoder_layer.weights.rows != encoder_weights.cols or \
                decoder_layer.weights.cols != encoder_weights.rows:
            raise ValueError('decoder must use the transposed encoder weight shape')
        if expand(decoder_layer.weights) != tuple(zip(*expand(encoder_weights))):
            raise ValueError('decoder weights must be the transpose of the encoder weights')
        self._weights = encoder_weights
        self._encoder = encoder_layer
        self._decoder = decoder_layer
        self._network = network
        self._encoder_bias = encoder_layer.bias
        self._decoder_bias = decoder_layer.bias

    # -- basic state -------------------------------------------------------

    @property
    def weights(self):
        """Current encoder sparse matrix (calibrated after every update)."""
        return self._weights

    @property
    def encoder_bias(self):
        return self._encoder_bias

    @property
    def decoder_bias(self):
        return self._decoder_bias

    @property
    def learning_rate(self):
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self._learning_rate = _validate_learning_rate(value)

    @property
    def slots(self):
        return self._slots

    @property
    def parameter_count(self):
        return sum(len(tile.values)
                   for stripe in self._weights.stripes for tile in stripe)

    @property
    def network(self):
        """The live batch inference entry backed by the current weights."""
        return self._network

    @property
    def encoder(self):
        return self._encoder

    @property
    def decoder(self):
        return self._decoder

    # -- forward and objective --------------------------------------------

    def _forward(self, sample):
        noisy, _clean = sample
        x = vector(noisy, self._weights.cols)
        z = add_bias(multiply(self._weights, x), self._encoder_bias)
        hidden = tuple(value if value > 0.0 else 0.0 for value in z)
        reconstructed = add_bias(
            transpose_multiply(self._weights, hidden), self._decoder_bias)
        return x, z, hidden, reconstructed

    def reconstruct(self, noisy):
        """Reconstruct one noisy vector with the current calibrated model."""
        return self._network.run([noisy])[0]

    def run_batch(self, examples):
        """Run the existing batch inference entry on ``examples``."""
        return self._network.run(examples)

    # Backwards-friendly alias for callers that think of the model as a
    # callable inference entry.
    __call__ = run_batch

    def mse(self, samples):
        """Mean squared reconstruction error over all samples/coordinates."""
        pairs = _prepare_samples(samples)
        if not pairs:
            raise ValueError('at least one calibration sample is required')
        residuals = []
        width = self._weights.cols
        for pair in pairs:
            _x, _z, _h, reconstructed = self._forward(pair)
            target = vector(pair[1], width)
            residuals.extend((predicted - wanted) ** 2
                             for predicted, wanted in zip(reconstructed, target))
        return fsum(residuals) / (len(pairs) * width)

    # -- gradients ---------------------------------------------------------

    def sample_gradient(self, noisy, clean):
        """Gradient of one sample's mean-coordinate MSE w.r.t. slots.

        The returned tuple is parallel to :attr:`slots` /
        :func:`flat_coefficients`.  Biases are fixed and have no gradient.
        """
        x, z, hidden, reconstructed = self._forward((noisy, clean))
        target = vector(clean, self._weights.cols)
        delta = tuple(predicted - wanted
                      for predicted, wanted in zip(reconstructed, target))
        # u[r] = sum_q W[r, q] * delta[q], the encoder-row backprop signal.
        row_signal = multiply(self._weights, delta)
        scale = 2.0 / self._weights.cols
        gradient = [0.0] * len(self._slots)
        for slot in self._slots:
            r, c = slot.row, slot.col
            decoder_direct = delta[c] * hidden[r]
            encoder_path = (1.0 if z[r] > 0.0 else 0.0) * x[c] * row_signal[r]
            gradient[slot.index] = scale * (decoder_direct + encoder_path)
        return tuple(gradient)

    def gradient(self, samples):
        """Pooled mean gradient of the batch MSE over all trainable slots."""
        pairs = _prepare_samples(samples)
        if not pairs:
            raise ValueError('at least one calibration sample is required')
        per_sample = [self.sample_gradient(noisy, clean) for noisy, clean in pairs]
        count = len(per_sample)
        return tuple(fsum(values[index] for values in per_sample) / count
                     for index in range(len(self._slots)))

    def apply_gradient(self, gradient):
        """Apply one gradient-descent step and publish the new weights."""
        gradient = tuple(gradient)
        if len(gradient) != len(self._slots):
            raise ValueError('gradient length does not match trainable slots')
        if any(not isfinite(value) for value in gradient):
            raise ValueError('gradient contains non-finite values')
        current = flat_coefficients(self._weights)
        updated = tuple(value - self._learning_rate * grad_value
                        for value, grad_value in zip(current, gradient))
        new_weights = with_coefficients(self._weights, updated)
        self._publish(new_weights)
        self.updates += 1
        return self._weights

    def _publish(self, new_weights):
        """Switch the canonical weights and the live inference layers."""
        self._weights = new_weights
        # Affine is a frozen dataclass; its own __post_init__ already uses
        # object.__setattr__ for normalized fields.  Rebinding the weight
        # object is what makes the existing Network/Affine entry observe the
        # newest completed calibration result.
        object.__setattr__(self._encoder, 'weights', new_weights)
        object.__setattr__(self._decoder, 'weights', transposed(new_weights))

    def step(self, samples, *, record=True):
        """One centralized full-batch calibration update on ``samples``."""
        pairs = _prepare_samples(samples)
        if not pairs:
            raise ValueError('at least one calibration sample is required')
        mse_before = self.mse(pairs) if record else None
        gradient = self.gradient(pairs)
        norm = sqrt(fsum(value * value for value in gradient))
        self.apply_gradient(gradient)
        mse_after = self.mse(pairs) if record else None
        report = UpdateReport(self.updates, len(pairs), mse_before, mse_after, norm)
        self.history.append(report)
        return report

    def fit(self, batches, epochs=1):
        """Run ``epochs`` passes over an iterable of batches."""
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError('epochs must be a positive integer')
        reports = []
        for _ in range(epochs):
            for batch in batches:
                reports.append(self.step(batch))
        return reports

    # -- handoff -----------------------------------------------------------

    def export_handoff(self):
        """Serialize model weights, fixed biases and completed progress."""
        from .handoff import export_handoff
        return export_handoff(self)


class CalibrationNode:
    """A node that keeps its own noisy/clean samples locally.

    Raw samples never leave the node; :meth:`contribute` only returns the
    summed gradient contributions needed for the synchronized update.
    """

    def __init__(self, samples, name=None):
        self.samples = _prepare_samples(samples)
        self.name = name

    def contribute(self, model, samples=None):
        """Compute this node's unnormalized gradient sum for one update."""
        pairs = self.samples if samples is None else _prepare_samples(samples)
        per_sample = [model.sample_gradient(noisy, clean) for noisy, clean in pairs]
        width = model.parameter_count
        if per_sample:
            sums = tuple(fsum(values[index] for values in per_sample)
                         for index in range(width))
        else:
            sums = (0.0,) * width
        return GradientContribution(self.name or '', len(pairs), sums)

    # Vocabulary alias for callers describing the node's local gradient pass.
    local_gradient = contribute


def pooled_gradient(model, contributions):
    """Aggregate node contributions into the exact pooled batch gradient."""
    contributions = tuple(contributions)
    total = sum(item.count for item in contributions)
    if total == 0:
        raise ValueError('at least one sample must participate in an update')
    width = model.parameter_count
    for item in contributions:
        if len(item.sums) != width:
            raise ValueError('node gradient width does not match model slots')
    return tuple(fsum(item.sums[index] for item in contributions) / total
                 for index in range(width))


class CalibrationCoordinator:
    """Coordinates synchronized updates across :class:`CalibrationNode` s.

    Each round every node contributes the gradient sum over the samples it
    participates with; the coordinator pools them with sample-count weighting
    and applies a single gradient step to the shared live model.  Because the
    pooled gradient is the mean over the union of samples, the result is
    independent of how the batch was partitioned across nodes.
    """

    def __init__(self, model, nodes=(), *, learning_rate=None):
        if not isinstance(model, ReconstructionModel):
            raise ValueError('coordinator requires a ReconstructionModel')
        self.model = model
        self.nodes = tuple(nodes)
        if learning_rate is not None:
            model.learning_rate = learning_rate
        self.last_contributions = ()

    @staticmethod
    def _resolve_assignments(nodes, assignments):
        if assignments is None:
            return [node.samples for node in nodes]
        if isinstance(assignments, dict):
            resolved = []
            for index, node in enumerate(nodes):
                if node in assignments:
                    raw = assignments[node]
                elif node.name is not None and node.name in assignments:
                    raw = assignments[node.name]
                elif index in assignments:
                    raw = assignments[index]
                else:
                    raw = node.samples
                resolved.append(_prepare_samples(raw))
            return resolved
        if isinstance(assignments, (list, tuple)):
            if len(assignments) != len(nodes):
                raise ValueError('assignment sequence must align with nodes')
            return [_prepare_samples(raw) for raw in assignments]
        raise ValueError('assignments must be a mapping, a sequence, or None')

    def update(self, assignments=None):
        """Run one synchronized pooled update and return its report."""
        if not self.nodes:
            raise ValueError('at least one calibration node is required')
        per_node_samples = self._resolve_assignments(self.nodes, assignments)
        union = []
        for samples in per_node_samples:
            union.extend(samples)
        contributions = [
            node.contribute(self.model, samples)
            for node, samples in zip(self.nodes, per_node_samples)
        ]
        gradient = pooled_gradient(self.model, contributions)
        mse_before = self.model.mse(union)
        norm = sqrt(fsum(value * value for value in gradient))
        self.model.apply_gradient(gradient)
        mse_after = self.model.mse(union)
        report = UpdateReport(self.model.updates, len(union),
                              mse_before, mse_after, norm)
        self.last_contributions = tuple(contributions)
        self.model.history.append(report)
        return report

    def run(self, rounds=1, assignments=None):
        """Run ``rounds`` synchronized updates; returns the reports."""
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            raise ValueError('rounds must be a positive integer')
        return [self.update(assignments) for _ in range(rounds)]

    def export_handoff(self):
        return self.model.export_handoff()


class CalibrationSession:
    """High-level facade binding a live inference entry to nodes.

    Accepts any of:

    * an existing :class:`~blockharbor.network.Network` implementing the
      tied ReLU reconstruction architecture (the recommended way to make the
      current batch inference entry follow calibration);
    * a :class:`ReconstructionModel`;
    * a block-sparse :class:`Sparse` encoder matrix (biases may be supplied).

    The session owns a :class:`CalibrationCoordinator` and proxies the common
    inference / handoff operations.
    """

    def __init__(self, target, nodes=(), *, learning_rate=None,
                 encoder_bias=None, decoder_bias=None):
        if isinstance(target, ReconstructionModel):
            self.model = target
            if learning_rate is not None:
                self.model.learning_rate = learning_rate
        elif isinstance(target, Network):
            self.model = ReconstructionModel(
                target._steps[0][0].weights, network=target,
                learning_rate=0.1 if learning_rate is None else learning_rate)
        elif isinstance(target, Sparse):
            self.model = ReconstructionModel(
                target, encoder_bias, decoder_bias,
                learning_rate=0.1 if learning_rate is None else learning_rate)
        else:
            raise ValueError('session target must be a Network, ReconstructionModel or Sparse')
        self.coordinator = CalibrationCoordinator(self.model, nodes)
        self.nodes = self.coordinator.nodes

    def update(self, assignments=None):
        return self.coordinator.update(assignments)

    def run(self, rounds=1, assignments=None):
        return self.coordinator.run(rounds, assignments)

    def step(self, samples):
        """Centralized single-batch step on the wrapped model."""
        return self.model.step(samples)

    def gradient(self, samples):
        return self.model.gradient(samples)

    def apply_gradient(self, gradient):
        return self.model.apply_gradient(gradient)

    @property
    def weights(self):
        return self.model.weights

    @property
    def updates(self):
        return self.model.updates

    @property
    def history(self):
        return self.model.history

    @property
    def learning_rate(self):
        return self.model.learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        self.model.learning_rate = value

    @property
    def network(self):
        return self.model.network

    def run_batch(self, examples):
        return self.model.run_batch(examples)

    def reconstruct(self, noisy):
        return self.model.reconstruct(noisy)

    def mse(self, samples):
        return self.model.mse(samples)

    def export_handoff(self):
        return self.model.export_handoff()

    def save_handoff(self, path):
        from .handoff import save_handoff
        return save_handoff(path, self.model)

    @classmethod
    def load_handoff(cls, path):
        from .handoff import load_handoff
        handoff = load_handoff(path)
        return cls(handoff.model)

    @classmethod
    def restore_handoff(cls, blob):
        from .handoff import restore_handoff
        handoff = restore_handoff(blob)
        return cls(handoff.model)


def pairs(inputs, targets):
    """Zip parallel noisy-input and clean-target sequences into sample pairs."""
    return tuple(zip(tuple(inputs), tuple(targets)))


def calibrate(weights, samples, *, encoder_bias=None, decoder_bias=None,
              learning_rate=0.1, steps=1, network=None):
    """Centralized calibration convenience entry.

    Builds a :class:`ReconstructionModel` from ``weights`` and runs ``steps``
    full-batch gradient updates on ``samples``.  Returns the calibrated model.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError('steps must be a non-negative integer')
    model = ReconstructionModel(weights, encoder_bias, decoder_bias,
                               learning_rate=learning_rate, network=network)
    for _ in range(steps):
        model.step(samples)
    return model


def collaborative_calibration(target, node_samples, *, learning_rate=None,
                             rounds=1, encoder_bias=None, decoder_bias=None):
    """Partition one batch across nodes and run synchronized calibration.

    ``node_samples`` is a sequence of per-node sample sequences; their union
    is the calibrated batch.  Returns the :class:`CalibrationSession`.
    """
    nodes = tuple(CalibrationNode(samples, name=f'node-{index}')
                  for index, samples in enumerate(node_samples))
    session = CalibrationSession(
        target, nodes, learning_rate=learning_rate,
        encoder_bias=encoder_bias, decoder_bias=decoder_bias)
    session.run(rounds)
    return session


# Descriptive aliases for callers using different vocabulary.
CalibrationModel = ReconstructionModel
AutoencoderCalibrator = ReconstructionModel
Reconstructor = ReconstructionModel
Node = CalibrationNode
FederatedCalibrator = CalibrationCoordinator
DistributedCalibrator = CalibrationCoordinator
Calibrator = CalibrationSession


def __getattr__(name):
    """Lazy handoff re-exports so ``blockharbor.calibration`` is a one-stop API."""
    if name in {'export_handoff', 'restore_handoff', 'save_handoff',
                'load_handoff', 'Handoff'}:
        from . import handoff
        return getattr(handoff, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
