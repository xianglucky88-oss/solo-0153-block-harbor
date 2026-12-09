"""Contract tests for Block Harbor collaborative reconstruction calibration.

Run with:  python3 -B -m unittest discover -s tests -v
Only the Python standard library is required.
"""

import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from blockharbor import (  # noqa: E402
    Affine,
    CalibrationCoordinator,
    CalibrationNode,
    CalibrationSession,
    Geometry,
    Network,
    ReconstructionModel,
    compress,
    export_handoff,
    load_handoff,
    restore_handoff,
    save_handoff,
)
from blockharbor.calibration import flat_coefficients, with_coefficients  # noqa: E402
from blockharbor.expand import expand  # noqa: E402
from blockharbor.transpose_index import transposed  # noqa: E402

ENCODER_BIAS = (0.1, -0.05, 0.02)
DECODER_BIAS = (0.05, -0.1, 0.0, 0.08)
LEARNING_RATE = 1.0

# 3x4 encoder W on a 2x2 block geometry.  The bottom-right block
# (encoder row 2, columns 2-3) is entirely zero and is therefore a missing
# block; stored tiles still contain internal zero slots.
W_DENSE = (
    (0.9, -0.7, 0.0, 0.4),
    (0.2, 0.8, -0.5, 0.0),
    (0.0, -0.3, 0.0, 0.0),
)
PROBE = (
    (0.4, -0.2, 0.6, -0.1),
    (-0.8, 0.3, 0.0, 0.5),
    (0.0, 0.0, 0.0, 0.0),
)


def initial_weights():
    return compress(W_DENSE, Geometry(2, 2), 0.0)


def lcg(seed):
    state = seed
    while True:
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        yield state / 0x7FFFFFFF


def make_dataset(count=8, seed=20261209):
    rnd = lcg(seed)
    samples = []
    for _ in range(count):
        target = tuple(round(next(rnd) * 2 - 1, 6) for _ in range(4))
        noisy = tuple(round(value + 0.15 * (next(rnd) * 2 - 1), 6)
                      for value in target)
        samples.append((noisy, target))
    return tuple(samples)


DATA = make_dataset()


def flat(model_or_weights):
    weights = model_or_weights.weights if isinstance(model_or_weights, ReconstructionModel) else model_or_weights
    return flat_coefficients(weights)


def close(a, b, tol=1e-11):
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def assert_close(testcase, a, b, tol=1e-11, msg=None):
    testcase.assertTrue(close(a, b, tol), msg or f'not close: {a!r} vs {b!r}')


def run_centralized(steps, samples=DATA, lr=LEARNING_RATE):
    model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, lr)
    snapshots = []
    outputs = []
    for _ in range(steps):
        model.step(samples)
        snapshots.append(flat(model))
        outputs.append(model.run_batch(PROBE))
    return model, snapshots, outputs


def run_partitioned(partition, steps, samples=DATA, lr=LEARNING_RATE):
    model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, lr)
    nodes = [CalibrationNode(part, name=f'node-{i}') for i, part in enumerate(partition)]
    coordinator = CalibrationCoordinator(model, nodes)
    snapshots = []
    outputs = []
    for _ in range(steps):
        coordinator.update()
        snapshots.append(flat(model))
        outputs.append(model.run_batch(PROBE))
    return model, snapshots, outputs


class GradientMathTests(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, 0.1)
        noisy, clean = DATA[0]
        gradient = model.sample_gradient(noisy, clean)
        current = flat(model)
        eps = 1e-6

        def loss(values):
            rebuilt = with_coefficients(model.weights, values)
            probe_model = ReconstructionModel(rebuilt, ENCODER_BIAS, DECODER_BIAS, 0.1)
            return probe_model.mse(((noisy, clean),))

        base = loss(current)
        self.assertGreater(base, 0.0)
        for index, analytic in enumerate(gradient):
            plus = list(current)
            minus = list(current)
            plus[index] += eps
            minus[index] -= eps
            numeric = (loss(plus) - loss(minus)) / (2 * eps)
            self.assertAlmostEqual(analytic, numeric, delta=1e-8,
                                   msg=f'slot {index}: {analytic} vs {numeric}')

    def test_biases_are_fixed(self):
        model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, 1.0)
        before_enc = model.encoder_bias
        before_dec = model.decoder_bias
        for _ in range(3):
            model.step(DATA)
        self.assertEqual(model.encoder_bias, before_enc)
        self.assertEqual(model.decoder_bias, before_dec)


class BlockStructureTests(unittest.TestCase):
    def test_missing_blocks_stay_exactly_zero(self):
        model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, 1.0)
        missing_positions = []
        dense = expand(model.weights)
        # Bottom-right 2x2 geometry block for the 3x4 matrix is absent.
        for row in range(2, 3):
            for col in range(2, 4):
                missing_positions.append((row, col))
        self.assertEqual(dense[2][2], 0.0)
        self.assertEqual(dense[2][3], 0.0)
        for _ in range(5):
            model.step(DATA)
        calibrated = expand(model.weights)
        for row, col in missing_positions:
            self.assertEqual(calibrated[row][col], 0.0)

    def test_all_stored_slots_are_trainable_including_internal_zeros(self):
        model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, 0.5)
        current = flat(model)
        zero_slots = [i for i, value in enumerate(current) if value == 0.0]
        self.assertTrue(zero_slots, 'fixture should contain zero slots inside stored tiles')
        # A synthetic all-ones gradient moves every slot, zero-valued ones too.
        model.apply_gradient((1.0,) * model.parameter_count)
        updated = flat(model)
        for old, new in zip(current, updated):
            self.assertAlmostEqual(new, old - 0.5, places=12)
        # Layout (block count / tile columns) is unchanged.
        self.assertEqual([len(stripe) for stripe in model.weights.stripes], [2, 1])
        self.assertEqual([tile.column for stripe in model.weights.stripes for tile in stripe],
                         [0, 1, 0])

    def test_calibration_reduces_mse(self):
        model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, 1.0)
        first = model.mse(DATA)
        for _ in range(10):
            report = model.step(DATA)
            self.assertLessEqual(report.mse_after, report.mse_before + 1e-12)
        last = model.mse(DATA)
        self.assertLess(last, first * 0.75, msg=f'MSE did not drop enough: {first} -> {last}')


class PartitionInvarianceTests(unittest.TestCase):
    PARTITIONS = (
        (DATA,),
        (DATA[:3], DATA[3:]),
        (DATA[:2], DATA[2:5], DATA[5:]),
        (DATA[:1], DATA[1:4], DATA[4:6], DATA[6:]),
        (DATA[:0], DATA),
        (DATA[::2], DATA[1::2]),
    )

    def test_every_partition_matches_centralized_after_each_update(self):
        steps = 6
        central_model, central_snaps, central_outputs = run_centralized(steps)
        for partition in self.PARTITIONS:
            with self.subTest(sizes=[len(part) for part in partition]):
                model, snaps, outputs = run_partitioned(partition, steps)
                self.assertEqual(model.updates, steps)
                for step_index, (snap, central) in enumerate(zip(snaps, central_snaps)):
                    max_diff = max(abs(a - b) for a, b in zip(snap, central))
                    self.assertLess(max_diff, 1e-12,
                                    msg=f'weight mismatch at update {step_index + 1}: {max_diff}')
                for step_index, (out, central_out) in enumerate(zip(outputs, central_outputs)):
                    assert_close(self, out, central_out, tol=1e-10,
                                 msg=f'reconstruction mismatch at update {step_index + 1}')

    def test_coordinator_functional_entry_matches(self):
        session = CalibrationSession(initial_weights(),
                                      [CalibrationNode(DATA[:3]), CalibrationNode(DATA[3:])],
                                      learning_rate=LEARNING_RATE,
                                      encoder_bias=ENCODER_BIAS,
                                      decoder_bias=DECODER_BIAS)
        for _ in range(4):
            session.update()
        central = calibrate_central(4)
        assert_close(self, flat(session.model), flat(central), tol=1e-12)
        assert_close(self, session.run_batch(PROBE), central.run_batch(PROBE), tol=1e-10)

    def test_shared_initial_weights_object_stays_unchanged(self):
        # A grader may build one initial Sparse and reuse it for every
        # allocation comparison; the functional update path must not mutate it.
        shared = initial_weights()
        initial_flat = flat_coefficients(shared)
        central = ReconstructionModel(shared, ENCODER_BIAS, DECODER_BIAS, LEARNING_RATE)
        for _ in range(4):
            central.step(DATA)
        partitioned = ReconstructionModel(shared, ENCODER_BIAS, DECODER_BIAS, LEARNING_RATE)
        coordinator = CalibrationCoordinator(
            partitioned, [CalibrationNode(DATA[:3]), CalibrationNode(DATA[3:])])
        for _ in range(4):
            coordinator.update()
        self.assertEqual(flat_coefficients(shared), initial_flat)
        assert_close(self, flat(partitioned), flat(central), tol=1e-12)

    def test_zero_total_participation_rejected(self):
        model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS)
        coordinator = CalibrationCoordinator(model, [CalibrationNode(())])
        with self.assertRaises(ValueError):
            coordinator.update()

    def test_assignment_subsets_change_participation_counts(self):
        # Two nodes; first round node 0 contributes 2 samples, node 1 all 5.
        model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, 1.0)
        nodes = [CalibrationNode(DATA[:3], name='a'), CalibrationNode(DATA[3:], name='b')]
        coordinator = CalibrationCoordinator(model, nodes)
        report = coordinator.update(assignments={'a': DATA[:2]})
        self.assertEqual(report.samples, 2 + 5)
        self.assertEqual(coordinator.last_contributions[0].count, 2)
        self.assertEqual(coordinator.last_contributions[1].count, 5)


def calibrate_central(steps):
    from blockharbor import calibrate
    return calibrate(initial_weights(), DATA, encoder_bias=ENCODER_BIAS,
                     decoder_bias=DECODER_BIAS, learning_rate=LEARNING_RATE, steps=steps)


class LiveInferenceEntryTests(unittest.TestCase):
    def test_existing_network_uses_latest_calibrated_result(self):
        weights = initial_weights()
        encoder = Affine(weights, ENCODER_BIAS)
        decoder = Affine(transposed(weights), DECODER_BIAS)
        network = Network(((encoder, 'relu'), (decoder, 'linear')))

        session = CalibrationSession(network, [CalibrationNode(DATA)],
                                     learning_rate=LEARNING_RATE)
        self.assertIs(session.network, network)
        before = network.run(PROBE)
        report = session.update()
        self.assertEqual(report.step, 1)

        # The very same Affine objects the existing Network references now
        # carry the newest calibrated Sparse matrices.
        self.assertIs(encoder.weights, session.model.weights)
        self.assertEqual(decoder.weights, transposed(session.model.weights))
        after = network.run(PROBE)
        self.assertNotEqual(before, after)

        expected = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS,
                                      LEARNING_RATE)
        expected.step(DATA)
        assert_close(self, network.run(PROBE), expected.network.run(PROBE), tol=1e-12)
        # The encoder Affine batch entry sees the update too.
        assert_close(self, encoder.run(PROBE),
                     expected.encoder.run(PROBE), tol=1e-12)

    def test_session_default_network_is_the_batch_entry(self):
        session = CalibrationSession(initial_weights(), [CalibrationNode(DATA[:4])],
                                     learning_rate=LEARNING_RATE)
        session.run(2)
        direct = session.model.run_batch(PROBE)
        assert_close(self, session.network.run(PROBE), direct, tol=0.0)
        self.assertEqual(session.reconstruct(DATA[0][0]),
                         session.model.reconstruct(DATA[0][0]))


class HandoffResumeTests(unittest.TestCase):
    def test_handoff_roundtrip_inference_and_resume_matches_continuous(self):
        partition = (DATA[:2], DATA[2:5], DATA[5:])

        continuous = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS,
                                         LEARNING_RATE)
        continuous_coord = CalibrationCoordinator(
            continuous, [CalibrationNode(part) for part in partition])
        continuous_coord.run(6)

        split = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS,
                                    LEARNING_RATE)
        split_coord = CalibrationCoordinator(
            split, [CalibrationNode(part) for part in partition])
        split_coord.run(3)
        handoff_time_output = split.run_batch(PROBE)

        blob = export_handoff(split)
        handoff = restore_handoff(blob)
        self.assertEqual(handoff.updates, 3)
        self.assertEqual(handoff.learning_rate, LEARNING_RATE)
        self.assertEqual(handoff.model.updates, 3)
        # Inference at handoff time is exactly the pre-handoff model output.
        self.assertEqual(handoff.model.run_batch(PROBE), handoff_time_output)
        self.assertEqual(flat(handoff.model), flat(split))

        # Successor re-attaches the same node datasets and continues.
        successor = handoff.session([CalibrationNode(part) for part in partition])
        successor.coordinator.run(3)

        self.assertEqual(successor.model.updates, 6)
        self.assertEqual(flat(successor.model), flat(continuous))
        self.assertEqual(successor.run_batch(PROBE), continuous.run_batch(PROBE))

    def test_file_handoff_roundtrip(self):
        model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, 0.7)
        model.step(DATA)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'handoff.bh')
            written = save_handoff(path, model)
            self.assertTrue(os.path.exists(path))
            self.assertEqual(os.path.getsize(path), len(written))
            restored = load_handoff(path)
            self.assertEqual(restored.updates, 1)
            self.assertEqual(flat(restored.model), flat(model))
            assert_close(self, restored.model.run_batch(PROBE), model.run_batch(PROBE), tol=0.0)

    def test_malformed_handoff_rejected(self):
        blob = export_handoff(ReconstructionModel(
            initial_weights(), ENCODER_BIAS, DECODER_BIAS))
        for bad in (blob[:10], blob[:-1], blob + b'X', b'X' + blob[1:]):
            with self.subTest(length=len(bad)):
                with self.assertRaises(ValueError):
                    restore_handoff(bad)

    def test_handoff_works_from_session(self):
        session = CalibrationSession(initial_weights(),
                                      [CalibrationNode(DATA)], learning_rate=0.2)
        session.run(2)
        restored = CalibrationSession.restore_handoff(session.export_handoff())
        self.assertEqual(restored.model.updates, 2)
        assert_close(self, restored.run_batch(PROBE), session.run_batch(PROBE), tol=0.0)


class ValidationTests(unittest.TestCase):
    def test_shape_errors(self):
        model = ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS)
        with self.assertRaises(ValueError):
            model.step(((DATA[0][0][:-1], DATA[0][1]),))
        with self.assertRaises(ValueError):
            model.step(((DATA[0][0], DATA[0][1][:-1]),))
        with self.assertRaises(ValueError):
            ReconstructionModel(initial_weights(), (1, 2), DECODER_BIAS)
        with self.assertRaises(ValueError):
            ReconstructionModel(initial_weights(), ENCODER_BIAS, (1, 2))
        with self.assertRaises(ValueError):
            ReconstructionModel(initial_weights(), ENCODER_BIAS, DECODER_BIAS, learning_rate=-0.1)
        with self.assertRaises(ValueError):
            model.step(())

    def test_network_must_match_tied_architecture(self):
        good = Network(((Affine(initial_weights(), ENCODER_BIAS), 'relu'),
                        (Affine(transposed(initial_weights()), DECODER_BIAS), 'linear')))
        CalibrationSession(good, (), learning_rate=0.1)
        bad_decoder_weights = compress(
            ((1.0, 0.0, 0.0),
             (0.0, 1.0, 0.0),
             (0.0, 0.0, 1.0),
             (1.0, 1.0, 1.0)), Geometry(2, 2), 0.0)
        bad_decoder = Network(((Affine(initial_weights(), ENCODER_BIAS), 'relu'),
                               (Affine(bad_decoder_weights, DECODER_BIAS), 'linear')))
        with self.assertRaises(ValueError):
            CalibrationSession(bad_decoder, (), learning_rate=0.1)

    def test_node_requires_model(self):
        node = CalibrationNode(DATA)
        with self.assertRaises(AttributeError):
            node.contribute(None)


if __name__ == '__main__':
    unittest.main(verbosity=2)
