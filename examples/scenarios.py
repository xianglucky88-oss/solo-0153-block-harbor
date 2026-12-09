from blockharbor import Affine, Geometry, Network, choose_layout, compress as sparse, export, multiply, restore, transpose_multiply
from blockharbor.batch import multiply_batch
from blockharbor.calibration import (
    CalibrationCoordinator,
    CalibrationNode,
    CalibrationSession,
    ReconstructionModel,
    flat_coefficients,
)
from blockharbor.constraints import Limits
from blockharbor.expand import expand
from blockharbor.handoff import export_handoff, restore_handoff
from blockharbor.reference import dense_result
from blockharbor.report import describe
from blockharbor.transpose_index import transposed


def matrix():
    return ((2,0,0,0,1),(0,0,0,0,0.1),(0,0,0,0,3))


def compress():
    weights = sparse(matrix(),Geometry(2,2))
    assert expand(weights) == matrix() and describe(weights)['stored_blocks'] == 3
    return describe(weights)


def tails():
    weights = sparse(matrix(),Geometry(2,3))
    last = weights.stripes[-1][-1]
    assert last.values == (0,3) and expand(weights) == matrix()
    return {'width': len(last.values),'output': multiply(weights,(0,0,0,0,2))}


def matvec():
    x = (2,3,0,7,4)
    weights = sparse(matrix(),Geometry(2,2))
    assert multiply(weights,x) == dense_result(matrix(),x)
    try:
        multiply(weights,x[:-1])
    except ValueError:
        return multiply(weights,x)
    raise AssertionError('accepted incompatible input width')


def batch():
    weights = sparse(matrix(),Geometry(1,2))
    examples = ((1,0,0,0,0),(0,0,0,0,1),(-1,0,2,3,-1))
    actual = multiply_batch(weights,(x for x in examples))
    assert actual == tuple(dense_result(matrix(),x) for x in examples) and multiply_batch(weights,[]) == ()
    return actual


def transpose():
    weight = sparse(matrix(),Geometry(2,3))
    x = (2,0,4)
    assert expand(transposed(weight)) == tuple(zip(*matrix()))
    assert transposed(transposed(weight)) == weight
    result = transpose_multiply(weight,x)
    assert result == dense_result(tuple(zip(*matrix())),x)
    return result


def bias():
    layer = Affine(sparse(matrix(),Geometry(2,2)),(1,2,3))
    result = layer.run([(0,0,0,0,0),(1,0,0,0,1)])
    assert result == ((1,2,3),(4,2.1,6))
    return result


def planning():
    args = (matrix(),[(1,0,0,0,1)],(Geometry(1,1),Geometry(2,2)),(0,0.2))
    strict,strict_trials = choose_layout(*args,Limits(100,0.01))
    loose,loose_trials = choose_layout(*args,Limits(100,0.11))
    assert strict.error == 0 and strict.visits == 4 and loose.visits == 3
    assert len(strict_trials) == len(loose_trials) == 4 and len(export(loose.sparse)) == loose.bytes
    return {'strict': strict.ranking(), 'loose': loose.ranking()}


def reject():
    best,trials = choose_layout(matrix(),[(1,0,0,0,1)],(Geometry(1,1),),(0,0.2),Limits(1,0.01))
    assert best is None and len(trials) == 2
    return {'best': best, 'candidate_bytes': [trial.bytes for trial in trials]}


def artifact():
    weight = sparse(matrix(),Geometry(2,2))
    blob = export(weight)
    assert restore(blob) == weight and len(blob) == describe(weight)['artifact_bytes']
    for invalid in (blob[:10],blob[:-1],blob+b'X',b'X'+blob[1:]):
        try:
            restore(invalid)
        except ValueError:
            continue
        raise AssertionError('accepted malformed artifact')
    return {'size': len(blob),'malformed_rejected': 4}


def network():
    first = Affine(restore(export(sparse(matrix(),Geometry(2,2)))),(-3,0,1))
    second = Affine(sparse(((1,0,1),(-1,2,0)),Geometry(2,2)),(0,2))
    combined = Network(((first,'relu'),(second,'linear')))
    result = combined.run([(1,0,0,0,1),(0,0,0,0,0)])
    assert result == ((4,2.2),(1,2))
    return result


CALIBRATION_W = (
    (0.9, -0.7, 0.0, 0.4),
    (0.2, 0.8, -0.5, 0.0),
    (0.0, -0.3, 0.0, 0.0),
)
CALIBRATION_ENC_BIAS = (0.1, -0.05, 0.02)
CALIBRATION_DEC_BIAS = (0.05, -0.1, 0.0, 0.08)
CALIBRATION_PROBE = (
    (0.4, -0.2, 0.6, -0.1),
    (-0.8, 0.3, 0.0, 0.5),
    (0.0, 0.0, 0.0, 0.0),
)


def _calibration_weights():
    # Geometry(2,2): the bottom-right 2x2 block of the 3x4 matrix is all
    # zero and is dropped as a missing block; stored tiles keep internal
    # zero slots which remain trainable.
    return sparse(CALIBRATION_W, Geometry(2, 2))


def _calibration_data(count=8):
    state = 20261209

    def next_random():
        nonlocal state
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        return state / 0x7FFFFFFF

    samples = []
    for _ in range(count):
        target = tuple(round(next_random() * 2 - 1, 6) for _ in range(4))
        noisy = tuple(round(value + 0.15 * (next_random() * 2 - 1), 6)
                      for value in target)
        samples.append((noisy, target))
    return tuple(samples)


def _max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def calibrate():
    data = _calibration_data()
    probe = CALIBRATION_PROBE
    lr = 1.0
    updates = 8

    # Centralized reference trajectory.
    central = ReconstructionModel(_calibration_weights(),
                                  CALIBRATION_ENC_BIAS, CALIBRATION_DEC_BIAS, lr)
    mse_curve = [central.mse(data)]
    central_snapshots = []
    central_outputs = []
    for _ in range(updates):
        central.step(data)
        mse_curve.append(central.mse(data))
        central_snapshots.append(flat_coefficients(central.weights))
        central_outputs.append(central.run_batch(probe))

    # The same batch split across nodes in several uneven ways.
    partitions = {
        'all-1-node': (data,),
        '3+5': (data[:3], data[3:]),
        '2+3+3': (data[:2], data[2:5], data[5:]),
        '1+3+2+2': (data[:1], data[1:4], data[4:6], data[6:]),
        'empty+8': (data[:0], data),
        'even-alternating': (data[::2], data[1::2]),
    }
    partition_report = {}
    for label, partition in partitions.items():
        model = ReconstructionModel(_calibration_weights(),
                                    CALIBRATION_ENC_BIAS, CALIBRATION_DEC_BIAS, lr)
        nodes = [CalibrationNode(part, name=f'{label}-node-{i}')
                 for i, part in enumerate(partition)]
        coordinator = CalibrationCoordinator(model, nodes)
        worst_weight = 0.0
        worst_output = 0.0
        for step_index in range(updates):
            coordinator.update()
            worst_weight = max(worst_weight,
                               _max_abs_diff(flat_coefficients(model.weights),
                                             central_snapshots[step_index]))
            actual = model.run_batch(probe)
            expected = central_outputs[step_index]
            worst_output = max(worst_output,
                               _max_abs_diff([v for row in actual for v in row],
                                             [v for row in expected for v in row]))
        assert worst_weight < 1e-10, (label, worst_weight)
        assert worst_output < 1e-9, (label, worst_output)
        partition_report[label] = {
            'node_counts': [len(part) for part in partition],
            'max_weight_diff': worst_weight,
            'max_reconstruction_diff': worst_output,
        }

    # The existing multi-layer batch entry, built through the public API,
    # must evaluate the latest completed calibration result.
    live_weights = _calibration_weights()
    encoder = Affine(live_weights, CALIBRATION_ENC_BIAS)
    decoder = Affine(transposed(live_weights), CALIBRATION_DEC_BIAS)
    live_network = Network(((encoder, 'relu'), (decoder, 'linear')))
    live_session = CalibrationSession(
        live_network,
        [CalibrationNode(part) for part in partitions['2+3+3']],
        learning_rate=lr)
    for _ in range(updates):
        live_session.update()
    live_output = live_network.run(probe)
    assert encoder.weights is live_session.model.weights
    assert decoder.weights == transposed(live_session.model.weights)
    assert _max_abs_diff([v for row in live_output for v in row],
                         [v for row in central_outputs[-1] for v in row]) < 1e-9
    dense_after = expand(live_session.model.weights)
    assert dense_after[2][2] == 0.0 and dense_after[2][3] == 0.0

    # Handoff after three updates; the successor reloads, infers at the
    # handoff point and continues to six updates, matching a continuous run.
    handoff_partition = partitions['2+3+3']

    def fresh_coordinator():
        model = ReconstructionModel(_calibration_weights(),
                                    CALIBRATION_ENC_BIAS, CALIBRATION_DEC_BIAS, lr)
        return CalibrationCoordinator(
            model, [CalibrationNode(part) for part in handoff_partition])

    continuous = fresh_coordinator()
    continuous.run(6)
    split = fresh_coordinator()
    split.run(3)
    handoff_blob = export_handoff(split.model)
    handoff = restore_handoff(handoff_blob)
    assert handoff.updates == 3
    assert handoff.model.run_batch(probe) == split.model.run_batch(probe)
    successor = handoff.session([CalibrationNode(part) for part in handoff_partition])
    successor.coordinator.run(3)
    resume_diff = _max_abs_diff(flat_coefficients(successor.model.weights),
                                 flat_coefficients(continuous.model.weights))
    assert successor.model.updates == 6 and resume_diff == 0.0

    assert mse_curve[-1] < mse_curve[0] * 0.8
    return {
        'trainable_slots': central.parameter_count,
        'matrix_positions': central.weights.rows * central.weights.cols,
        'missing_blocks': 1,
        'samples': len(data),
        'updates_per_run': updates,
        'learning_rate': lr,
        'mse_initial': mse_curve[0],
        'mse_after_calibration': mse_curve[-1],
        'mse_curve': mse_curve,
        'partitions': partition_report,
        'live_batch_entry_follows_latest': True,
        'handoff_bytes': len(handoff_blob),
        'handoff_progress_updates': handoff.updates,
        'resume_weight_max_diff': resume_diff,
    }
