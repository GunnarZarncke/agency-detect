"""Small binary processes. Only bits, in temporal order, enter blind discovery."""
import numpy as np

PROCESSES = ("random", "scanner", "recorder", "lookup", "passive", "fixed",
             "adaptive", "informed", "delayed")


def bits(values, width):
    return ((values[..., None] >> np.arange(width)) & 1).astype(np.int8)


def tables(family):
    if family == "xor":
        return np.arange(8)[:, None] ^ np.arange(8)
    if family == "affine":
        a, b, c = np.indices((4, 4, 4)).reshape(3, -1)
        return np.column_stack((c, a ^ c, b ^ c, a ^ b ^ c))
    raise ValueError(family)


def trace(family, process, seed, visible=False, repeats=12):
    if process not in PROCESSES:
        raise ValueError(process)
    rng = np.random.default_rng(seed)
    functions = tables(family)
    size = functions.shape[1]
    width = (size - 1).bit_length()
    length = 12
    rules = np.concatenate([rng.permutation(len(functions)) for _ in range(repeats)])
    n = len(rules)
    rows = np.arange(n)
    environment = functions[rules]
    schedule = rng.random((n, size)).argsort(axis=1)
    inputs = rng.integers(size, size=(n, length))
    probes = 1 if family == "xor" else 3
    # An external source supplies the passive learner's inputs. The fixed
    # learner emits a locally preselected sequence with the same distribution.
    if process == "passive":
        inputs[:, :probes] = schedule[:, :probes]
    guesses = rng.integers(size, size=inputs.shape)
    answers = np.empty_like(guesses)
    memory = rng.integers(size, size=(n, size))
    known = np.zeros_like(memory, dtype=bool)
    history = []
    for t in range(length):
        if t < probes and process not in ("random", "passive"):
            inputs[:, t] = schedule[:, t]
        if process == "adaptive" and 0 < t < probes:
            # Select an unqueried input using only the preceding response.
            options = np.where(~known)[1].reshape(n, size-t)
            inputs[:, t] = options[rows, answers[:, t-1] % (size-t)]
        x = inputs[:, t]
        history.append(memory.copy())
        if process == "informed" or (process == "delayed" and t >= probes):
            guesses[:, t] = environment[rows, x]
        elif process in ("fixed", "passive", "adaptive") and t >= probes:
            if family == "xor":
                first = inputs[:, 0]
                guesses[:, t] = memory[rows, first] ^ first ^ x
            else:
                # Any three corners of this affine square determine the fourth.
                missing = np.bitwise_xor.reduce(memory * known, axis=1)
                guesses[:, t] = np.where(known[rows, x], memory[rows, x], missing)
        elif process == "lookup":
            guesses[:, t] = np.where(known[rows, x], memory[rows, x], guesses[:, t])
        answers[:, t] = environment[rows, x]
        if process not in ("random", "scanner"):
            memory[rows, x] = answers[:, t]
        known[rows, x] = True

    # Response arrives one tick after the prediction, across boundaries too.
    delayed = np.roll(answers.ravel(), 1)
    delayed[0] = 0
    external = [bits(inputs.ravel(), width), bits(delayed, width),
                rng.integers(2, size=(n*length, 2))]
    if visible:
        external.append(bits(rules.repeat(length), (len(functions)-1).bit_length()))
    boundary = sum(a.shape[1] for a in external)
    data = np.column_stack(external + [bits(guesses.ravel(), width),
                           bits(np.stack(history, axis=1).ravel(), width).reshape(n*length, -1),
                           rng.integers(2, size=(n*length, 2))])
    order = rng.permutation(data.shape[1])
    ids = np.argsort(order)
    offset = int(rng.integers(length))
    meta = dict(inputs=ids[:width].tolist(), response=ids[width:2*width].tolist(),
                prediction=ids[boundary:boundary+width].tolist(),
                external=ids[:boundary].tolist(), period=length, start=(-offset) % length)
    return data[offset:, order].astype(np.int8), meta
