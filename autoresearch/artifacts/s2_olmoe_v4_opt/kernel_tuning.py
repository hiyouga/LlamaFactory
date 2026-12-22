"""Select launch geometries once on the training GPU, during the first warmup step."""

from statistics import median

import torch


_plans = {}
_tuning = False


def set_tuning(active):
    global _tuning
    _tuning = active


def run(key, configs, launch, *, overwrite=True, verify_output=None):
    """Only repeat full overwrites or private scratch. Always run the winner last."""
    plan = _plans.get(key)
    if plan is None:
        plan = configs[0]
        if _tuning and overwrite:
            plan = select(configs, launch)
            if verify_output is not None and plan != configs[0]:
                # Compare the fastest variant to the original on this pack.
                # Only the current stream has to finish, even with NCCL active.
                launch(*configs[0])
                outputs = verify_output if isinstance(verify_output, tuple) else (verify_output,)
                reference = [out.clone() for out in outputs]
                launch(*plan)
                if any(not torch.equal(ref, out) for ref, out in zip(reference, outputs)):
                    plan = configs[0]
                    # Also restore any dependent outputs, e.g. tiled norm
                    # partials whose grouping may vary between plans.
                    launch(*plan)
                _plans[key] = plan
                return
            _plans[key] = plan
    launch(*plan)


def measure(configs, launch):
    # Compile before measuring. Interleave trials so clocks and the state of
    # the L2 cache aren't systematically different for the first candidate.
    for config in configs:
        launch(*config)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(1 + 9 * len(configs))]
    # Record once to initialize the CUDA events outside the measured interval.
    for event in events:
        event.record()
    events[0].record()
    for i, event in enumerate(events[1:]):
        launch(*configs[i % len(configs)])
        event.record()
    # Other streams may have outstanding receives for a *later* pipeline
    # boundary. Wait for this stream only, never for the entire device.
    events[-1].synchronize()
    times = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    return [median(times[i::len(configs)]) for i in range(len(configs))]


def select(configs, launch):
    costs = measure(configs, launch)
    winner = min(range(len(costs)), key=costs.__getitem__)
    return configs[winner] if costs[winner] < 0.99 * costs[0] else configs[0]
