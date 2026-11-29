"""Count persistent arrays by identity, without traversing shared model graphs."""
import numpy as np


def structure_breakdown(job):
    seen = set()
    def measure(value):
        if value is None or id(value) in seen:
            return [0, 0]
        seen.add(id(value))
        if isinstance(value, np.ndarray) or type(value).__module__.split('.')[0] == 'cupy':
            return [int(value.nbytes), 0] if isinstance(value, np.ndarray) else [0, int(value.nbytes)]
        if isinstance(value, dict):
            children = value.values()
        elif isinstance(value, (list, tuple)):
            children = value
        elif hasattr(value, 'array'):
            children = [value.array]
        else:
            return [0, 0]
        total = [0, 0]
        for child in children:
            a, b = measure(child)
            total[0] += a
            total[1] += b
        return total
    ms = job.ms_model
    groups = [
        ('mps_resident', [list(m) for m in job.latest_mps.msmps if m is not None]),
        ('environments', [e._virtual_disk for e in (ms._environ_cache or {}).get('envs', []) if e is not None]),
        ('active_mpo', [list(m) for m in ms._active_pair_mpos]),
        ('batching_templates', [ms._site_group_templates, ms._qr_qn_plan_cache]),
    ]
    result = {}
    for label, objects in groups:
        host, device = measure(objects)
        result[label] = dict(host_bytes=host, device_bytes=device)
    result['known_arrays_total'] = {k: sum(x[k] for x in result.values())
                                    for k in ['host_bytes', 'device_bytes']}
    return result
