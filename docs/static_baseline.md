# Static Slice-Aware Allocation Baseline

The static baseline is the simplest valid resource-allocation method. It does
not learn and does not adapt to current traffic or queues. It always reserves:

| Slice | Bandwidth share | Power share |
|---|---:|---:|
| eMBB | 40% | 40% |
| URLLC | 40% | 40% |
| mMTC | 20% | 20% |

URLLC receives the same share as eMBB despite fewer users because it has the
strictest deadline. These values are a transparent initial baseline, not a
claim of optimality.

Run one reproducible 100-step baseline episode from the repository root:

```bash
python scripts/run_static_baseline.py
```

The script prints generated and delivered packet counts for each slice. Future
experiments will run this same policy on the exact traffic traces used by the
Digital-Twin and DDPG policies.
