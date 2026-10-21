# Dashboard

This is an inference-only showcase for the multi-slice NTN Digital Twin. It
does not train a model or commit generated results.

From the repository root:

```powershell
python -m pip install -r requirements.txt
streamlit run frontend/app.py
```

The dashboard can run the queue-aware Digital-Twin reference, equal split, and
static load-proportional policies immediately. To display a trained
multi-slice DT-DDPG policy, first generate a checkpoint locally, for example:

```powershell
python scripts/run_multislice_experiments.py `
  --methods B `
  --seeds 0 `
  --episodes 300 `
  --output-dir results/dashboard_checkpoint
```

Then select the generated `results/dashboard_checkpoint/checkpoints/B_seed0.pt`
file in the sidebar. The `results/` directory is intentionally ignored by Git.
