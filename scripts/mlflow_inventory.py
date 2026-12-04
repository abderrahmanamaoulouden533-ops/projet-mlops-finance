# scripts/mlflow_inventory.py
"""Inventaire LECTURE SEULE des mlruns/ sans passer par l'API MLflow.
Objectif : voir combien d'experiences valides, combien de runs reels,
et identifier les dossiers corrompus (meta.yaml manquant).
"""
from pathlib import Path
import yaml

ROOT = Path("mlruns")
if not ROOT.exists():
    raise SystemExit("mlruns/ introuvable")

total_runs = 0
experiments_ok = []
experiments_ko = []

for exp_dir in sorted(ROOT.iterdir()):
    if not exp_dir.is_dir():
        continue
    if exp_dir.name in {".trash"}:
        continue
    meta = exp_dir / "meta.yaml"
    runs = [d for d in exp_dir.iterdir() if d.is_dir() and (d / "meta.yaml").exists()]

    if not meta.exists():
        experiments_ko.append((exp_dir.name, len(runs)))
        continue

    with open(meta, "r", encoding="utf-8") as f:
        m = yaml.safe_load(f) or {}
    name = m.get("name", "?")
    experiments_ok.append((exp_dir.name, name, len(runs)))
    total_runs += len(runs)

print("=== Experiments valides ===")
for eid, name, n in experiments_ok:
    print(f"  id={eid:8s}  runs={n:4d}  name={name}")
print(f"\nTotal experiments valides : {len(experiments_ok)}")
print(f"Total runs valides        : {total_runs}")

if experiments_ko:
    print("\n=== Dossiers corrompus (meta.yaml manquant) ===")
    for eid, n in experiments_ko:
        print(f"  id={eid:8s}  run_dirs_orphelins={n}")

print("\n=== Runs avec metrics ===")
n_with_rmse = 0
n_with_any = 0
for exp_dir in sorted(ROOT.iterdir()):
    if not exp_dir.is_dir():
        continue
    for run_dir in sorted(exp_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        metrics_dir = run_dir / "metrics"
        if not metrics_dir.exists():
            continue
        metric_files = [f.name for f in metrics_dir.iterdir() if f.is_file()]
        if metric_files:
            n_with_any += 1
            if any(k.lower() in ("rmse", "test_rmse", "val_rmse", "best_rmse") for k in metric_files):
                n_with_rmse += 1
print(f"runs avec au moins une métrique : {n_with_any}")
print(f"runs avec une métrique 'rmse'   : {n_with_rmse}")