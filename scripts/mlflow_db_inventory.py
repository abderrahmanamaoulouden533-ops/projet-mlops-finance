# scripts/mlflow_db_inventory.py
"""Inventaire LECTURE SEULE du backend sqlite mlflow.db."""
import sqlite3
from pathlib import Path

DB = Path("mlflow.db")
if not DB.exists():
    raise SystemExit("mlflow.db introuvable")

conn = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
cur = conn.cursor()

cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
print("Tables:", sorted(r[0] for r in cur.fetchall()))

cur.execute("SELECT experiment_id, name, lifecycle_stage FROM experiments ORDER BY experiment_id")
exps = cur.fetchall()
print(f"\nExperiments ({len(exps)}) :")
for e in exps:
    print(f"  id={str(e[0]):>3s}  stage={str(e[2]):<10s}  name={e[1]}")

total_runs = 0
total_finished = 0
for exp_id, name, _ in exps:
    cur.execute("SELECT COUNT(*) FROM runs WHERE experiment_id = ?", (exp_id,))
    n = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM runs WHERE experiment_id = ? AND status = 'FINISHED'", (exp_id,))
    nf = cur.fetchone()[0]
    total_runs += n
    total_finished += nf
    print(f"  exp={name:<40s}  runs={n:>4d}  finished={nf:>4d}")

print(f"\nTOTAL runs={total_runs}  FINISHED={total_finished}")

cur.execute("SELECT DISTINCT key FROM metrics ORDER BY key")
print("\nMétriques disponibles :", [r[0] for r in cur.fetchall()])

cur.execute("""
    SELECT r.run_uuid, e.name, COUNT(m.key) as n_metrics
    FROM runs r
    JOIN experiments e ON r.experiment_id = e.experiment_id
    LEFT JOIN metrics m ON r.run_uuid = m.run_uuid
    WHERE r.status = 'FINISHED'
    GROUP BY r.run_uuid
    ORDER BY r.start_time DESC
    LIMIT 15
""")
print("\n15 derniers runs FINISHED (run_uuid, exp, #metrics) :")
for row in cur.fetchall():
    print(f"  {row[0][:8]}  {row[1]:<30s}  {row[2]}")

cur.execute("""
    SELECT m.value FROM metrics m
    WHERE m.key IN ('rmse', 'val_rmse', 'test_rmse', 'best_rmse')
    ORDER BY m.value ASC LIMIT 10
""")
print("\n10 plus petits 'rmse' loggés :", [round(v[0], 4) for v in cur.fetchall()])

conn.close()