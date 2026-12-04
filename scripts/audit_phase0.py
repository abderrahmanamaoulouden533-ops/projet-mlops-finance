# scripts/audit_phase0.py
"""
Audit Phase 0 — LECTURE SEULE.
Aucune modification de data/, params.yaml, dvc.yaml, ni src/.
Génère un rapport texte à coller pour diagnostic.

Corrections appliquées :
- stdout/stderr forcés en UTF-8 (évite UnicodeEncodeError sur BOM/cp1252)
- lecture des configs en utf-8-sig (retire le BOM s'il existe)
- lecture des CSV en utf-8-sig avec errors=replace (robuste)
"""
from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

# --- Forçage UTF-8 pour stdout/stderr (PEP 540) ---
if hasattr(sys.stdout, "buffer") and (sys.stdout.encoding or "").lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]


def section(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


def read_text_safe(p: Path, limit: int | None = None) -> str:
    """Lit un fichier texte en utf-8-sig, tolère les octets invalides."""
    txt = p.read_text(encoding="utf-8-sig", errors="replace")
    return txt[:limit] if limit is not None else txt


# 1. Fichiers suivis par git
section("1. Fichiers du dépôt (git ls-files)")
try:
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True, encoding="utf-8", errors="replace")
    files = sorted(out.splitlines())
    for f in files:
        print(f)
    print(f"\nTotal: {len(files)} fichiers")
except Exception as e:
    print("git indisponible:", e)

# 2. Configs courtes
for name in ["params.yaml", "dvc.yaml", "requirements.txt"]:
    p = ROOT / name
    section(f"2. {name}")
    if p.exists():
        print(read_text_safe(p, limit=4000))
    else:
        print(f"(absent: {name})")

# 3. Datasets
section("3. Datasets (data/)")
data_dir = ROOT / "data"
cands = sorted(list(data_dir.rglob("*.parquet")) + list(data_dir.rglob("*.csv"))) if data_dir.exists() else []
datasets: dict[Path, pd.DataFrame] = {}
if not cands:
    print("Aucun fichier .parquet/.csv dans data/")
for c in cands:
    try:
        if c.suffix == ".parquet":
            df = pd.read_parquet(c)
        else:
            df = pd.read_csv(c, encoding="utf-8-sig", encoding_errors="replace")
    except Exception as e:
        print(f"[skip] {c}: {e}")
        continue
    datasets[c] = df
    print(f"\n--- {c.relative_to(ROOT)} ---")
    print(f"shape={df.shape}")
    cols = list(df.columns)
    print(f"colonnes ({len(cols)}): {cols[:30]}{'...' if len(cols) > 30 else ''}")
    dcol = next((k for k in df.columns if k.lower() in ("date", "datetime", "timestamp", "index")), None)
    if dcol is not None:
        print(f"plage dates: {df[dcol].min()} -> {df[dcol].max()}")
        print(f"dates dupliquées: {df[dcol].duplicated().sum()}")
    if "target" in df.columns:
        t = pd.to_numeric(df["target"], errors="coerce").dropna()
        print(
            f"target: n={len(t)} mean={t.mean():.6f} std={t.std():.6f} "
            f"min={t.min():.6f} max={t.max():.6f}"
        )
        print(f"target.head(5): {t.head(5).round(6).tolist()}")
        print(f"target.tail(5): {t.tail(5).round(6).tolist()}")

# 4. Où et comment la cible est calculée
section("4. Occurrences 'target' / leak patterns dans src/")
patterns = [
    r"target\s*=",
    r"shift\(\s*-",
    r"\.rolling\(",
    r"train_test_split",
    r"TimeSeriesSplit",
]
for pat in patterns:
    try:
        out = subprocess.check_output(
            ["git", "grep", "-n", "-E", pat, "--", "src/"],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
        )
        print(f"\n>>> pattern '{pat}' :")
        print(out[:4000] if out.strip() else "(aucune occurrence)")
    except subprocess.CalledProcessError:
        print(f"\n>>> pattern '{pat}' : (aucune occurrence)")
    except Exception as e:
        print(f"\n>>> pattern '{pat}' : erreur {e}")

# 5. Corrélations target vs features
section("5. Corrélations |corr(target, feature)|")
for c, df in datasets.items():
    if "target" not in df.columns:
        continue
    t = pd.to_numeric(df["target"], errors="coerce")
    num = df.select_dtypes("number").drop(columns=["target"], errors="ignore")
    if num.empty:
        continue
    corr = num.corrwith(t).abs().sort_values(ascending=False).head(15)
    print(f"\n--- {c.relative_to(ROOT)} ---")
    for k, v in corr.items():
        flag = "   <-- SUSPECT (>0.99)" if v > 0.99 else ""
        print(f"{k:45s} {v:.4f}{flag}")

# 6. Couverture du sentiment
section("6. Couverture sentiment (GDELT / FinBERT)")
found_sent = False
for c, df in datasets.items():
    scols = [k for k in df.columns if any(x in k.lower() for x in ("sent", "finbert", "gdelt"))]
    if not scols:
        continue
    found_sent = True
    print(f"\n--- {c.relative_to(ROOT)} ---")
    for col in scols:
        s = df[col]
        print(
            f"{col}: nulls={s.isna().sum()}/{len(df)} "
            f"unique={s.nunique(dropna=True)} "
            f"top3={s.value_counts(dropna=True).head(3).to_dict()}"
        )
if not found_sent:
    print("(aucune colonne sentiment trouvée dans les datasets)")

# 7. Secrets dans l'historique Git
section("7. Recherche de secrets dans l'historique Git")
for pat in ["FRED_API_KEY", "API_KEY", "TELEGRAM", "SECRET", "hf_", "sk-"]:
    try:
        out = subprocess.check_output(
            ["git", "log", "-p", "--all", "-S", pat, "--", "."],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        if out.strip():
            print(f"[!] '{pat}' apparaît dans l'historique ({len(out)} chars)")
    except subprocess.CalledProcessError:
        pass
    except Exception:
        pass
print("(fin) — vérifier manuellement .env.example et README")

# 8. MLflow
section("8. MLflow")
try:
    import mlflow
    from mlflow.tracking import MlflowClient

    if (ROOT / "mlruns").is_dir():
        uri = f"file:{(ROOT / 'mlruns').as_posix()}"
    elif (ROOT / "mlflow.db").exists():
        uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    else:
        uri = "file:./mlruns"
    mlflow.set_tracking_uri(uri)
    print(f"tracking_uri = {uri}")
    client = MlflowClient()
    exps = client.search_experiments()
    for e in exps:
        runs = client.search_runs([e.experiment_id], max_results=500)
        print(f"\nexp='{e.name}' id={e.experiment_id} runs={len(runs)}")
        for r in runs[:5]:
            print(
                f"  run={r.info.run_id[:8]} status={r.info.status} "
                f"metrics={list(r.data.metrics)[:6]} "
                f"tags={list(r.data.tags)[:4]}"
            )
except Exception as e:
    print("MLflow indisponible:", e)

print("\n=== FIN AUDIT ===")