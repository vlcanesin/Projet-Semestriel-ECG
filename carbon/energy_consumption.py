import wandb
import pandas as pd
import numpy as np
import re
from collections import defaultdict
from pathlib import Path

######################################
# CONFIGURATION
######################################

ENTITY = "ecg-xai"
CSV_PATH = Path("energy_audit.csv")

######################################
# REGEX PATTERNS (robust across machines)
######################################

PATTERNS = {
    "gpu_power_watts": r"^system\.gpu\.\d+\.powerWatts$",
    "gpu_power_percent": r"^system\.gpu\.\d+\.powerPercent$",
    "cpu_util": r"^system\.cpu$",
    "mem_util": r"^system\.memory_percent$",
}

######################################
# HELPERS
######################################

def find_columns(columns, pattern):
    regex = re.compile(pattern)
    return [c for c in columns if regex.match(c)]


def integrate_power(timestamps, power_watts):
    """
    Integrate power (W) over time to kWh.
    """
    if len(timestamps) < 2:
        return np.nan

    energy_ws = np.trapezoid(power_watts, timestamps)
    return energy_ws / 3.6e6


######################################
# MAIN
######################################

if __name__ == "__main__":

    api = wandb.Api()
    projects = api.projects(entity=ENTITY)

    # Prepare CSV with header if it does not exist
    if not CSV_PATH.exists():
        pd.DataFrame(columns=[
            "entity",
            "project",
            "run_id",
            "run_name",
            "gpu_energy_kwh",
            "cpu_util_mean",
            "memory_util_mean",
            "runtime_s",
            "has_gpu_power",
            "has_cpu_util",
            "has_memory_util",
        ]).to_csv(CSV_PATH, index=False)

    total_energy = defaultdict(float)
    total_runtime_s = 0.0

    for project in projects:
        print(f"\n📁 Project: {project.name}")
        runs = api.runs(f"{ENTITY}/{project.name}")

        for run in runs:
            print(f"  ▶ Run: {run.name}")

            history = run.history(stream="system", pandas=True)

            if history.empty or "_timestamp" not in history.columns:
                print("    ⚠ No system history")
                row = {
                    "entity": ENTITY,
                    "project": project.name,
                    "run_id": run.id,
                    "run_name": run.name,
                    "gpu_energy_kwh": np.nan,
                    "cpu_util_mean": np.nan,
                    "memory_util_mean": np.nan,
                    "runtime_s": run.summary.get("_runtime", np.nan),
                    "has_gpu_power": False,
                    "has_cpu_util": False,
                    "has_memory_util": False,
                }
                pd.DataFrame([row]).to_csv(CSV_PATH, mode="a", header=False, index=False)
                continue

            cols = history.columns

            gpu_power_cols = find_columns(cols, PATTERNS["gpu_power_watts"])
            cpu_cols = find_columns(cols, PATTERNS["cpu_util"])
            mem_cols = find_columns(cols, PATTERNS["mem_util"])

            # ---------- GPU energy ----------
            if gpu_power_cols:
                gpu_power = history[gpu_power_cols].sum(axis=1)
                gpu_energy_kwh = integrate_power(
                    history["_timestamp"].values,
                    gpu_power.values
                )
                total_energy["gpu"] += np.nan_to_num(gpu_energy_kwh)
                has_gpu = True
            else:
                gpu_energy_kwh = np.nan
                has_gpu = False

            # ---------- CPU & memory (utilization only) ----------
            cpu_util_mean = history[cpu_cols].mean().iloc[0] if cpu_cols else np.nan
            mem_util_mean = history[mem_cols].mean().iloc[0] if mem_cols else np.nan

            # ---------- Runtime ----------
            runtime_s = run.summary.get("_runtime", np.nan)

            if np.isnan(runtime_s) and "_timestamp" in history.columns and len(history) > 1:
                runtime_s = history["_timestamp"].iloc[-1] - history["_timestamp"].iloc[0]

            total_runtime_s += np.nan_to_num(runtime_s)

            row = {
                "entity": ENTITY,
                "project": project.name,
                "run_id": run.id,
                "run_name": run.name,
                "gpu_energy_kwh": gpu_energy_kwh,
                "cpu_util_mean": cpu_util_mean,
                "memory_util_mean": mem_util_mean,
                "runtime_s": runtime_s,
                "has_gpu_power": has_gpu,
                "has_cpu_util": bool(cpu_cols),
                "has_memory_util": bool(mem_cols),
            }

            # ---------- Immediate CSV logging ----------
            pd.DataFrame([row]).to_csv(
                CSV_PATH,
                mode="a",
                header=False,
                index=False
            )

            print(
                f"    ✓ GPU energy: {gpu_energy_kwh if has_gpu else 'NaN'} kWh | "
                f"CPU util: {cpu_util_mean if cpu_cols else 'NaN'} | "
                f"MEM util: {mem_util_mean if mem_cols else 'NaN'}"
            )

    ######################################
    # FINAL SUMMARY
    ######################################

    summary = pd.DataFrame(
        [{"device": k, "energy_kwh": round(v, 3)} for k, v in total_energy.items()]
    )

    print("\n============================")
    print("===== TOTAL GPU ENERGY =====")
    print("============================")
    print(summary)

    print("\n==============================")
    print("===== TOTAL RUNTIME =====")
    print("==============================")
    print(f"Total runtime: {total_runtime_s:.1f} s")

    print("\nCSV written to:", CSV_PATH.resolve())
