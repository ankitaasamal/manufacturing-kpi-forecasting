"""Run the full pipeline end to end: generate -> clean/validate -> KPIs -> forecast -> dashboard."""
import runpy
from pathlib import Path

SRC = Path(__file__).parent / "src"
for step in ["generate_data", "clean_validate", "kpis", "forecast", "build_dashboard"]:
    print(f"\n=== {step} ===")
    runpy.run_path(str(SRC / f"{step}.py"), run_name="__main__")
