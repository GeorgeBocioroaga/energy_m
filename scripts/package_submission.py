"""Copy the three email deliverables into ``submission_email_ready/`` under reviewer-friendly names.

    uv run python scripts/package_submission.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_email_ready"
FILES = {
    "notebooks/Standalone_Submission_Notebook.ipynb": "DE_LU_Energy_Forecasting.ipynb",
    "deliverables/Executive_Presentation_Energy_AI_Trading.pptx": "DE_LU_Energy_Forecasting_Presentation.pptx",
    "deliverables/Interactive_Energy_Trading_Gemini_Simulator.html": "Energy_Trading_Desk_Simulator.html",
}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for stale in OUT.iterdir():   # the folder holds exactly the three attachments
        if stale.is_file() and stale.name not in FILES.values():
            stale.unlink()
    for src, name in FILES.items():
        shutil.copy2(ROOT / src, OUT / name)
        print(f"{name:45s} {(OUT / name).stat().st_size / 1e6:5.2f} MB  <- {src}")


if __name__ == "__main__":
    main()
