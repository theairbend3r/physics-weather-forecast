"""
For each staged marimo notebook, copy __marimo__/<name>.ipynb to reports/ dir,
optionally removing code so only outputs (plots, tables, text) and markdown remain.
Fails the commit if a snapshot is missing.
"""

import json
import subprocess
import sys
from pathlib import Path

STRIP_CODE = True
REPORTS_DIR = (
    Path(__file__).resolve().parents[1] / "reports"
)  # <repo>/reports, wherever you run it from


def strip_code(nb: dict) -> dict:
    cells = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            cells.append(cell)
            continue
        if not cell.get("outputs"):
            continue
        cell["source"] = []
        cell["execution_count"] = None
        cells.append(cell)
    nb["cells"] = cells
    return nb


def main(paths: list[str]) -> int:
    missing = []
    for nb_path in map(Path, paths):
        snapshot = nb_path.parent / "__marimo__" / nb_path.with_suffix(".ipynb").name
        if not snapshot.exists():
            missing.append(f"  {nb_path}  (expected {snapshot})")
            continue

        if snapshot.stat().st_mtime < nb_path.stat().st_mtime:
            print(
                f"warning: snapshot older than notebook, outputs may be stale: {snapshot}"
            )

        nb = json.loads(snapshot.read_text(encoding="utf-8"))
        if STRIP_CODE:
            nb = strip_code(nb)

        dest = REPORTS_DIR / nb_path.with_suffix(".ipynb").name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        subprocess.run(["git", "add", str(dest)], check=True)
        print(f"wrote {dest}" + (" (code removed)" if STRIP_CODE else ""))

    if missing:
        print("error: no ipynb snapshot found for:\n" + "\n".join(missing))
        print(
            "enable it in marimo: notebook settings (gear icon) -> Exporting outputs -> ipynb, then save."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
