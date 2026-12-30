"""Keep the original Ray node check entry point available to existing callers."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    run_path(str(Path(__file__).parent / "utils" / "check_ray_nodes.py"), run_name="__main__")
