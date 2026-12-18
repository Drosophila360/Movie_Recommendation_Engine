"""Repository-relative paths and safe tabular artifact I/O."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT


def read_csv(name: str, **kwargs) -> pd.DataFrame:
    """Read a repository artifact by filename."""
    return pd.read_csv(DATA_DIR / name, **kwargs)


def write_csv(frame: pd.DataFrame, name: str, *, overwrite: bool = False, **kwargs) -> Path:
    """Write a CSV, refusing to replace an existing artifact by default."""
    path = DATA_DIR / name
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing artifact: {path}")
    frame.to_csv(path, index=False, **kwargs)
    return path
