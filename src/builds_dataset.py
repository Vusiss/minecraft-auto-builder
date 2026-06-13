from __future__ import annotations

import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional

import pandas as pd


DATASET_URL = (
    "https://huggingface.co/datasets/mattismegevand/minecraft_builds"
    "/resolve/main/minecraft_structures.parquet"
)

DEFAULT_CACHE_DIR = Path(__file__).parent / ".cache"
DEFAULT_CACHE_FILE = DEFAULT_CACHE_DIR / "minecraft_structures.parquet"


class MinecraftBuilds:
    def __init__(
        self,
        cache_path: str | Path | None = None,
        auto_download: bool = True,
    ):
        self.cache_path = Path(cache_path) if cache_path else DEFAULT_CACHE_FILE
        self.auto_download = auto_download
        self._df: Optional[pd.DataFrame] = None

    def list_structures(self) -> list[str]:
        return sorted(self._data["structure"].unique().tolist())

    def search_structures(self, query: str, limit: int = 20) -> list[str]:
        q = query.lower()
        return [s for s in self.list_structures() if q in s.lower()][:limit]

    def get_block_counts(self, structure: str) -> pd.DataFrame:
        df = self._get_structure_df(structure)
        counts = df["mat"].value_counts().reset_index()
        counts.columns = ["mat", "count"]
        return counts

    def get_flat_world_table(self, structure: str, base_y: int = -61) -> pd.DataFrame:
        df = self._get_structure_df(structure).copy()
        df["y"] = df["y"] + (base_y - int(df["y"].min()))
        df["x"] = df["x"] - int(df["x"].min())
        df["z"] = df["z"] - int(df["z"].min())
        return (
            df[["x", "y", "z", "mat"]]
            .sort_values(["y", "x", "z"])
            .reset_index(drop=True)
        )

    def get_dimensions(self, structure: str) -> dict:
        df = self._get_structure_df(structure)
        return {
            "x_size": int(df["x"].max() - df["x"].min() + 1),
            "y_size": int(df["y"].max() - df["y"].min() + 1),
            "z_size": int(df["z"].max() - df["z"].min() + 1),
            "total_blocks": len(df),
        }

    def download(self, force: bool = False) -> Path:
        if self.cache_path.exists() and not force:
            return self.cache_path

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset from {DATASET_URL}")
        try:
            req = urllib.request.Request(
                DATASET_URL, headers={"User-Agent": "minecraft-auto-builder/1.0"}
            )
            with urllib.request.urlopen(req) as response:
                with open(self.cache_path, "wb") as f:
                    while chunk := response.read(1024 * 256):
                        f.write(chunk)
        except urllib.error.URLError as e:
            raise ConnectionError(f"Failed to download dataset: {e}") from e
        return self.cache_path

    def load(self) -> pd.DataFrame:
        if not self.cache_path.exists():
            if self.auto_download:
                self.download()
            else:
                raise FileNotFoundError(
                    f"File not found: {self.cache_path}\n"
                    f"Call db.download() or use auto_download=True."
                )
        df = pd.read_parquet(self.cache_path, engine="pyarrow")
        print(f"Loaded {len(df):,} blocks, {df['structure'].nunique():,} structures.")
        return df

    @property
    def _data(self) -> pd.DataFrame:
        if self._df is None:
            self._df = self.load()
        return self._df

    def _get_structure_df(self, structure: str) -> pd.DataFrame:
        df = self._data[self._data["structure"] == structure]
        if df.empty:
            similar = self.search_structures(structure.split("-")[0], limit=5)
            hint = f"\nSimilar names: {similar}" if similar else ""
            raise ValueError(f"Structure not found: {structure!r}{hint}")
        return df
