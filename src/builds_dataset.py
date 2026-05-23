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
        matches = [s for s in self.list_structures() if q in s.lower()]
        return matches[:limit]

    def get_block_list(self, structure: str) -> list[str]:
        df = self._get_structure_df(structure)
        return sorted(df["mat"].unique().tolist())

    def get_structure_table(self, structure: str) -> pd.DataFrame:
        df = self._get_structure_df(structure)
        return (
            df[["x", "y", "z", "mat"]]
            .sort_values(["y", "x", "z"])
            .reset_index(drop=True)
        )

    def get_block_counts(self, structure: str) -> pd.DataFrame:
        df = self._get_structure_df(structure)
        counts = df["mat"].value_counts().reset_index()
        counts.columns = ["mat", "count"]
        return counts

    def get_flat_world_table(
        self,
        structure: str,
        base_y: int = -61,
    ) -> pd.DataFrame:
        df = self._get_structure_df(structure).copy()

        y_offset = base_y - int(df["y"].min())
        x_offset = -int(df["x"].min())
        z_offset = -int(df["z"].min())

        df["y"] = df["y"] + y_offset
        df["x"] = df["x"] + x_offset
        df["z"] = df["z"] + z_offset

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
            print(f"File already exists: {self.cache_path}")
            return self.cache_path

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset...")
        print(f"  URL:  {DATASET_URL}")
        print(f"  Dest: {self.cache_path}")

        try:
            req = urllib.request.Request(
                DATASET_URL,
                headers={"User-Agent": "minecraft-auto-builder/1.0"},
            )
            with urllib.request.urlopen(req) as response:
                total = int(response.headers.get("Content-Length", 0))
                downloaded = 0
                chunk_size = 1024 * 256

                with open(self.cache_path, "wb") as f:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded / total * 100
                            mb = downloaded / 1_048_576
                            print(f"\r  Downloaded: {mb:.1f} MB / {total/1_048_576:.1f} MB ({pct:.0f}%)", end="", flush=True)

            print(f"\nDone: {self.cache_path}")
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

        print(f"Loading dataset... ({self.cache_path.stat().st_size / 1_048_576:.1f} MB)")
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
            raise ValueError(
                f"Structure not found: {structure!r}{hint}\n"
                f"Use db.list_structures() or db.search_structures() "
                f"to find the correct name."
            )
        return df


_default_db: MinecraftBuilds | None = None


def _get_default_db() -> MinecraftBuilds:
    global _default_db
    if _default_db is None:
        _default_db = MinecraftBuilds()
    return _default_db


def get_flat_world_table(structure: str, base_y: int = -61) -> pd.DataFrame:
    return _get_default_db().get_flat_world_table(structure, base_y=base_y)


def get_block_list(structure: str) -> list[str]:
    return _get_default_db().get_block_list(structure)


def get_structure_table(structure: str) -> pd.DataFrame:
    return _get_default_db().get_structure_table(structure)


def list_structures() -> list[str]:
    return _get_default_db().list_structures()


def search_structures(query: str, limit: int = 20) -> list[str]:
    return _get_default_db().search_structures(query, limit)











if __name__ == "__main__":
    import sys

    db = MinecraftBuilds()

    if len(sys.argv) == 1:
        print(f"Number of structures: {len(db.list_structures()):,}")
        print(f"\nFirst 10 structures:")
        for s in db.list_structures()[:10]:
            print(f"  {s}")
        print("\nUsage:")
        print("  python builds_dataset.py list [query]")
        print("  python builds_dataset.py blocks <structure>")
        print("  python builds_dataset.py table  <structure>")
        print("  python builds_dataset.py info   <structure>")

    elif sys.argv[1] == "list":
        query = sys.argv[2] if len(sys.argv) > 2 else ""
        results = db.search_structures(query, limit=50) if query else db.list_structures()
        print(f"Found {len(results)} structure(s)" + (f" for '{query}'" if query else "") + ":")
        for s in results:
            print(f"  {s}")

    elif sys.argv[1] == "blocks" and len(sys.argv) > 2:
        structure = sys.argv[2]
        blocks = db.get_block_list(structure)
        dims = db.get_dimensions(structure)
        print(f"Structure: {structure}")
        print(f"Dimensions: {dims['x_size']}x{dims['y_size']}x{dims['z_size']} ({dims['total_blocks']} blocks)")
        print(f"\nUnique blocks ({len(blocks)}):")
        for b in blocks:
            print(f"  {b}")

    elif sys.argv[1] == "table" and len(sys.argv) > 2:
        structure = sys.argv[2]
        table = db.get_structure_table(structure)
        print(f"Structure: {structure}  ({len(table)} blocks)")
        print(table.to_string(max_rows=40))

    elif sys.argv[1] == "info" and len(sys.argv) > 2:
        structure = sys.argv[2]
        dims = db.get_dimensions(structure)
        counts = db.get_block_counts(structure)
        print(f"Structure:    {structure}")
        print(f"Dimensions:   {dims['x_size']} x {dims['y_size']} x {dims['z_size']}")
        print(f"Total blocks: {dims['total_blocks']:,}")
        print(f"\nBlock distribution:")
        print(counts.to_string(index=False))

    else:
        print("Unknown command. Run without arguments to see help.")
        sys.exit(1)
