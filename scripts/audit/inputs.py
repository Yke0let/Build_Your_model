"""Vérifier les SHA des archives utilisées, aucune résolution de données neuves."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vol25.audit.common import ROOT, A, R, load
from vol25.core import save, sha
from vol25.v2.runner import Campaign


def check(pair):
    path, digest = pair
    if sha(Path(path)) != digest:
        raise ValueError(path)
    return path


def main():
    paths = {}
    for folder in (R, ROOT / "smoke", ROOT / "directions/research"):
        for path in (folder / ".checkpoints").glob("*.json"):
            row = load(path)
            for f, h in (row["key"]["inputs"] | row["outputs"]).items():
                if h == "dir" or f.startswith("Data/"):
                    continue
                if f in paths and paths[f] != h:
                    raise ValueError(f)
                paths[f] = h
    keys = list(paths)
    first = [
        s
        for s in keys
        if any(
            v in s for v in ("/2024/42/", "/splits/2024", "/bars.parquet", "/native/H4", "src/vol25/v2/")
        )
        and str(ROOT / "smoke") not in s
    ]
    with ThreadPoolExecutor(6) as pool:
        for part, group in [("vertical", first), ("archives", keys)]:
            valid = sorted(
                pool.map(check, [(f, paths[f]) for f in group if f not in first or part == "vertical"])
            )
            save(
                A / "checks" / f"{part}.json",
                {f: paths[f] for f in (valid if part == "vertical" else keys)},
            )
            print(part, len(valid), flush=True)


if __name__ == "__main__":
    with Campaign(A / "checks"):
        main()
