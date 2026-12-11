"""Add ``t2_sense`` to every processed file in a project folder, in place.

A one-off migration. **When it is needed:** only for processed files written by
notebook 02 before code version 0.2, which had no ``t2_sense`` (the references
were RSS images then). Notebook 02 at the current version writes ``t2_sense``
itself, so a fresh run of the pipeline never needs this. ``read_subject``,
``evaluate.check_subject_file`` and ``modl.prepare_data`` point here when a file
lacks ``t2_sense``.

Run once over the project folder, in Colab (CPU is enough):

    from t1t2.add_t2_sense import main
    main("/content/drive/MyDrive/t1t2")

Touches ``<root>/processed/{train,val,test}/*.h5`` and, if present, the mini
copy ``<root>/t1t2_mini/processed/...``; then rebuilds ``<root>/t1t2_mini.tar``
so it matches. Test files are opened only to add their reference images.
Only the ``t2_sense`` dataset (and one attribute) is written; nothing else in
a file changes. Safe to rerun after an interruption: finished files report
``unchanged``. See ``preprocess.add_t2_sense`` for the details.
"""

from __future__ import annotations

import shutil
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

from .preprocess import add_t2_sense

SPLITS = ("train", "val", "test")


def update_folder(base: Path) -> Counter:
    """Run ``add_t2_sense`` on every file under ``base/processed/<split>/``."""
    total = Counter()
    for split in SPLITS:
        files = sorted((base / "processed" / split).glob("*.h5"))
        counts = Counter()
        for i, path in enumerate(files, 1):
            try:
                status = add_t2_sense(path)
            except Exception as e:                       # keep going; report at the end
                status = "failed"
                print(f"FAILED {path}: {type(e).__name__}: {e}", flush=True)
            counts[status] += 1
            print(f"{base.name}/{split} {i}/{len(files)} {path.stem}: {status}", flush=True)
        if files:
            print(f"== {base.name}/{split}: {len(files)} files {dict(counts)}", flush=True)
        total += counts
    return total


def rebuild_mini_tar(root: Path) -> Path:
    """Re-pack ``root/t1t2_mini`` as ``root/t1t2_mini.tar`` (built locally, copied once),
    the same way notebook 02 section 7 does."""
    with tempfile.TemporaryDirectory() as tmp:
        tar_local = Path(tmp) / "t1t2_mini.tar"
        with tarfile.open(tar_local, "w") as tar:
            tar.add(root / "t1t2_mini", arcname="t1t2_mini")
        shutil.copy(tar_local, root / "t1t2_mini.tar")
    return root / "t1t2_mini.tar"


def main(root, rebuild_tar: bool = True) -> Counter:
    """Add ``t2_sense`` under ``root/processed`` and ``root/t1t2_mini/processed``, then
    rebuild ``root/t1t2_mini.tar`` (if ``rebuild_tar`` and nothing failed). Returns the
    counts of 'added' / 'updated' / 'unchanged' / 'failed' files."""
    root = Path(root)
    if not (root / "processed").is_dir():
        raise FileNotFoundError(f"no processed/ under {root}")
    total = update_folder(root)
    mini = root / "t1t2_mini"
    if mini.is_dir():
        mini_counts = update_folder(mini)
        total += mini_counts
        if rebuild_tar and not mini_counts["failed"]:
            print("rebuilt", rebuild_mini_tar(root), flush=True)
    changed = total["added"] + total["updated"]
    print(f"files changed: {changed} (added {total['added']}, updated {total['updated']}) | "
          f"unchanged: {total['unchanged']} | failed: {total['failed']}")
    return total


if __name__ == "__main__":
    main(sys.argv[1])
