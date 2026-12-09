"""Extract only the frozen SAT test formulas and verification labels."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    ids = json.loads(a.manifest.read_text())["formula_ids"]
    if len(ids) != 500 or len(set(ids)) != 500:
        raise ValueError("Expected 500 distinct frozen formula IDs")
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output.parent) as folder:
        target = Path(folder) / "test.sqlite"
        with closing(sqlite3.connect(a.database.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            formulas = []
            labels = []
            for identifier in ids:
                row = source.execute(
                    "SELECT id, source, family, split, variables, clauses, label_raw, cnf_zlib "
                    "FROM formulas WHERE id = ?", (identifier,)
                ).fetchone()
                if row is None or row[3] != "test":
                    raise ValueError(f"Missing test formula {identifier}")
                formulas.append(row)
                label = source.execute(
                    "SELECT formula_id, status, assignment_zlib FROM verified_labels WHERE formula_id = ?",
                    (identifier,),
                ).fetchone()
                if label is not None:
                    labels.append(label)
        with closing(sqlite3.connect(target)) as out, out:
            out.execute("CREATE TABLE formulas (id INTEGER PRIMARY KEY, source TEXT, family TEXT, "
                        "split TEXT, variables INTEGER, clauses INTEGER, label_raw TEXT, cnf_zlib BLOB)")
            out.execute("CREATE TABLE verified_labels (formula_id INTEGER PRIMARY KEY, "
                        "status TEXT, assignment_zlib BLOB)")
            out.executemany("INSERT INTO formulas VALUES (?, ?, ?, ?, ?, ?, ?, ?)", formulas)
            out.executemany("INSERT INTO verified_labels VALUES (?, ?, ?)", labels)
        target.rename(a.output)


if __name__ == "__main__":
    main()
