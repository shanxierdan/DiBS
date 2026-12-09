"""Variable-size clause/literal graph loader for the cleaned SAT corpus."""
from __future__ import annotations

import sqlite3
import zlib
from pathlib import Path
from typing import Iterator

DEFAULT_DB = Path('experiments/sat/data/cadical_v2/combined_sat.sqlite')


class SatCorpus:
    def __init__(self, path: Path = DEFAULT_DB):
        self.connection = sqlite3.connect(f'file:{path}?mode=ro', uri=True)

    def close(self) -> None:
        self.connection.close()

    def ids(self, split: str, family: str = '3SAT') -> Iterator[int]:
        if split not in {'train', 'validation', 'test'}:
            raise ValueError(split)
        for row in self.connection.execute(
            'SELECT id FROM formulas WHERE split=? AND family=? ORDER BY id',
            (split, family)):
            yield row[0]

    def graph(self, formula_id: int) -> dict:
        row = self.connection.execute(
            'SELECT f.source,f.family,f.split,f.variables,f.clauses,f.cnf_zlib,'
            'v.status,v.assignment_zlib FROM formulas f '
            'LEFT JOIN verified_labels v ON v.formula_id=f.id WHERE f.id=?',
            (formula_id,)).fetchone()
        if row is None:
            raise KeyError(formula_id)
        source, family, split, nvars, nclauses, blob, status, assignment_blob = row
        # Literal nodes 0..nvars-1 are positive; nvars..2*nvars-1 negative.
        literal_nodes = []
        clause_nodes = []
        for clause_id, line in enumerate(zlib.decompress(blob).decode().splitlines()[1:]):
            for token in line.split():
                lit = int(token)
                if lit:
                    literal_nodes.append(abs(lit)-1 + (nvars if lit < 0 else 0))
                    clause_nodes.append(clause_id)
        assignment = None
        if status == 'SAT' and assignment_blob:
            # DIMACS model terminator 0 is not a variable assignment; treating it
            # as one would overwrite the final variable through index -1.
            lits = [int(x) for x in zlib.decompress(assignment_blob).decode().split()
                    if int(x) != 0]
            assignment = [0] * nvars
            for lit in lits:
                assignment[abs(lit)-1] = int(lit > 0)
        return {'id': formula_id, 'source': source, 'family': family, 'split': split,
                'variables': nvars, 'clauses': nclauses, 'literal_nodes': literal_nodes,
                'clause_nodes': clause_nodes, 'label_status': status or 'UNKNOWN',
                'assignment': assignment}

    def __enter__(self) -> 'SatCorpus':
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
