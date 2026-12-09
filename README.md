# DiBS: Diffusion-Informed Branch Selection

DiBS predicts the cost of trying legal branch values in a complete solver. This
repository contains the solver-conditioned Sudoku system and the SAT extension
used for Table 1 and Table 3 of the current manuscript.

| Paper result | Scope | Entry point |
| --- | --- | --- |
| Table 1 | Seven native/DiBS Sudoku solver pairs, 1,500 puzzles, 140 balanced rounds | `python -m experiments.choco.benchmarks.run_all_dibs_140` |
| Table 3 | Six native/DiBS SAT solver pairs, 500 formulas, 24 balanced rounds | `python -m experiments.sat.run_formal_test` |

[Reproduction guide](reproduce/README.md) lists the versioned input assets,
solver builds, commands and aggregation steps. Download the versioned [model checkpoints](https://huggingface.co/BoLiu0349/DiBS-models/tree/d3694ded0776a038242c5c81cf75110f17517ce1) and [datasets](https://huggingface.co/datasets/BoLiu0349/DiBS-data/tree/abde64f3423c9f6c3e37e839b49d77841b82da1c) from Hugging Face. Both repositories require granted access. The reproduction commands require the frozen assets and external
solver dependencies described in the guide.

For a smaller installation, run the Choco Sudoku solver directly with Python
3.10+, PyTorch 2.6+, NumPy, a JDK 17+, the Choco 6.0.2 dependency JAR and the
solver-conditioned Sudoku checkpoint:

```sh
python -m dibs_choco.run --input puzzles.txt --output solutions.csv --checkpoint sudoku-student.pt --choco-jar .deps/choco/choco.jar
```

Use one row-major 81-digit puzzle per line, with zero for blanks. Optionally
append a tab and a known solution for exact-answer checking. The output CSV
contains the solved grid and solver counters. Pass `--lcg` for the Choco LCG
backend or `--device cuda:0` for GPU inference.

The SAT model uses the [DiffusionSAT](https://github.com/LUMII-Syslab/DiffusionSAT)
QuerySAT implementation. See the [DiBS preprint](https://arxiv.org/abs/2606.06518)
for citation information.
