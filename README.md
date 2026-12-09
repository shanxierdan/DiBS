# DiBS: Diffusion-Informed Branch Selection

DiBS is a research framework for learning branching policies from solver search
experience. It uses diffusion models to inform branch selection. The Sudoku
implementation learns solver-conditioned scores for candidate cell–value
assignments. The SAT extension uses diffusion predictions to guide decisions in
several solver backends. Each backend carries out the search.

## Start with Sudoku and Choco

Run Choco Sudoku with Python
3.10+, PyTorch 2.6+, NumPy, a JDK 17+, the Choco 6.0.2 dependency JAR and the
solver-conditioned Sudoku student checkpoint. Save the checkpoint locally as
`sudoku-student.pt` for the command below.

```sh
python -m dibs_choco.run --input puzzles.txt --output solutions.csv --checkpoint sudoku-student.pt --choco-jar .deps/choco/choco.jar
```

Use one row-major 81-digit puzzle per line, with zero for blanks. Optionally
append a tab and a known solution for exact-answer checking. The output CSV
contains the solved grid and solver counters. Pass `--lcg` for the Choco LCG
backend or `--device cuda:0` for GPU inference.


## Explore the implementation

| Research question | Where to start |
| --- | --- |
| How does model guidance enter a solver? | [Choco Python runner](dibs_choco/run.py) and [Java solver bridge](dibs_choco/ChocoBatchRoot.java) |
| How is a Sudoku branching model trained? | [Branch trace model](dibs_choco/branch_model.py) and [training entry point](experiments/choco/constraint_diffusion/train_branch_model.py) |
| How is Sudoku guidance used across solvers? | [Root advice generation](experiments/choco/benchmarks/make_root_q_advice.py) and [solver adapters](experiments/choco/benchmarks/) |
| How does the workflow translate to SAT? | [Corpus loader](experiments/sat/corpus_dataset.py), [DiffusionSAT training entry point](experiments/sat/train_diffusionsat_official.py), and [guidance code](experiments/sat/research_guidance_v4.py) |

The SAT implementation builds on [DiffusionSAT](https://github.com/LUMII-Syslab/DiffusionSAT).

## Data and checkpoints

The data release includes training data, search supervision, and fixed
evaluation inputs for Sudoku and SAT. The model release includes pretrained,
teacher, and student checkpoints for both domains. Each release has a file
inventory and SHA-256 checksums.

Download the versioned [model checkpoints](https://huggingface.co/BoLiu0349/DiBS-models/tree/d3694ded0776a038242c5c81cf75110f17517ce1) and [datasets](https://huggingface.co/datasets/BoLiu0349/DiBS-data/tree/abde64f3423c9f6c3e37e839b49d77841b82da1c) from Hugging Face. Both repositories require granted access.

## Paper benchmarks

The [benchmark guide](reproduce/README.md) documents the solver builds,
asset placement, run commands, and metrics.

| Benchmark | Scope | Entry point |
| --- | --- | --- |
| Table 1 | Seven native/DiBS Sudoku solver pairs, 1,500 puzzles, 140 balanced rounds | `python -m experiments.choco.benchmarks.run_all_dibs_140` |
| Table 3 | Six native/DiBS SAT solver pairs, 500 formulas, 24 balanced rounds | `python -m experiments.sat.run_formal_test` |

See the [DiBS preprint](https://arxiv.org/abs/2606.06518) for the method and citation information.
