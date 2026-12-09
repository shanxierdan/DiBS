# Reproducing Table 1 and Table 3

Run commands from the repository root on Linux. The formal runs use CUDA and
`nvidia-smi`, pinned CPU affinity via `taskset`, and separate PyTorch and
TensorFlow environments. Use a dedicated GPU and a fixed CPU set. Wall times
depend on hardware and software builds.

## Assets

Assets are available in the versioned [model repository](https://huggingface.co/BoLiu0349/DiBS-models/tree/d3694ded0776a038242c5c81cf75110f17517ce1) and [dataset repository](https://huggingface.co/datasets/BoLiu0349/DiBS-data/tree/abde64f3423c9f6c3e37e839b49d77841b82da1c). Sign in to Hugging Face with an account that has access to both repositories. Each snapshot includes `SHA256SUMS.json` for file verification. The placement below is relative to the repository root.

| Asset | Local placement |
| --- | --- |
| Sudoku student checkpoint | `experiments/choco/results/unified_search_db_20261027/medium_search_high_student/best.pt` |
| Sudoku gate weights and paired puzzle/solution TSV | `experiments/choco/results/forum1905_branch_trace_20261026/pregate.weights` and `experiments/choco/results/forum1905_test_comparison_20261027/test_input.tsv` |
| Native Choco input | `experiments/choco/datasets/forum1905_fixed_20261023/test.txt` |
| ACE selected root cells | `experiments/choco/results/unified_search_db_20261027/other_solver_full_gpu0_20261101/ace_root_cells.txt` |
| Per-puzzle ACE XCSP3 and Chuffed FlatZinc files | `experiments/choco/results/forum1905_test_comparison_20261027/solver_landscape/xcsp3/` and `experiments/choco/results/forum1905_test_comparison_20261027/solver_landscape/flatzinc/chuffed/` |
| SAT checkpoint directory, 500-case manifest and test SQLite | Any paths supplied by the Table 3 command |

`export_sat_test.py` extracts the 500 frozen test cases from the original SAT
corpus database with the existing IDs, CNF blobs and labels. The dataset repository also supplies the extracted file at `sat/test/test.sqlite`.

## Solver builds

Set `DIBS_DEPS` to override the default `.deps` directory. Use `JAVA_HOME`
or put a JDK on `PATH`. The benchmark loads these builds:

- Choco 6.0.2 dependency JAR at `.deps/choco/choco.jar`.
- JaCoP 4.7.0 for Sudoku at `.deps/solvers/jacop-4.7.0.jar`, and
  JaCoP 4.10.0 for SAT at `experiments/sat/solvers/jacop-4.10.0.jar`.
- Gecode 6.4.0 sources at `.deps/gecode-6.4.0` and compiled libraries in
  `.deps/gecode-build`. The Sudoku runner builds `GecodeBatchRoot.cpp` against
  those libraries. The counter and batch patches are under
  `experiments/choco/benchmarks/solver_counter_patches` and
  `solver_batch_patches`.
- Chuffed 0.14.0 with the batch and backtrack patches, with the executable
  at `.deps/chuffed-build/fzn-chuffed`.
- ACE 2.6 with the root and shared-class-cache patches in
  `experiments/choco/benchmarks/solver_dibs_patches`; place the patched JAR
  at `.deps/ace/ACE-2.6.jar`. The runner compiles the resident Java adapter.
- OR-Tools 9.15 for Sudoku. Put the Python package built with the Table 1
  backtrack patch under `.deps/solvers/ortools_py`; the adapter reads the
  patched backtrack counter.
- PySAT 1.9.dev22 with the Glucose 4.2.1 interruption patch. Run
  `bash experiments/sat/build_pysat_deadline.sh` with a C++ compiler and
  Python headers. Export
  `DIBS_PYSAT_PATH="$PWD/experiments/sat/third_party/pysat_deadline/patched"`.

Build the Table 3 resident adapters before running the SAT entry point:

```sh
mkdir -p experiments/sat/solvers/{choco_sat_classes,sat_adapter_classes}
javac -cp .deps/choco/choco.jar -d experiments/sat/solvers/choco_sat_classes experiments/sat/ChocoSatGuidance.java
javac -cp experiments/sat/solvers/jacop-4.10.0.jar -d experiments/sat/solvers/sat_adapter_classes experiments/sat/JaCoPSatGuidance.java
g++ -O3 -DNDEBUG -std=c++17 -I.deps/gecode-6.4.0 -I.deps/gecode-build experiments/sat/GecodeSatGuidance.cpp -L.deps/gecode-build -Wl,-rpath,"$PWD/.deps/gecode-build" -lgecodeminimodel -lgecodesearch -lgecodeint -lgecodekernel -lgecodesupport -o experiments/sat/solvers/gecode_sat_guidance
```

Clone DiffusionSAT into `experiments/sat/third_party/DiffusionSAT` and check
out `2258e4873c2be38732463edaf93a6c43fb89ac6f`. Set `DIBS_TF_PYTHON`
to the TensorFlow environment's Python, then run
`bash experiments/sat/setup_diffusionsat_tf.sh`. Use a TensorFlow-compatible
Python version, such as Python 3.11, for that environment.

## Table 1

For the smoke run, set `--repeats 1` and a separate output directory. The
formal setting is 140 runs, batch size 128, all fourteen methods.

```sh
taskset -c "$CPU_CORES" python -m experiments.choco.benchmarks.run_all_dibs_140 --cpu-cores "$CPU_CORES" --gpu "$GPU" --formal-batch-size 128 --repeats 140 --output runs/table1
```

The Chuffed runner writes one FlatZinc manifest per method. Run the counter
collector on each first-round manifest using the patched binary:

```sh
for arm in chuffed chuffed_dibs; do
  python -m experiments.choco.benchmarks.collect_chuffed_guided_counters --manifest "runs/table1/rep000/$arm/result/manifest.txt" --binary .deps/chuffed-build/fzn-chuffed --output "runs/table1/counters/$arm"
done
python -m reproduce.table1_metrics runs/table1 --chuffed-native runs/table1/counters/chuffed/chuffed_guided_counters.csv --chuffed-guided runs/table1/counters/chuffed_dibs/chuffed_guided_counters.csv --output runs/table1/table1-metrics.json
```

Timing uses repeated full-set runs. Search and backtrack summaries use
the first-run per-puzzle records and Chuffed counter passes.

## Table 3

Set `SAT_TEST_DB`, `SAT_MANIFEST` and `SAT_CHECKPOINT` to the extracted
test SQLite, frozen test manifest, and TensorFlow checkpoint directory.
Use a single pinned CPU core. Hold the same model and frozen policy across
all twelve methods. Use `--round-stop 1` and a separate directory for a
one-round smoke run with the full cohort.

```sh
taskset -c "$SAT_CPU" python -m experiments.sat.run_formal_test --gpu "$GPU" --rounds 24 --timeout 1 --steps 1 --width 64 --inner-rounds 16 --database "$SAT_TEST_DB" --manifest "$SAT_MANIFEST" --checkpoint-dir "$SAT_CHECKPOINT" --policy-file reproduce/table3-policy.json --output runs/table3
python -m experiments.sat.report_solved_metrics runs/table3
python -m experiments.sat.export_paper_sat_table runs/table3 runs/table3/table3.tex
```

The report computes common and independent solved-cohort statistics within
each round and averages them across rounds. Solved counts retain the fixed
one-second solver budget. Per-formula times include allocated inference cost.
