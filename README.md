# MPI KNN Engine

Distributed-memory K-nearest-neighbors classifier implemented with OpenMPI. The engine reads labeled data points and query vectors through the provided `common.cpp` helpers, computes exact squared Euclidean distances, selects the top `k` neighbors for each query, and reports the predicted label and checksum in the required output format.

## Original Contributors

- [Shi Xiang](https://github.com/sxfoo)

## Features

- Query-level parallelism across MPI ranks.
- One shared read-only dataset copy per node with `MPI_Win_allocate_shared`.
- Hierarchical metadata/data broadcast through node leaders.
- Non-blocking result sends and receives to overlap communication with query work.
- Debug build that prints full neighbor lists and distances.

## Requirements

- OpenMPI with `mpicxx` and `mpirun`/`srun`.
- C++17-capable compiler.
- Linux or an MPI environment compatible with shared-memory windows.

## Build

```bash
make
```

This produces:

- `engine`: normal checksum output.
- `engine.debug`: debug output with labels, neighbors, and distances.

Clean generated binaries:

```bash
make clean
```

## Input Format

The first line contains:

```text
<num_data> <num_queries> <num_attrs>
```

Then `num_data` rows follow:

```text
<label> <attr_0> <attr_1> ... <attr_n>
```

Then `num_queries` rows follow:

```text
Q <k> <attr_0> <attr_1> ... <attr_n>
```

`k` must satisfy `1 <= k <= num_data`.

## Run

```bash
mpirun -np 4 ./engine < input.in
```

Debug build:

```bash
mpirun -np 4 ./engine.debug < input.in
```

Generate a local input file:

```bash
python3 generate_input.py --help
```

The exact generator flags are documented by the script's help output.

## Tie-Breaking

- Neighbor ordering uses smaller squared distance first.
- If distances tie, the larger data-point index wins.
- Label voting chooses the most frequent label among the top `k`.
- If label counts tie, the larger label wins.

## Repository Contents

- `engine.cpp`, `engine.h`: MPI KNN implementation.
- `common.cpp`, `common.h`: input parsing and result reporting.
- `generate_input.py`: synthetic input generator.
- `Makefile`: normal and debug build targets.
