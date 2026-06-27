# Parallel Programming: MPI, Rayon, OpenCL

Solutions for parallel programming assignments using three frameworks:
- **MPI** — distributed memory (via `rsmpi`)
- **Rayon** — shared memory (Rust's answer to OpenMP)
- **OpenCL** — heterogeneous computing (GPU/CPU)

## Project Structure

```
.
├── Cargo.toml              # workspace
├── flake.nix               # Nix dev-shell (MPI + OpenCL + Rust)
├── bench.sh                # benchmark runner
├── mpi-tasks/              # MPI implementations (via mpirun)
│   └── src/bin/
│       ├── task1.rs        # hello from each process
│       ├── task2.rs        # array sum
│       ├── task3.rs        # matrix-vector multiply
│       ├── task4.rs        # pi via Monte Carlo
│       └── task5.rs        # max + occurrence count
├── rayon-tasks/            # Rayon implementations
│   └── src/bin/
└── opencl-tasks/           # OpenCL implementations
    └── src/bin/
```

## Build & Run

```bash
nix develop
cargo build --release
mpirun -np 4 ./target/release/mpi-task2 10000000
./target/release/rayon-task4 1000000
./target/release/opencl-task5 10000000
bash bench.sh
```

---

## Task 1. Hello from each thread

| Framework | Time |
|-----------|------|
| MPI (4 procs) | 6.049 us |
| Rayon (4 threads) | 56.592 us |
| OpenCL (4 items) | 1.074 ms |

---

## Task 2. Array sum

| N | MPI (4 procs) | Rayon (4 threads) | OpenCL |
|---|-------------|----------------|--------|
| 10 | 19.229 us | 275.091 us | 1.060 ms |
| 1 000 | 132.843 us | 311.125 us | 1.109 ms |
| 10 000 000 | 19.472 ms | 1.850 ms | 43.708 ms |

---

## Task 3. Matrix-vector multiplication

| M | N | MPI (4 procs) | Rayon (4 threads) | OpenCL |
|---|-------------|---------------|----------------|
| 100 | 100 | 655.812 us | 271.324 us | 1.269 ms |
| 1 000 | 1 000 | 4.662 ms | 512.622 us | 1.860 ms |
| 10 000 | 10 000 | 520.707 ms | 22.704 ms | 22.507 ms |

---

## Task 4. Pi via Monte Carlo

| N | MPI (4 procs) | Rayon (4 threads) | OpenCL |
|---|-------------|----------------|--------|
| 10 000 | 66.477 us | 440.378 us | 1.333 ms |
| 1 000 000 | 4.652 ms | 2.939 ms | 4.039 ms |
| 100 000 000 | 531.309 ms | 355.148 ms | 315.410 ms |

---

## Task 5. Max + occurrence count

| N | MPI (4 procs) | Rayon (4 threads) | OpenCL |
|---|-------------|----------------|--------|
| 1 000 | 30.476 us | 469.662 us | 1.563 ms |
| 1 000 000 | 5.385 ms | 614.405 us | 9.930 ms |
| 10 000 000 | 20.796 ms | 2.728 ms | 60.487 ms |

---

## Requirements

- Rust toolchain (via rustup)
- MPICH (or OpenMPI) for MPI tasks
- OpenCL ICD Loader + GPU driver (intel-compute-runtime on Intel)
