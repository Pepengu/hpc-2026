#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

echo "=== Building all tasks ==="
cargo build --release 2>&1 | grep -v "^warning:" || true

BIN="$(pwd)/target/release"

run_mpi() {
    mpirun -np 4 "$BIN/mpi-$1" "${@:2}" 2>&1 || echo "MPI error"
}

run_rayon() {
    "$BIN/rayon-$1" "${@:2}" 2>&1 || echo "Rayon error"
}

run_ocl() {
    "$BIN/opencl-$1" "${@:2}" 2>&1 || echo "OpenCL error"
}

echo ""
echo "=========================================="
echo " Task 1: Message from each thread/process"
echo "=========================================="
echo ""
echo "--- MPI ---"; run_mpi task1 | grep -v "^$"
echo ""
echo "--- Rayon ---"; run_rayon task1 | grep -v "^$"
echo ""
echo "--- OpenCL ---"; run_ocl task1 | grep -v "^$"
echo ""

echo "=========================================="
echo " Task 2: Sum of array"
echo "=========================================="
for N in 10 1000 10000000; do
    echo "--- N=$N ---"
    echo "MPI:";    run_mpi task2 "$N"    | grep -E "^(Sum|Time)" || echo "error"
    echo "Rayon:";  run_rayon task2 "$N"  | grep -E "^(Sum|Time)" || echo "error"
    echo "OpenCL:"; run_ocl task2 "$N"    | grep -E "^(Sum|Time)" || echo "error"
    echo ""
done

echo "=========================================="
echo " Task 3: Matrix x Vector"
echo "=========================================="
for SIZE in "100 100" "1000 1000" "10000 10000"; do
    M=$(echo $SIZE | cut -d' ' -f1)
    N=$(echo $SIZE | cut -d' ' -f2)
    echo "--- M=$M N=$N ---"
    echo "MPI:";    run_mpi task3 "$M" "$N"    | grep -E "^(Result|Time)" || echo "error"
    echo "Rayon:";  run_rayon task3 "$M" "$N"  | grep -E "^(Result|Time)" || echo "error"
    echo "OpenCL:"; run_ocl task3 "$M" "$N"    | grep -E "^(Result|Time)" || echo "error"
    echo ""
done

echo "=========================================="
echo " Task 4: Pi via Monte Carlo"
echo "=========================================="
for N in 10000 1000000 100000000; do
    echo "--- N=$N ---"
    echo "MPI:";    run_mpi task4 "$N"    | grep -E "^(Pi|Time)" || echo "error"
    echo "Rayon:";  run_rayon task4 "$N"  | grep -E "^(Pi|Time)" || echo "error"
    echo "OpenCL:"; run_ocl task4 "$N"    | grep -E "^(Pi|Time)" || echo "error"
    echo ""
done

echo "=========================================="
echo " Task 5: Max + count in array"
echo "=========================================="
for N in 1000 1000000 10000000; do
    echo "--- N=$N ---"
    echo "MPI:";    run_mpi task5 "$N"    | grep -E "^(Max|Time)" || echo "error"
    echo "Rayon:";  run_rayon task5 "$N"  | grep -E "^(Max|Time)" || echo "error"
    echo "OpenCL:"; run_ocl task5 "$N"    | grep -E "^(Max|Time)" || echo "error"
    echo ""
done

echo "=== All benchmarks complete ==="
