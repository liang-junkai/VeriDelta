#!/bin/bash
#SBATCH --job-name=veridelta-cpu
#SBATCH --partition=core64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=benchmarks/slurm-%j.out
#SBATCH --error=benchmarks/slurm-%j.err

# STRICT CPU-ONLY BENCHMARK — NO GPU / NO CUDA / NO --gres=gpu
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"

cd "$REPO_ROOT/engine"
echo "=== Node Info ==="
hostname
nproc
free -h
echo "RAYON_NUM_THREADS=$RAYON_NUM_THREADS"

echo "=== Building Release Binary ==="
cargo build --release

echo "=== Running Soundness & Integration Tests ==="
cargo test --release --test soundness -- --nocapture

echo "=== Running Benchmarks (reps=5) ==="
mkdir -p "$REPO_ROOT/benchmarks/results"
./target/release/veridelta all "$REPO_ROOT/benchmarks/results" 5

echo "=== Done ==="
ls -lh "$REPO_ROOT/benchmarks/results"
