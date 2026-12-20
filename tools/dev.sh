#!/bin/sh
# Run a command in the dev image over this checkout: a venv with the checkout's
# native core built in, cargo's home and target in out/ (gitignored).
#   tools/dev.sh build            optimized incremental build into out/venv
#   tools/dev.sh release          production profile for benchmarks
#   tools/dev.sh pytest tests -n auto
#   tools/dev.sh cargo test --workspace
# DEV_MOUNTS: space-separated host paths (under /scratch) mounted read-only at their own paths.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
py=${PYTHON_VERSION:-3.12}
image=jennings-dev:$py
docker build -q --target dev --build-arg PYTHON_VERSION="$py" -t "$image" \
    -f "$root/docker/native.Dockerfile" "$root" >/dev/null
mkdir -p "$root/out/cargo" "$root/out/target-dev"
tty=""
[ -t 1 ] && tty="-t"
mounts=""
for m in ${DEV_MOUNTS:-}; do
    mounts="$mounts -v $m:$m:ro"
done
exec docker run --rm -i $tty --init -u "$(id -u):$(id -g)" \
    -v "$root:$root" $mounts -w "$root" \
    -e CARGO_HOME="$root/out/cargo-home" -e CARGO_TARGET_DIR="$root/out/target-dev" \
    -e HOME="$root/out" -e OMP_NUM_THREADS=2 -e MKL_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
    -e VIRTUAL_ENV="$root/out/venv" -e PATH="$root/out/venv/bin:/usr/local/cargo/bin:/usr/local/bin:/usr/bin:/bin" \
    "$image" sh -c '
set -e
[ -x out/venv/bin/python ] || { python -m venv --system-site-packages out/venv; }
[ -d out/cargo-home ] || { mkdir -p out/cargo-home; cp -r /usr/local/cargo/bin out/cargo-home/ 2>/dev/null || true; }
if [ "$1" = build ] || [ "$1" = release ]; then
    profile=local
    [ "$1" = release ] && profile=release
    shift
    exec maturin develop --profile "$profile" --locked "$@"
fi
exec "$@"' sh "$@"
