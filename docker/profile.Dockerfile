# Profiling image: the native wheel with debug line tables, py-spy and perf.
# docker build -f docker/profile.Dockerfile -t jennings:profile .
# docker run --cap-add SYS_PTRACE ... py-spy record --native -f raw -o out.txt -- python ...
ARG PYTHON_VERSION=3.12

FROM rust:1.100-slim-trixie AS rust

FROM python:${PYTHON_VERSION}-slim-trixie AS pydeps
WORKDIR /src
COPY pyproject.toml .
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['dev']))" > /requirements.txt \
    && pip install --no-cache-dir -r /requirements.txt py-spy \
    && pip uninstall -y jennings \
    && apt-get update && apt-get install -y --no-install-recommends linux-perf procps \
    && rm -rf /var/lib/apt/lists/*

FROM python:${PYTHON_VERSION}-slim-trixie AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo /usr/local/cargo
RUN pip install --no-cache-dir maturin

FROM toolchain AS build
WORKDIR /src
ENV CARGO_PROFILE_RELEASE_DEBUG=line-tables-only CARGO_PROFILE_RELEASE_STRIP=false
COPY Cargo.toml Cargo.lock ./
COPY crates/jennings-core/Cargo.toml crates/jennings-core/
COPY crates/jennings-machine/Cargo.toml crates/jennings-machine/
COPY crates/jennings-py/Cargo.toml crates/jennings-py/
RUN mkdir -p crates/jennings-core/src crates/jennings-machine/src crates/jennings-py/src \
    && touch crates/jennings-core/src/lib.rs crates/jennings-machine/src/lib.rs crates/jennings-py/src/lib.rs \
    && cargo fetch --locked
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY crates crates
COPY jennings jennings
RUN maturin build --release --locked -i python -o /wheels

FROM pydeps AS profile
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir --no-deps /wheels/*.whl \
    && python -c "import jennings._core"
COPY tools tools
ENV OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=2
