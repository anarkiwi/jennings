ARG PYTHON_VERSION=3.12

FROM rust:1.100-slim-trixie AS rust

FROM python:${PYTHON_VERSION}-slim-trixie AS pydeps
WORKDIR /src
COPY pyproject.toml .
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['dev']))" > /requirements.txt \
    && pip install --no-cache-dir -r /requirements.txt

FROM python:${PYTHON_VERSION}-slim-trixie AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
COPY --from=rust /usr/local/rustup /usr/local/rustup
COPY --from=rust /usr/local/cargo /usr/local/cargo
RUN pip install --no-cache-dir maturin

# Rust and the Python dev dependencies, for tools/dev.sh to build and test a checkout in place.
FROM toolchain AS dev
COPY --from=pydeps /requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt \
    && rustup component add rustfmt clippy

FROM toolchain AS build
WORKDIR /src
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

# The wheel with its runtime dependencies only: every module imports without the dev extras.
FROM python:${PYTHON_VERSION}-slim-trixie AS runtime
COPY --from=build /wheels /wheels
COPY tools/imports_alone.py /imports_alone.py
RUN pip install --no-cache-dir /wheels/*.whl && python /imports_alone.py jennings py65

FROM pydeps AS test
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir --no-deps /wheels/*.whl
# Only tests and tools are copied so imports resolve to the installed wheel; coverage is
# measured here, where the native-only tests run.
COPY tests tests
COPY tools tools
COPY crates/jennings-core/src/cpu_gen.rs crates/jennings-core/src/timing_gen.rs crates/jennings-core/src/
CMD ["sh", "-c", "pytest tests -n auto --dist=worksteal -q -o faulthandler_timeout=900 --cov=jennings --cov-fail-under=85 && python tools/gen_cpu.py --check && python tools/gen_timing.py --check"]
