# syntax=docker/dockerfile:1
# One image, three commands (api, query-runner, ui). What separates the services is not
# the image but what compose gives each one: keys, network and data.
ARG PYTHON_IMAGE=python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.6.3@sha256:8257f3d17fd04794feaf89d83b4ccca3b2eaa5501de9399fa53929843c0a5b55

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS build
# git is needed to fetch the tagged hmda-contract; it stays in this build stage only
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /hmda-olap-agent
# hmda-contract is pulled from its git tag (see pyproject.toml); no extra build context needed.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra ui --no-install-project --no-editable
COPY src src
RUN uv sync --frozen --no-dev --extra ui --no-editable

FROM ${PYTHON_IMAGE} AS runtime
# Base image may ship unpatched zlib/libssl/glibc (digest-pinned, rebuilds lag security fixes);
# explicit installs pull the latest security updates even when the frozen digest is older.
# pip is build-time only; its vendored urllib3/msgpack/setuptools carry open CVEs.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libzstd1 zlib1g libssl3t64 openssl openssl-provider-legacy libc6 libc-bin \
    && rm -rf /var/lib/apt/lists/* \
    && pip uninstall -y pip \
    && useradd --create-home --uid 10001 hmda && mkdir /data && chown hmda /data
COPY --from=build /opt/venv /opt/venv
ARG GIT_COMMIT=unknown
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GIT_COMMIT=${GIT_COMMIT}
WORKDIR /app
COPY runner runner
COPY ui ui
USER hmda
CMD ["uvicorn", "hmda_olap_agent.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "18000"]
