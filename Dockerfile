# syntax=docker/dockerfile:1
# One image for `ringd migrate`, `ringd worker` and `ringd api`.
# ORT=onnxruntime-gpu[cuda,cudnn] builds the variant that docker-compose.gpu.yml uses.
FROM python:3.13-slim-trixie@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534 AS build
ARG ORT=onnxruntime
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN python -m venv /venv
WORKDIR /src
COPY requirements.lock ./
# The CPU and GPU builds of ONNX Runtime are the same Python module: install exactly one.
RUN ort_version="$(sed -n 's/^onnxruntime==//p' requirements.lock)" \
 && sed -i '/^onnxruntime==/d' requirements.lock \
 && /venv/bin/pip install --no-deps -r requirements.lock \
 && /venv/bin/pip install "${ORT}==${ort_version}" \
 && /venv/bin/pip uninstall --yes pip

FROM python:3.13-slim-trixie@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534 AS runtime
# Nothing installs at run time, and pip's vendored copies of urllib3, msgpack and setuptools are what
# the image scan finds.
RUN python -m pip uninstall --yes pip \
 && useradd --uid 1000 --create-home ring
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app
COPY --from=build /venv /venv
WORKDIR /app
COPY alembic.ini ./
COPY alembic ./alembic
COPY ring_detector ./ring_detector
USER 1000
# The two small plate models (10 MB), so that nothing is downloaded at run time. fast-alpr fetches them
# itself, from its libraries' own GitHub release URLs: the library versions are locked, the files have no
# checksum of ours.
RUN python -c "from ring_detector.vision.plates import PlateReader; PlateReader()" \
 && chmod 755 /home/ring /home/ring/.cache  # APP_UID may be another user, who has to read them
LABEL org.opencontainers.image.title="openringdetector-app" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"
ENTRYPOINT ["python", "-m", "ring_detector.cli"]
CMD ["api", "--host", "0.0.0.0"]
