# syntax=docker/dockerfile:1
# OpenRingDetector's PostgreSQL: the pgvector project's PostgreSQL 18 image plus VectorChord (`vchordrq` indexes on
# the frame and crop embeddings). The same image as OpenAudio's and OpenProcessor's docker/postgres/Dockerfile,
# the owner's standard. VectorChord is the maintained fork https://github.com/pgsty/vchord; its docs install
# the release .deb into your own image and mark TensorChord's images obsolete:
# https://vchord.pgsty.com/docs/vchord/getting-started/installation/
#
# The .deb depends on the distribution's postgresql-18-pgvector, which this base does not register (it
# builds pgvector from source), so only the library and extension files are unpacked and copied.
# vchord must be preloaded (`-c shared_preload_libraries=vchord,...`, set by docker-compose.yml); the
# sample configuration is edited too, so a plain `docker run` preloads it.
# No USER line: the entrypoint starts as root to own the data folder and then drops to postgres with gosu.
ARG BASE=pgvector/pgvector:0.8.7-pg18-trixie@sha256:ab49524d18df7200b74ac9a475e1db6297fc1eb57da4c214c63d10ecc4b754fa

FROM ${BASE} AS vchord
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ADD --checksum=sha256:35f311f4015b82d8f375dbb93bbe6137c75618a69bb08bfcc019226c182ed99d \
    https://github.com/pgsty/vchord/releases/download/1.5.0/postgresql-18-vchord_1.5.0-1_amd64.deb /tmp/vchord.deb
RUN mkdir /out \
    && dpkg-deb -x /tmp/vchord.deb /out \
    && test -f /out/usr/lib/postgresql/18/lib/vchord.so \
    && test -f /out/usr/share/postgresql/18/extension/vchord.control

# The base ships a gosu built with an old Go toolchain that fails the CVE gate (CVE-2025-68121). Rebuild
# the pinned release tag with a current Go, using the flags of gosu's own Dockerfile.
FROM golang:1.26-alpine@sha256:4d2cf55d41880773be5cf6ad35fbdd53d3555d44e476a7892594482eac973bbe AS gosu
ENV CGO_ENABLED=0 GOTOOLCHAIN=local
WORKDIR /src
SHELL ["/bin/ash", "-o", "pipefail", "-c"]
ADD --checksum=sha256:207a2045e890d3ca3326027c5f585733085960b401a49dbc00e3bb628c054cf8 \
    https://github.com/tianon/gosu/archive/refs/tags/1.20.tar.gz /tmp/gosu.tar.gz
RUN tar -xzf /tmp/gosu.tar.gz --strip-components=1 \
    && go build -trimpath -ldflags '-d -w' -buildvcs=false -o /out/gosu . \
    && /out/gosu nobody true

FROM ${BASE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# Debian security fixes the pinned base predates. Packages from the PostgreSQL apt repository are held, so
# the server VectorChord was built for is not replaced.
RUN dpkg-query -W -f='${Package} ${Version}\n' | awk '$2 ~ /pgdg/ {print $1}' | xargs -r apt-mark hold \
    && apt-mark showhold | grep -qx postgresql-18 \
    && apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*
COPY --from=gosu /out/gosu /usr/local/bin/gosu
COPY --from=vchord /out/usr/lib/postgresql/18/lib/ /usr/lib/postgresql/18/lib/
COPY --from=vchord /out/usr/share/postgresql/18/extension/ /usr/share/postgresql/18/extension/
RUN sed -i "s/^#shared_preload_libraries = ''/shared_preload_libraries = 'vchord'/" \
        /usr/share/postgresql/postgresql.conf.sample \
    && grep -q "^shared_preload_libraries = 'vchord'" /usr/share/postgresql/postgresql.conf.sample
LABEL org.opencontainers.image.title="open-ring-detector-postgres" \
      org.opencontainers.image.description="PostgreSQL 18 with pgvector 0.8.7 and VectorChord 1.5.0" \
      org.opencontainers.image.licenses="AGPL-3.0-only"
