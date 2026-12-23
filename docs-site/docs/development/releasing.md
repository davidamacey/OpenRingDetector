---
description: The release round, the images, the tag and the GitHub release, in that order.
---

# Releasing

A release is one commit that passed the release round, its images on Docker Hub, an annotated tag and a GitHub release. The one-line installer fetches its files from the tag and pulls the images of the same version, so push the images before the tag.

## 1. Version and changelog

Set the version in `VERSION`, `pyproject.toml`, `ring_detector/__init__.py`, both `package.json` files (then `npm install --package-lock-only` in each), `OPENRINGDETECTOR_VERSION` in `setup-openringdetector.sh`, and the tag in the installer URLs of `README.md`, [Install](../getting-started/install.md) and [Upgrading](../operations/upgrading.md). `tests/unit/test_version.py` fails when one is missed.

In `CHANGELOG.md`, move what is under "Unreleased" to a `[X.Y.Z] - YYYY-MM-DD` heading, with an "Upgrading" part for what an existing install has to do. Commit.

## 2. Release round

```bash
scripts/test/round.sh --expect-head "$(git rev-parse HEAD)"
```

It runs the hooks, the tests, the images with their scans, and a fresh install, on that commit. It needs Docker, Trivy, npm and at least 30 GB of free disk. A red tier is not run again until it passes: fix the cause, commit, and pin the new head. It never tags or pushes. Then try the app yourself.

## 3. Images

```bash
docker login
./scripts/build-push.sh
```

It builds `davidamacey/openringdetector-app`, `-gpu`, `-web` and `-postgres` one at a time, tagged with the version and `latest`, scans each with Trivy and checks what the app images hold. Nothing is pushed unless all four pass. `--no-push` only builds and scans, `--only NAME` takes one image and `--version=X.Y.Z` names another version. An accepted finding goes in `scripts/release/trivy-allowlist.txt` with its reason.

## 4. Tag and GitHub release

```bash
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin main
git push origin vX.Y.Z
gh release create vX.Y.Z --title "vX.Y.Z" --latest --notes-file notes.md
```

`notes.md` is the changelog entry of this version. Then run the one-line installer on a clean machine, or with `OPENRINGDETECTOR_DIR` set to an empty folder.
