# Security policy

## Supported versions

| Version | Supported |
|---|---|
| 3.x | yes |
| 2.x and older | no |

## Reporting a vulnerability

**Do not open a public issue for a security problem.** Report it privately through GitHub: on the
repository's **Security** tab, press
[Report a vulnerability](https://github.com/davidamacey/OpenRingDetector/security/advisories/new).

Say what can go wrong, how to reproduce it, and the version or commit. Leave out your own passwords,
tokens, ntfy topic, addresses and camera pictures.

## What the app assumes

OpenRingDetector is for one household on a trusted network. `API_TOKEN` is the owner's sign-in, and
people added on Setup have their own token with an owner or viewer role. Without `API_TOKEN` everyone
who can reach the app can use it, whatever the roles. Do not expose the plain HTTP ports to the
internet. [The security model](docs-site/docs/operations/security.md) says who can do what and which
settings change that.

## Scope

This policy covers the code in this repository. It does not cover model weights, other projects'
libraries or images, or the network you run it on.
