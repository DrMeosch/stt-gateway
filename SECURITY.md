# Security policy

## Supported versions

Only the latest images are supported: `ghcr.io/drmeosch/stt-gateway:cpu` and `:cuda`, built from the latest
commit of `main`. Fixes are not backported to older images or tags; update to the latest image.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub's private vulnerability reporting: on the repository's
**Security** tab, choose **Report a vulnerability**. Do not open a public issue or pull request for a vulnerability.

Include what is affected (the image tag or commit), how to reproduce it, and what an attacker gains. You will get an
answer when the report has been read; this is a spare-time project, so there is no guaranteed response time.

## Scope

The gateway has no authentication by design and must run behind an authenticating proxy, inside a trusted network
(see [Security in the README](README.md#security)). Reports that it can be used without credentials when exposed
directly, that it serves two requests at a time at most, or that it accepts uploads of any size describe documented behaviour,
not vulnerabilities. Reports about code that runs on an upload (ffmpeg, the speech engine, the gateway itself) are
welcome, as are reports about the images' contents.
