# Releasing

Publishing a GitHub Release for a `v*` tag triggers [the PyPI workflow](.github/workflows/publish.yml).
It builds and checks the wheel and source distribution, then publishes both with
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/) and signed attestations.

## Prerequisites

- You have push access to `vladiliescu/zipcoil`.
- The GitHub environment `pypi` allows deployments only from tags matching `v*`.
- [Zipcoil's trusted publisher on PyPI](https://pypi.org/manage/project/zipcoil/settings/publishing/)
  specifies `vladiliescu/zipcoil`, workflow `publish.yml`, and environment `pypi`.
- Your branch is up to date and CI is green.

## Steps

1. Update the version in `pyproject.toml`.
2. Commit the version bump and push it to `main`.
3. Wait for the test workflow to pass.
4. Create and push a tag using the `vX.Y.Z` format.
5. Publish a GitHub Release for that tag.
6. Confirm that the `publish` job in `Publish to PyPI` succeeds.
7. On [PyPI](https://pypi.org/project/zipcoil/), check both files for a publish attestation
   from `vladiliescu/zipcoil` at the release commit.

## Example

```bash
git add pyproject.toml
git commit -m "build: bump version to 0.3.0"
git push origin main

git tag v0.3.0
git push origin v0.3.0
```

Then publish the `v0.3.0` GitHub Release.

## Notes

- The package version comes from `pyproject.toml`. Do not tag or publish without bumping it first.
- A manual run (`workflow_dispatch`) on a branch only builds and checks the package.
  A manual run on a `v*` tag also publishes to PyPI.
