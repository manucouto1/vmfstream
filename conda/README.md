# conda-forge

conda-forge does not take uploads from this repository's CI: a package lives in its own feedstock repository
(`conda-forge/vmfstream-feedstock`), built and published by conda-forge. The feedstock is created once, through a pull
request to `conda-forge/staged-recipes`, and from then on follows PyPI by itself.

## First time (after the first final release is on PyPI)

1. Take the version and the sdist's SHA256 from PyPI:
   `curl -sL https://files.pythonhosted.org/packages/source/v/vmfstream/vmfstream-X.Y.Z.tar.gz | sha256sum`
2. Fork `conda-forge/staged-recipes`, copy `conda/recipe.yaml` to `recipes/vmfstream/recipe.yaml`, set `version` and
   `sha256`, and open the pull request. Follow its checklist; the recipe follows the v1 format staged-recipes asks for.
3. When it is merged, conda-forge creates `conda-forge/vmfstream-feedstock` with you as maintainer.

## Every later release

Tag a release here (see the release workflow). When the new version reaches PyPI, conda-forge's bot opens a pull
request on the feedstock with the new version and SHA256; its CI builds and tests the package. Merging that pull
request publishes it on conda-forge. To merge it without intervention when the CI passes, add to the feedstock's
`conda-forge.yml`:

```yaml
bot:
  automerge: true
```

If the dependencies change in `pyproject.toml`, change them in the feedstock's recipe in the same pull request: the bot
updates version and hash, not requirements.
