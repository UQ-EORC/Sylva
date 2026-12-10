# Releasing

Sylva is published in two places under one version number:

| Registry | Package | What it is | Install |
|---|---|---|---|
| PyPI | `sylva-rs` | Python package `sylva` with the compiled core | `pip install sylva-rs` |
| crates.io | `sylva-rs` | the Rust library (`use sylva_rs::...`) | `cargo add sylva-rs` |
| crates.io | `sylva-cli` | the `sylva` binary without Python | `cargo install sylva-cli` |

`sylva-py` (the PyO3 bindings) is marked `publish = false`: it reaches users
only inside the wheels.

The PyPI *distribution* is `sylva-rs` but the *import* is `sylva`. An unrelated
project already owns the name `sylva` on PyPI; it also installs a top-level
`sylva` package, so the two cannot share an environment.

## Before every release

- Regenerate the licences of the compiled dependencies and commit the
  result if it changed: `python scripts/third_party_licenses.py` (writes
  `THIRD_PARTY_LICENSES.md`, which the wheels carry).
- If code was written with another project's source as the reference since
  the last release, check that `THIRD_PARTY_NOTICES.md` and the header of
  the file say so, with that project's copyright and licence.

## One-time setup

Both registries use trusted publishing (OpenID Connect from GitHub Actions), so
no API tokens are stored in the repository.

1. **PyPI.** On <https://pypi.org/manage/account/publishing/> add a *pending
   publisher*: project `sylva-rs`, owner `UQ-EORC`, repository `Sylva`,
   workflow `release.yml`, environment `pypi`. The first release creates the
   project.
2. **crates.io.** Trusted publishing can only be switched on for a crate that
   exists, so the first version is published by hand (done for both crates:
   version 0.1.0, which is why releases start at 0.2.0):

    ```bash
    cargo login                      # token from https://crates.io/settings/tokens
    cargo publish -p sylva-rs
    cargo publish -p sylva-cli       # after sylva-rs is indexed
    ```

    Then, in each crate's settings on crates.io, add a trusted publisher:
    repository `UQ-EORC/Sylva`, workflow `release.yml`, environment
    `crates-io`.
3. **GitHub.** Create the environments `pypi` and `crates-io` (Settings →
   Environments); add yourself as a required reviewer if releases should wait
   for approval.

A crates.io release is permanent: versions can be yanked but never deleted or
replaced, and the name is claimed for good. PyPI is the same in practice.

## Cutting a release

1. Set the version in `Cargo.toml` (`[workspace.package]`), in `pyproject.toml`,
   in the `sylva-rs` dependency of `crates/sylva-cli/Cargo.toml` and in
   `CITATION.cff` (version and date); run `cargo check` so `Cargo.lock`
   follows.
2. Check locally:

    ```bash
    cargo test --release -p sylva-rs && pytest
    cargo publish --dry-run -p sylva-rs
    maturin sdist -o dist && maturin build --release -o dist && twine check dist/*   # pip install twine
    ```

3. Commit, tag and push: `git tag vX.Y.Z && git push origin main vX.Y.Z`.
4. When the `release` workflow has published, create the GitHub release
   (`gh release create vX.Y.Z --title "Sylva X.Y.Z" --notes-file NOTES.md`,
   with the changes since the last release as in the earlier ones). Zenodo
   archives GitHub releases, not tags, and mints the version DOI within
   minutes; `.zenodo.json` supplies the metadata.
5. Record that DOI in `CITATION.cff` (`doi` and the `identifiers` list), and
   bump the version and DOI of the citation in `README.md` and `docs/index.md`.
6. Publishing the GitHub release starts the `gui` workflow, which attaches
   the binaries of the desktop viewer to it some twenty minutes later; check
   that the five archives and the file of sums are there.

The `release` workflow then tests, checks that the tag matches both version
numbers, builds abi3 wheels (one per platform serves every Python ≥ 3.10) for
Linux x86-64 / aarch64 (manylinux2014), macOS x86-64 / arm64 and Windows x86-64
plus an sdist, and publishes to PyPI and crates.io. Running the workflow by
hand (*Run workflow*) builds everything without publishing, which is the way
to try a platform before tagging. The same tag also runs the `container`
workflow, which pushes `ghcr.io/uq-eorc/sylva:X.Y.Z`.

The `gui` workflow builds `sylva-gui` for the same five platforms when the
GitHub release is published, tests it, packs the binary with `LICENSE`,
`THIRD_PARTY_NOTICES.md`, `THIRD_PARTY_LICENSES.md` and the viewer's README
as `sylva-gui-X.Y.Z-<target>.tar.gz` (`.zip` for Windows), and attaches the
archives to the release with `sylva-gui-X.Y.Z-SHA256SUMS.txt`. The viewer is
not on crates.io, so the archives are how it is had without a Rust
toolchain. Run by hand it builds the archives as artifacts of the run
without attaching them, which is the way to try a platform before a release;
run by hand with the tag of an existing release it attaches them there (to
add the viewer to an earlier release, or to build it again). The tag must
match the version in `Cargo.toml`.

`THIRD_PARTY_LICENSES.md` must cover the viewer's crates too: it is what
accompanies the binaries. Run `python scripts/third_party_licenses.py` after
any change of dependencies, the viewer's among them.

## Notes

- The viewer's binaries are not signed. macOS marks a downloaded binary as
  quarantined (`xattr -d com.apple.quarantine sylva-gui` lifts it) and
  Windows SmartScreen asks before the first run. The Linux binaries need
  glibc 2.35 or later (Ubuntu 22.04, Debian 12, Fedora 36) and find the
  window system (X11 or Wayland) and the graphics driver (Vulkan or OpenGL)
  on the machine they run on.

- Reading RIEGL `.rxp` needs RiVLib and `.rdbx` the RDB SDK's `librdb` at run
  time; both are loaded dynamically, so the wheels carry no RIEGL code and
  build without them.
- docs.rs builds the crate documentation automatically after each crates.io
  release.
- The documentation is published at <https://uq-eorc.github.io/Sylva/> from
  the `gh-pages` branch by the `docs` workflow.
