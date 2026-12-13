# Releasing openIRM

[Python CI](../.github/workflows/ci.yml) builds and checks the package on
pushes and pull requests. [Publish Python distributions](../.github/workflows/release.yml)
calls the same checks before uploading the two files from that run.
Only the upload jobs can request an OpenID Connect identity token.
They download the checked artifact without checking out or rebuilding code.

| Trigger | Destination |
| --- | --- |
| Push, tag push, pull request or merge | CI only |
| Manual run with the default inputs | CI only |
| Manual run on `main` with `testpypi` selected | TestPyPI |
| Published stable GitHub release with a matching tag on a commit in `main` | PyPI |
| Draft or prerelease | No upload |

## One-time setup

1. In [GitHub environments](https://github.com/catPleb26/openIRM/settings/environments),
   create `pypi` and optionally `testpypi`. Restrict `pypi` to release tags
   matching `v*` and `testpypi` to the `main` branch. Consider requiring a
   maintainer review before production deployment.
2. Sign in to the intended project owner's account on each index and
   register GitHub as a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
   Use the fields below. The workflow filename is case sensitive.
   For an existing project, configure publishing in its project settings.

| Field | [PyPI](https://pypi.org/manage/account/publishing/) | [TestPyPI](https://test.pypi.org/manage/account/publishing/) |
| --- | --- | --- |
| Project name | `openirm` | `openirm` |
| Owner | `catPleb26` | `catPleb26` |
| Repository | `openIRM` | `openIRM` |
| Workflow name | `release.yml` | `release.yml` |
| Environment | `pypi` | `testpypi` |

The first successful upload creates the project. Pending publishers do
not reserve names. The two indexes have separate accounts and permissions.
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
uses short-lived credentials. No PyPI password or API token is needed in GitHub.

## Build and check locally

Use Python 3.11+ for the archive checker, which reads TOML with the
standard library. Installed openIRM supports Python 3.10+. Start from
a clean checkout with an active development environment. The commands
below use a new temporary directory so old builds cannot enter the upload.

```sh
python -m pip install build twine
out=$(mktemp -d)
python -m build --outdir "$out/dist"
python -m twine check --strict "$out"/dist/*
python tools/check_dist.py "$out/dist" --tag v2.0.0
python -m venv "$out/venv"
"$out/venv/bin/python" -m pip install "$out"/dist/*.whl
"$out/venv/bin/python" -m pip check
check="$PWD/tools/check_wheel.py"
(cd "$out" && "$out/venv/bin/python" -I "$check")
```

In Windows PowerShell, use

```powershell
python -m pip install build twine
$out = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
python -m build --outdir "$out\dist"
$files = (Get-ChildItem "$out\dist" -File).FullName
python -m twine check --strict $files
python tools/check_dist.py "$out\dist" --tag v2.0.0
python -m venv "$out\venv"
$python = "$out\venv\Scripts\python.exe"
$wheel = (Get-ChildItem "$out\dist" -Filter *.whl).FullName
& $python -m pip install $wheel
& $python -m pip check
$check = (Resolve-Path tools/check_wheel.py).Path
Push-Location $out
try { & $python -I $check } finally { Pop-Location }
```

The build produces a source distribution and then builds the wheel from
that archive. The [archive checker](../tools/check_dist.py) compares code
and data with the checkout and applies a conservative 100,000,000-byte
limit to each file. Monitor [PyPI storage limits](https://docs.pypi.org/project-management/storage-limits/)
as the bundled history grows. The [wheel check](../tools/check_wheel.py)
runs the installed CLI, loads every annual archive, checks accounting
identities and runs a small nested calculation. CI uses the same wheel on
Linux with Python 3.10 and on Windows and macOS with Python 3.14.
The full test suite and both capital checks run on Linux with Python 3.14.

## Release procedure

1. Set the version in [pyproject.toml](../pyproject.toml), update the
   [changelog](../CHANGELOG.md), [PyPI overview](PYPI.md) and versioned
   installation examples, and merge the reviewed changes into `main`.
   Confirm all CI checks passed. Use fresh output names after upgrades
   because checkpoints record the package version and code fingerprint.
2. For a rehearsal, open [Publish Python distributions](https://github.com/catPleb26/openIRM/actions/workflows/release.yml)
   and select **Run workflow** from `main`. Leave `testpypi` unchecked
   for a dry run. Checking it uploads to TestPyPI after verification.
   Check the test project page and both files. Use a fresh version for
   each upload to the same index.
3. When ready, [create a GitHub release](https://github.com/catPleb26/openIRM/releases/new)
   for the reviewed commit on `main` and publish it with the tag `v2.0.0`.
   For future releases use `vMAJOR.MINOR.PATCH` matching the package version.
   The release run verifies commit ancestry and tag, runs tests and both
   capital checks, and installs the wheel on all three platforms. Approve
   the environment if configured. CI artifacts are retained for one day.
4. Verify both files on PyPI. From outside the checkout in a fresh virtual
   environment, run

   ```sh
   python -m pip install "openirm==2.0.0"
   python -m pip check
   python -m openirm --version
   openirm scr --trading-day 2022-10-15 --n-outer 2 --n-inner 8 --n-ac0 32
   ```

If publishing fails, inspect the job and the index before retrying.
If no files were uploaded, fix the publisher configuration and rerun
the failed job while its artifacts are available. For a code change or
an already published version, prepare a new patch release. Never move a
published tag or silently skip conflicting files.
