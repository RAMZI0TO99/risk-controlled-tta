# Clean-room reproduction of v0.3.1

This guide verifies the public v0.3.1 maintenance package from the published
tag and GitHub asset. It replays the package manifest, the line-ending policy,
the CIFAR-100 artifact hash, the held-out receipt audit, the protocol tests,
and Ruff. It does not rerun the GPU evaluation matrix.

## Immutable values

| Item | Value |
| --- | --- |
| Repository | `https://github.com/RAMZI0TO99/risk-controlled-tta.git` |
| Tag commit | `458c468e8d01c3d287fad7823b58adb864a422a9` |
| Source tag commit | `2dddf41d20ced541d51cd912c39167768a087453` |
| Release URL | `https://github.com/RAMZI0TO99/risk-controlled-tta/releases/tag/v0.3.1` |
| Asset | `v0.3.1_heldout_cifar100_maintenance_2026-12-26.zip` |
| Asset size | `643216817` bytes |
| Asset SHA-256 | `738442f55c9ec35af4781c1720db663a9700b4d50b5c8d33501df93af91fc79c` |
| Manifest canonical SHA-256 | `bef0e8ea6ef26d0db16e814e14e46bf6171c92ebeb4c6076c1fbd6c266d7664c` |
| Held-out lock canonical SHA-256 | `2b742ac0e3573ecbf84ef8990ceccdc1a6eb21356ed708cae36e8850a4531f2f` |
| CIFAR-100 archive SHA-256 | `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7` |

## Requirements

- Windows PowerShell 5.1 or PowerShell 7+
- Git, Git LFS, Python 3.13, and `uv`
- Network access to GitHub and the CIFAR-100 source archive
- About 3.1 GiB for the locked Torch environment on the first `uv sync`

The release package excludes raw datasets and model weights. The CIFAR-100
archive must be materialized separately and verified before the artifact-
dependent test and audit.

## 1. Clone the published tag

```powershell
$ErrorActionPreference = 'Stop'
$work = Join-Path $PWD '.cache\clean_room_v0.3.1'
New-Item -ItemType Directory -Force -Path $work | Out-Null

$env:GIT_LFS_SKIP_SMUDGE = '1'
$source = Join-Path $work 'source'
git -c core.autocrlf=false clone --branch v0.3.1 --depth 1 `
  https://github.com/RAMZI0TO99/risk-controlled-tta.git $source
if ($LASTEXITCODE -ne 0) { throw 'git clone failed' }

$head = (git -C $source rev-parse HEAD).Trim()
if ($head -ne '458c468e8d01c3d287fad7823b58adb864a422a9') {
    throw "Unexpected v0.3.1 checkout commit: $head"
}

git -C $source check-attr eol -- `
  configs/splits/eurosat_heldout_split.json src/rctta/provenance.py
```

The split JSON should report `crlf`. The Python source should report `lf`.

## 2. Download and hash the public package

```powershell
$zip = Join-Path $work 'v0.3.1_heldout_cifar100_maintenance_2026-12-26.zip'
$url = 'https://github.com/RAMZI0TO99/risk-controlled-tta/releases/download/v0.3.1/v0.3.1_heldout_cifar100_maintenance_2026-12-26.zip'
curl.exe -L --fail --retry 3 --retry-delay 3 -o $zip $url

$hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
$size = (Get-Item $zip).Length
if ($hash -ne '738442f55c9ec35af4781c1720db663a9700b4d50b5c8d33501df93af91fc79c') {
    throw "Asset SHA-256 mismatch: $hash"
}
if ($size -ne 643216817) { throw "Asset size mismatch: $size" }
```

## 3. Extract and verify the manifest

```powershell
$extract = Join-Path $work 'unpacked'
New-Item -ItemType Directory -Force -Path $extract | Out-Null
Expand-Archive -LiteralPath $zip -DestinationPath $extract
$package = Join-Path $extract 'v0.3.1_heldout_cifar100_maintenance_2026-12-26'
Push-Location $package
try {
    @'
from pathlib import Path
import hashlib
import json

root = Path.cwd()
manifest = json.loads((root / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
body = dict(manifest)
body["manifest_sha256"] = None
actual = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
assert actual == "bef0e8ea6ef26d0db16e814e14e46bf6171c92ebeb4c6076c1fbd6c266d7664c"
for item in manifest["files"]:
    path = root / item["path"]
    data = path.read_bytes()
    assert len(data) == item["size"]
    assert hashlib.sha256(data).hexdigest() == item["sha256"]
print(f"manifest pass: {len(manifest['files'])} files")
'@ | uv run python -
} finally {
    Pop-Location
}
```

The package contains 274 manifest files and 275 ZIP entries. The builder
rejects duplicate entries, unsafe paths, symlinks, and byte or hash mismatches.

## 4. Materialize CIFAR-100

The pinned source URL is
`https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz`.

```powershell
$data = Join-Path $package 'data\raw\cifar100'
New-Item -ItemType Directory -Force -Path $data | Out-Null
$archive = Join-Path $data 'cifar-100-python.tar.gz'
curl.exe -L --fail --retry 3 --retry-delay 3 `
  -o $archive https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz

$hash = (Get-FileHash $archive -Algorithm SHA256).Hash.ToLower()
if ($hash -ne '85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7') {
    throw "CIFAR-100 SHA-256 mismatch: $hash"
}
tar -xzf $archive -C $data
if (-not (Test-Path (Join-Path $data 'cifar-100-python\test'))) {
    throw 'CIFAR-100 extraction is incomplete'
}
```

## 5. Install and replay the checks

From the extracted package directory, install the locked development group and
run the package checks.

```powershell
Push-Location $package
try {
    uv sync --frozen --group dev
    $env:PYTHONPATH = 'src;.'
    uv lock --check
    uv run pytest -q tests/test_v03_protocol.py -rs
    uv run ruff check .

    uv run python scripts/audit_v03_heldout.py `
      --receipts-root results/heldout_matrix/heldout_v0.3.1_cifar100_maintenance_6df9c3087a70/eurosat `
      --summary results/heldout_matrix/heldout_v0.3.1_cifar100_maintenance_6df9c3087a70/summary.csv `
      --paired-intervals results/heldout_matrix/heldout_v0.3.1_cifar100_maintenance_6df9c3087a70/paired_intervals.json `
      --output results/heldout_matrix/heldout_v0.3.1_cifar100_maintenance_6df9c3087a70/heldout_audit_replay.json
} finally {
    Pop-Location
}
```

Expected results are 5 passing protocol tests, a clean Ruff run, and an audit
with `80/80` receipts, `48` paired intervals, `8/8` checks, and 0 errors.
The audit must report zero gated OOD updates, admissions, and cache occupancy.

## Evidence boundary

The package retains the existing 80 receipts and 48 paired intervals generated
at commit `6df9c3087a70dbedbffcd1a9c72b484ef09861b7`. v0.3.1 restamps lock and
code provenance after the line-ending repair. It does not rerun model
inference or change the held-out metrics. A fresh dependency install may be
large and is an environment setup step. It is separate from the evidence
audit itself.
