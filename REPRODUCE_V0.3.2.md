# Reproduce the corrected v0.3 maintenance package

Use [v0.3.2](https://github.com/RAMZI0TO99/risk-controlled-tta/releases/tag/v0.3.2)
for standalone replay. The earlier v0.3.1 ZIP omits six Python files,
including `__init__.py`, `protocol.py` and `splits.py`. In an editable
installation Python can silently load those modules from another checkout.
The corrected ZIP contains all 20 source files from the v0.3.2 tag.

This guide supplies the final hashes and corrects the result path in the
guide embedded in the published ZIP. Both versions use the v0.3.1 lock
and the original v0.3.1 maintenance directory. The 80 receipts and 48
intervals come from the same evaluation at
`6df9c3087a70dbedbffcd1a9c72b484ef09861b7`.

## Get the verified files

Use PowerShell 7.4 or later with Git, curl, uv and Python 3.13. Run the
blocks in the same shell. Use a new folder for each replay. The archive
excludes weights and raw datasets. Only the verified CIFAR-100 archive is
needed for the receipt checks.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repo = 'https://github.com/RAMZI0TO99/risk-controlled-tta'
$tag = git ls-remote "$repo.git" 'refs/tags/v0.3.2^{}'
if (($tag -split '\s+')[0] -ne '9faf20cdca6d721fc11ee9dc60e20cb6f1d2dd1a') {
    throw 'Unexpected v0.3.2 commit'
}
$work = New-Item -ItemType Directory -Path (Join-Path $PWD ('replay-' + [guid]::NewGuid()))
$name = 'v0.3.2_heldout_cifar100_maintenance_2026-12-26'
$zip = Join-Path $work "$name.zip"
curl.exe --fail --location --retry 3 -o $zip "$repo/releases/download/v0.3.2/$name.zip"
if ((Get-Item $zip).Length -ne 643232891 -or
    (Get-FileHash $zip -Algorithm SHA256).Hash -ne '9f43b1cede297b75f47ff2f295e4ba4f3cfa3a7dfad65c9ce6489fe363b1dbfa') {
    throw 'Unexpected v0.3.2 archive'
}
Expand-Archive -LiteralPath $zip -DestinationPath $work
$package = Join-Path $work $name
$data = New-Item -ItemType Directory -Path (Join-Path $package 'data/raw/cifar100') -Force
$archive = Join-Path $data 'cifar-100-python.tar.gz'
curl.exe --fail --location --retry 3 -o $archive 'https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz'
if ((Get-FileHash $archive -Algorithm SHA256).Hash -ne '85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7') {
    throw 'Unexpected CIFAR-100 archive'
}
tar -xzf $archive -C $data
```

## Verify the extracted package

The first environment installation may download several gigabytes of
dependencies. Run the checks from the extracted package with both its
source directory and its scripts on the import path.

```powershell
$previousPath = $env:PYTHONPATH
Push-Location $package
try {
    $env:PYTHONPATH = 'src;.'
    uv sync --frozen --group dev
    uv lock --check
    @'
from pathlib import Path
import sys
import rctta
from scripts.build_v03_release_package import verify_package

root = Path.cwd().resolve()
assert Path(rctta.__file__).resolve().is_relative_to(root / "src")
report = verify_package(root, Path(sys.argv[1]), root.name)
assert report["manifest_sha256"] == "59b170f91fff951a6d98e43b363ace0d463682d125808cf3b14cdff342815f04"
assert (report["file_count"], report["zip_entry_count"]) == (283, 284)
print(report)
'@ | uv run --frozen python - $zip
    uv run --frozen python -m pytest -q tests
    uv run --frozen ruff check .
    $matrix = 'results/heldout_matrix/heldout_v0.3.1_cifar100_maintenance_6df9c3087a70'
    uv run --frozen python scripts/audit_v03_heldout.py `
        --receipts-root "$matrix/eurosat" `
        --summary "$matrix/summary.csv" `
        --paired-intervals "$matrix/paired_intervals.json" `
        --output (Join-Path $work 'heldout_replay.json')
    $report = Get-Content (Join-Path $work 'heldout_replay.json') -Raw | ConvertFrom-Json
    if ($report.status -ne 'pass' -or $report.receipt_count -ne 80 -or
        $report.paired_interval_count -ne 48 -or $report.checks.Count -ne 8 -or
        $report.errors.Count -ne 0) { throw 'Unexpected audit result' }
} finally {
    Pop-Location
    $env:PYTHONPATH = $previousPath
}
```

Expect six passing tests, a clean Ruff check, 80 receipts, 48 paired
intervals and eight passing audit checks. This verifies the packaged
evidence without running model inference.
