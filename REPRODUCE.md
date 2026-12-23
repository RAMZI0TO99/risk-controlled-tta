# Clean-room reproduction of v0.1.1-final

This guide verifies the published release from a fresh checkout and a fresh
Python environment. It reproduces the packaged evidence and its fail-closed
gates. It does not rerun the full 320-stream GPU matrix.

## Requirements

- Windows PowerShell
- Git
- Python 3.13
- `uv`
- Network access for the release archive and Python wheels
- The external CIFAR-10 archive and OpenCLIP weight listed below

CUDA is required for a new matrix run. The packaged receipt audit and unit tests
can run on CPU.

## Immutable release values

| Item | Value |
|---|---|
| Repository | `https://github.com/RAMZI0TO99/risk-controlled-tta.git` |
| Tag | `v0.1.1-final` |
| Source commit | `36584de2c1bd90bfc6fee1dd7646fb527509f254` |
| Release archive | `final_results_scale4_2026-12-23.zip` |
| Archive SHA-256 | `ecf6f0a32a97a60c1dd5d658fedb3aeed0803b29f0b13505b0ce212295a677ef` |
| Archive size | `213148518` bytes |
| Package manifest hash | `7709aea7555b0586687d505dd040560a1f4fc22a3f8b313ce5a6d482707bb6dc` |
| Final protocol lock file SHA-256 | `d84f7174e881d98ec4ceaad2e0157e9694e28a7222991c49798172f1debfbd4f` |
| Final protocol canonical hash | `3a5247486a0c1706596ae44b1fe8f776c196313eeca899963d2c124996ada1be` |
| Development lock file SHA-256 | `8bd6d792f964fe566fb67db26938419b020bd28ecffa828ce2354a0587cbbc66` |
| Held-out lock file SHA-256 | `7c8f9d9af7dee510ee00a1832f0d1ea178649daf528b78e03e530214d846c844` |

## 1. Clone the published tag

Use `core.autocrlf=false` so source-code bytes remain stable across the clone.

```powershell
$ErrorActionPreference = 'Stop'
$work = Join-Path $PWD '.cache\clean_room_v0.1.0'
New-Item -ItemType Directory -Force -Path $work | Out-Null

$env:GIT_LFS_SKIP_SMUDGE = '1'
git -c core.autocrlf=false clone `
  --branch v0.1.1-final `
  --depth 1 `
  https://github.com/RAMZI0TO99/risk-controlled-tta.git `
  (Join-Path $work 'source')

$source = Join-Path $work 'source'
if ((git -C $source rev-parse HEAD) -ne '36584de2c1bd90bfc6fee1dd7646fb527509f254') {
    throw 'The checkout is not the released source commit.'
}
```

The repository uses Git LFS for the large archive. `GIT_LFS_SKIP_SMUDGE=1`
avoids downloading that archive during the source checkout because the next
step downloads the public release asset directly.

## 2. Download and hash the public archive

```powershell
$zip = Join-Path $work 'final_results_scale4_2026-12-23.zip'
Invoke-WebRequest `
  -Uri 'https://github.com/RAMZI0TO99/risk-controlled-tta/releases/download/v0.1.1-final/final_results_scale4_2026-12-23.zip' `
  -OutFile $zip

$actualZipHash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
if ($actualZipHash -ne 'ecf6f0a32a97a60c1dd5d658fedb3aeed0803b29f0b13505b0ce212295a677ef') {
    throw "Archive hash mismatch. Actual hash was $actualZipHash"
}
if ((Get-Item $zip).Length -ne 213148518) {
    throw 'Archive size mismatch.'
}

Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $work 'package') -Force
$package = Join-Path $work 'package\final_results_scale4_2026-12-23'
```

## 3. Verify every package file

The manifest hash is computed with `manifest_sha256` set to `null`, using sorted
compact JSON. The following checker validates that hash, all 933 listed files,
their sizes, their SHA-256 values, and the 934 archive entries.

```powershell
@'
import hashlib
import json
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
archive = Path(sys.argv[2]).resolve()
manifest = json.loads((root / "PACKAGE_MANIFEST.json").read_text(encoding="utf-8"))
expected = manifest["manifest_sha256"]
body = dict(manifest)
body["manifest_sha256"] = None
actual = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
assert actual == expected, (actual, expected)

for entry in manifest["files"]:
    path = root / entry["path"]
    assert path.is_file(), entry["path"]
    assert path.stat().st_size == entry["size"], entry["path"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == entry["sha256"], entry["path"]

with zipfile.ZipFile(archive) as handle:
    entries = [name for name in handle.namelist() if not name.endswith("/")]
assert len(entries) == len(manifest["files"]) + 1, len(entries)
print(f"PASS manifest={actual} files={len(manifest['files'])} zip_entries={len(entries)}")
'@ | Set-Content -Encoding UTF8 (Join-Path $work 'verify_package.py')
python (Join-Path $work 'verify_package.py') $package $zip
```

Expected output includes `PASS`, manifest hash
`7709aea7555b0586687d505dd040560a1f4fc22a3f8b313ce5a6d482707bb6dc`, 933
files, and 934 archive entries.

## 4. Install the tagged environment

```powershell
Set-Location $source
$env:UV_CACHE_DIR = (Join-Path $PWD '..\uv-cache')
uv sync --frozen --group dev
```

## 5. Supply the external CIFAR-10 artifact

The held-out lock requires the official CIFAR-10 Python archive. It is not
inside the release package. Obtain the archive from the official CIFAR-10
distribution at `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`, then
verify and place it at the locked path.

```powershell
$cifar = Join-Path $source 'data\raw\cifar10\cifar-10-python.tar.gz'
New-Item -ItemType Directory -Force -Path (Split-Path $cifar) | Out-Null

# Set $downloadedCifar to the file obtained from the official source.
$downloadedCifar = Join-Path $work 'cifar-10-python.tar.gz'
if ((Get-FileHash $downloadedCifar -Algorithm SHA256).Hash.ToLower() -ne '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce') {
    throw 'CIFAR-10 archive hash mismatch.'
}
Copy-Item $downloadedCifar $cifar -Force
```

The expected archive size is 170,498,071 bytes and the expected SHA-256 is
`6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`.
If the official endpoint is unavailable from the current network, obtain the
same official archive through an approved mirror and keep the hash check.

## 6. Verify the protocol line-ending attributes

The patched release pins protocol source files to LF and generated lock and
manifest files to CRLF through `.gitattributes`. The checkout now reconstructs
the recorded bytes without a manual conversion step.

```powershell
git -C $source check-attr eol -- configs/splits/eurosat_heldout_split.json
git -C $source check-attr eol -- src/rctta/provenance.py
git -C $source ls-files --eol configs/splits/eurosat_heldout_split.json src/rctta/provenance.py
```

Expected attributes are `crlf` for the split manifest and `lf` for the source
file.

## 7. Run tests and lint from the tagged source

```powershell
uv run pytest
uv run ruff check .
```

Expected result is 23 passed tests and `All checks passed!` from Ruff.

## 8. Supply and hash the locked model weight

The final development lock references this external OpenCLIP weight.

```powershell
$model = Join-Path $package '.cache\open_clip\models--timm--vit_base_patch16_clip_224.openai\snapshots\977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d\open_clip_model.safetensors'
if ((Get-FileHash $model -Algorithm SHA256).Hash.ToLower() -ne '4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f') {
    throw 'OpenCLIP model hash mismatch.'
}
```

When obtaining a fresh copy, use the OpenCLIP `ViT-B-16` `openai` checkpoint
from Hugging Face model repository `timm/vit_base_patch16_clip_224.openai/` and
preserve the locked filename and snapshot path. The expected SHA-256 is
`4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f`.

## 9. Audit the packaged receipts

Copy the verified CIFAR archive and model weight into the unpacked package at
the same paths if they are not already there. Then run the receipt audit from
the package environment.

```powershell
Set-Location $package
$env:UV_CACHE_DIR = (Join-Path $work 'uv-cache')
uv sync --frozen --group dev

uv run python scripts\audit_receipts.py `
  --receipts-root results\stress_matrix\final_scale4_repaired_protocol_v1 `
  --summary results\stress_matrix\final_scale4_repaired_protocol_v1\summary.csv `
  --output (Join-Path $work 'receipt_audit')
```

Expected output is `status: pass`, 320 parsed receipts, 320 summary rows, and
zero findings.

## 10. Run the final development gate

```powershell
uv run python -m scripts.run_final_dev_gate `
  --summary results\stress_matrix\final_scale4_repaired_protocol_v1\summary.csv `
  --output (Join-Path $work 'final_dev_gate')
```

Expected result is a pass for all 12 checks. The important safety results are
zero OOD updates, zero OOD admissions, zero OOD cache occupancy, and a maximum
gated prototype drift below `0.02`.

## 11. Re-run held-out acceptance

```powershell
uv run python -m scripts.accept_heldout `
  --receipts-root results\heldout_matrix\heldout_change_or_safe_reject_d5718181a71f `
  --output (Join-Path $work 'heldout_acceptance')
```

Expected result is 80 receipts, 80 expected receipts, no failures, and lock hash
`d5718181a71f95a01401e688cf127a8058cfd6877f204fd5439b651df5bc5ed6`.

## Verification record

The procedure was run in an isolated checkout and package directory. It
produced the following results.

| Check | Result |
|---|---|
| Published tag | `36584de2c1bd90bfc6fee1dd7646fb527509f254` |
| Archive download | HTTP 200, 213,148,518 bytes |
| Archive SHA-256 | Matches `ecf6f0a32a97a60c1dd5d658fedb3aeed0803b29f0b13505b0ce212295a677ef` |
| Package manifest | 933 files and 934 archive entries, all hashes match |
| Tagged source tests | 23 passed after supplying the locked external artifact, with no manual line-ending conversion |
| Tagged source Ruff | Passed |
| Receipt audit | Passed, 320 of 320 receipts, zero findings |
| Final development gate | Passed all 12 checks |
| Held-out acceptance | Passed 80 of 80 receipts |

## Limitations

1. The earlier v0.1.0-final tag required a manual line-ending conversion on a
   fresh Windows checkout. v0.1.1-final fixes that issue with explicit
   `.gitattributes` rules while preserving the recorded protocol hashes.
2. Raw datasets and model weights are external. The release package contains
   their required hashes and paths, but it does not redistribute those files.
3. The clean-room procedure audits the immutable receipts and gates. It does
   not rerun the full 320-stream GPU matrix.
4. The change-or-safe-rejection held-out policy was added after diagnosing the
   earlier held-out run. It is documented as a protocol repair, not as a
   preregistered confirmation.
5. The patched release reuses the byte-identical verified results archive from
   v0.1.0-final. Its archive SHA-256 remains
   `ecf6f0a32a97a60c1dd5d658fedb3aeed0803b29f0b13505b0ce212295a677ef`.
