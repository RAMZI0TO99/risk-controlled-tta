# Clean-room reproduction of v0.2.0-final

This guide verifies the `v0.2.0-final` release from a fresh checkout and a
fresh Python environment. It reproduces all packaged evidence and replays all
four fail-closed auditors (`audit_receipts`, `run_final_dev_gate`,
`accept_heldout`, and `verify_release_integrity --verify-final-lock`) without
rerunning the 400-stream GPU matrices.

## Requirements

- Windows PowerShell 5.1 (or PowerShell 7+)
- Git and Git LFS
- Python 3.13
- `uv`
- Network access for the release archive and Python wheels (note: `uv.lock`
  targets Python 3.13 / `cp313` on Windows `win_amd64` and Linux
  `manylinux_2_28_{x86_64,aarch64}` with `pytorch-cu128` wheels totaling ~3.1
  GiB on first download; on macOS or other CPU-only platforms, install CPU
  PyTorch wheels without `--frozen` to replay CPU audits)
- External CIFAR-10 archive and OpenCLIP model weight (sources and hashes
  pinned below)

CUDA is required only for a full GPU matrix rerun. Clean-room package
verification, tests, lint, and all four fail-closed audits run on CPU.

## Immutable v0.2.0-final protocol values

Inside the frozen `v0.2.0-final` tag (`89ba93ccdb3a3b00c3f52ad2a9a54d4a3d3570bb`),
packaged markdown omitted self-referential commit and archive digests to avoid
circular hashing. On `main` (post-release documentation ahead of the frozen
tag), all published digests are listed below; Step 1 clones `--branch v0.2.0-final`
so Step 3's byte-for-byte tracked-file check matches the packaged files inside
`final_results_v0.2.0_scale4_2026-12-23.zip` identically.

| Item | Value |
|---|---|
| Repository | `https://github.com/RAMZI0TO99/risk-controlled-tta.git` |
| Tag | `v0.2.0-final` (annotated tag `d34cf1e702c10557a33634eacf3bd337c8904407` -> commit `89ba93ccdb3a3b00c3f52ad2a9a54d4a3d3570bb`) |
| Receipt-generating source commit | `d027a3b70687c217f55a6db780fa92e8f6f0b576` (`git_dirty: false`) |
| Release archive | `final_results_v0.2.0_scale4_2026-12-23.zip` |
| Release archive SHA-256 | `bf879060c8116aa7e36a435a5567ddee8fcc27866baf19a8e6400b353ea92054` (`252,669,876` bytes) |
| Package manifest canonical SHA-256 | `3e17e8bd7380ae965107421ad6f0ac3d184d44362bc6227eedb5b055ae894d51` (`944` files / `945` ZIP entries) |
| Final protocol lock file SHA-256 | `e6e6eb6a38a76eecc98c37a5ae27feb33ed2f7b71581a8735f28b8f0f3aea950` |
| Final protocol canonical hash | `899d39077e1411120a5357b2094114002a2733d373a06ff335c5b86d1ad0af90` |
| Development lock file SHA-256 | `64548da3857524611c125f8a5f8a23c27fe2995b65125318cf42adb5b266b657` |
| Development lock canonical hash | `6be55e736b1a8f037b62bed0e8c76ba6815f1ceb1743009eb4a0fcc7e3efb828` |
| Held-out lock file SHA-256 | `54c2fed48b895bf079a66a5bf10383dab596014341c2021e1ffcb02b3dcccd6f` |
| Held-out lock canonical hash | `ae50615446d36f291498235383fd392b40f8c43fc03c72837eb058333777207c` |
| Final development gate JSON SHA-256 | `de9daddf11aac8bfb607114faad913f7802888096718fbe2772edd031d39683a` |
| Deep integrity audit JSON SHA-256 | `7b1db26dd737626fdb9f5a96404cb88bf3e344de0b9411ee4f99d87cb62d38f5` |
| OpenCLIP `ViT-B-16` safetensors SHA-256 | `4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f` |
| CIFAR-10 `cifar-10-python.tar.gz` SHA-256 | `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` |

## 1. Clone the published tag and verify line endings

Clone `v0.2.0-final` with `GIT_LFS_SKIP_SMUDGE=1` so the release ZIP is fetched
explicitly from the public release asset in Step 2 while the Git LFS pointer
remains inspectable for independent SHA-256 and size verification.

```powershell
$ErrorActionPreference = 'Stop'
$work = Join-Path $PWD '.cache\clean_room_v0.2.0'
New-Item -ItemType Directory -Force -Path $work | Out-Null

$env:GIT_LFS_SKIP_SMUDGE = '1'
git -c core.autocrlf=false clone `
  --branch v0.2.0-final `
  --depth 1 `
  https://github.com/RAMZI0TO99/risk-controlled-tta.git `
  (Join-Path $work 'source')
if ($LASTEXITCODE -ne 0) { throw 'git clone failed.' }

$source = Join-Path $work 'source'
$taggedCommit = git -C $source rev-parse 'v0.2.0-final^{commit}'
if ($LASTEXITCODE -ne 0) { throw 'git rev-parse tag failed.' }
$headCommit = git -C $source rev-parse HEAD
if ($headCommit -ne $taggedCommit) {
    throw "Checkout HEAD ($headCommit) does not match tag v0.2.0-final ($taggedCommit)."
}

# Verify tracked protocol locks match the published file SHA-256 values
$expectedLocks = @{
    'configs\final_protocol_lock.yaml'     = 'e6e6eb6a38a76eecc98c37a5ae27feb33ed2f7b71581a8735f28b8f0f3aea950'
    'configs\evaluation_lock.yaml'         = '64548da3857524611c125f8a5f8a23c27fe2995b65125318cf42adb5b266b657'
    'configs\heldout_evaluation_lock.yaml' = '54c2fed48b895bf079a66a5bf10383dab596014341c2021e1ffcb02b3dcccd6f'
}
foreach ($rel in $expectedLocks.Keys) {
    $actual = (Get-FileHash (Join-Path $source $rel) -Algorithm SHA256).Hash.ToLower()
    if ($actual -ne $expectedLocks[$rel]) {
        throw "Lock hash mismatch for $rel : $actual"
    }
}

# Verify .gitattributes line-ending pinning
git -C $source check-attr eol -- configs/splits/eurosat_heldout_split.json src/rctta/provenance.py
```

Expected attributes are `crlf` for `configs/*.yaml`, `configs/**/*.yaml`,
`configs/*.json`, and `configs/**/*.json`; `lf` for `*.py`, `*.md`, `*.toml`,
`.gitattributes`, `.gitignore`, `LICENSE`, and `uv.lock`; and Git LFS (`-text`)
for `artifacts/*.zip`. Cloning `--branch v0.2.0-final` with
`core.autocrlf=true` produces byte-identical tracked files (`89ba93cc...`)
without any manual line-ending conversion.

## 2. Download and hash the public archive against the Git LFS pointer

Read the expected SHA-256 and byte size directly from the tagged Git LFS
pointer file (`artifacts/final_results_v0.2.0_scale4_2026-12-23.zip`) and
compare against the downloaded GitHub Release asset.

```powershell
$pointerLines = Get-Content (Join-Path $source 'artifacts\final_results_v0.2.0_scale4_2026-12-23.zip')
$expectedZipHash = (($pointerLines | Where-Object { $_ -like 'oid sha256:*' }) -replace '^oid sha256:', '').Trim()
$expectedZipSize = [int64]((($pointerLines | Where-Object { $_ -like 'size *' }) -replace '^size ', '').Trim())
if (-not $expectedZipHash -or $expectedZipSize -le 0) {
    throw 'Could not parse Git LFS pointer metadata for v0.2.0 archive.'
}

$zip = Join-Path $work 'final_results_v0.2.0_scale4_2026-12-23.zip'
$ProgressPreference = 'SilentlyContinue'
Invoke-WebRequest `
  -Uri 'https://github.com/RAMZI0TO99/risk-controlled-tta/releases/download/v0.2.0-final/final_results_v0.2.0_scale4_2026-12-23.zip' `
  -OutFile $zip

$actualZipHash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
if ($actualZipHash -ne $expectedZipHash) {
    throw "Archive SHA-256 mismatch. Expected $expectedZipHash, got $actualZipHash"
}
if ((Get-Item $zip).Length -ne $expectedZipSize) {
    throw "Archive size mismatch. Expected $expectedZipSize, got $((Get-Item $zip).Length)"
}

Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $work 'package') -Force
$package = Join-Path $work 'package\final_results_v0.2.0_scale4_2026-12-23'
```

## 3. Install the tagged environment and verify every package file

Sync the pinned `uv.lock` environment inside `$source` (note: first-time sync
downloads PyTorch `2.7.0+cu128` wheels, ~3.1 GiB), then run the BOM-free
verifier using `uv run python`. The verifier checks Zip central-directory
safety (zero duplicates, zero symlinks, zero path traversal, zero drive/colon
or absolute paths), `is_relative_to` containment, `PACKAGE_MANIFEST.json`
self-hash, 100% of listed file sizes and SHA-256s, and byte-identity between
packaged tracked files and the checked-out `v0.2.0-final` tag.

```powershell
Set-Location $source
$env:UV_CACHE_DIR = Join-Path $work 'uv-cache'
uv sync --frozen --group dev
if ($LASTEXITCODE -ne 0) { throw 'uv sync failed in tagged source.' }

$verifierScript = @'
import hashlib
import json
import stat
import sys
import zipfile
from pathlib import Path

pkg_root = Path(sys.argv[1]).resolve()
archive = Path(sys.argv[2]).resolve()
src_root = Path(sys.argv[3]).resolve()

manifest_path = pkg_root / "PACKAGE_MANIFEST.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
expected = manifest["manifest_sha256"]
body = dict(manifest)
body["manifest_sha256"] = None
actual = hashlib.sha256(
    json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
).hexdigest()
assert actual == expected, (actual, expected)

for entry in manifest["files"]:
    rel = entry["path"]
    path = (pkg_root / rel).resolve()
    assert path.is_relative_to(pkg_root), f"Path escape: {rel}"
    assert not path.is_symlink() and path.is_file(), rel
    assert path.stat().st_size == entry["size"], rel
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == entry["sha256"], rel
    if not rel.startswith("results/"):
        src_path = (src_root / rel).resolve()
        assert src_path.is_file(), f"Missing tracked file in checkout: {rel}"
        assert src_path.read_bytes() == path.read_bytes(), f"Checkout mismatch: {rel}"

with zipfile.ZipFile(archive, "r") as handle:
    seen = set()
    entries = []
    for info in handle.infolist():
        name = info.filename
        assert name not in seen, f"Duplicate ZIP entry: {name}"
        seen.add(name)
        assert (
            not name.startswith("/")
            and "\\" not in name
            and ":" not in name
            and not Path(name).is_absolute()
            and ".." not in Path(name).parts
        ), name
        mode = (info.external_attr >> 16) & 0o170000
        assert mode != stat.S_IFLNK, f"Symlink forbidden: {name}"
        if not name.endswith("/"):
            entries.append(name)

assert len(entries) == len(manifest["files"]) + 1, (len(entries), len(manifest["files"]))
print(f"PASS manifest={actual} files={len(manifest['files'])} zip_entries={len(entries)}")
'@

$verifierPath = Join-Path $work 'verify_package.py'
[System.IO.File]::WriteAllText($verifierPath, $verifierScript, [System.Text.UTF8Encoding]::new($false))
uv run python $verifierPath $package $zip $source
if ($LASTEXITCODE -ne 0) { throw 'Package verification failed.' }
```

## 4. Supply external CIFAR-10 and OpenCLIP artifacts

Raw datasets and model weights are external and not redistributed in the
archive:

- **CIFAR-10 Python archive** (`170,498,071` bytes):
  `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`
- **OpenCLIP `ViT-B-16` `openai` safetensors** (direct Hugging Face resolve URL):
  `https://huggingface.co/timm/vit_base_patch16_clip_224.openai/resolve/977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d/open_clip_model.safetensors`
- For full GPU matrix reruns (not needed for the clean-room audit below),
  Oxford-IIIT Pet and EuroSAT are loaded via `torchvision.datasets.OxfordIIITPet`
  and `torchvision.datasets.EuroSAT` into `data/raw/`.

Place hash-verified copies of CIFAR-10 and the OpenCLIP safetensors into both
`$source` (for lock tests) and `$package` (for packaged gate replays):

```powershell
# Point these two variables to your locally downloaded external files:
$downloadedCifar = Join-Path $work 'cifar-10-python.tar.gz'
$downloadedModel = Join-Path $work 'open_clip_model.safetensors'

$cifarExpected = '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce'
$modelExpected = '4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f'

if ((Get-FileHash $downloadedCifar -Algorithm SHA256).Hash.ToLower() -ne $cifarExpected) {
    throw 'CIFAR-10 archive SHA-256 mismatch.'
}
if ((Get-FileHash $downloadedModel -Algorithm SHA256).Hash.ToLower() -ne $modelExpected) {
    throw 'OpenCLIP model SHA-256 mismatch.'
}

$cifarRel = 'data\raw\cifar10\cifar-10-python.tar.gz'
$modelRel = '.cache\open_clip\models--timm--vit_base_patch16_clip_224.openai\snapshots\977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d\open_clip_model.safetensors'

foreach ($destRoot in @($source, $package)) {
    $cifarDest = Join-Path $destRoot $cifarRel
    $modelDest = Join-Path $destRoot $modelRel
    New-Item -ItemType Directory -Force -Path (Split-Path $cifarDest) | Out-Null
    New-Item -ItemType Directory -Force -Path (Split-Path $modelDest) | Out-Null
    Copy-Item -LiteralPath $downloadedCifar -Destination $cifarDest -Force
    Copy-Item -LiteralPath $downloadedModel -Destination $modelDest -Force
}
```

## 5. Run tests and lint from the tagged source

```powershell
Set-Location $source
uv run pytest
if ($LASTEXITCODE -ne 0) { throw 'pytest failed.' }
uv run ruff check .
if ($LASTEXITCODE -ne 0) { throw 'ruff failed.' }
```

Expected result in the source-only Git checkout (`results/` absent):
**35 passed, 1 skipped** (`test_full_release_deep_integrity_passes_when_results_present`
skips cleanly when `results/` is absent; all **36 tests pass** inside `$package`
in Step 6b below), and `All checks passed!` from Ruff.

## 6. Replay all four fail-closed audits inside the unpacked package

```powershell
Set-Location $package
$env:UV_CACHE_DIR = Join-Path $work 'uv-cache'
uv sync --frozen --group dev
if ($LASTEXITCODE -ne 0) { throw 'uv sync failed in unpacked package.' }

# 6a. Development receipt audit (320/320 receipts, 12/12 checks, 0 findings)
uv run python scripts\audit_receipts.py `
  --receipts-root results\stress_matrix\final_v0.2.0_scale4_dev `
  --summary results\stress_matrix\final_v0.2.0_scale4_dev\summary.csv `
  --output (Join-Path $work 'receipt_audit')
if ($LASTEXITCODE -ne 0) { throw 'receipt_audit failed.' }

# 6b. Final development gate (12/12 checks, including all 36 pytest tests & ruff)
uv run python -m scripts.run_final_dev_gate `
  --summary results\stress_matrix\final_v0.2.0_scale4_dev\summary.csv `
  --output (Join-Path $work 'final_dev_gate.json')
if ($LASTEXITCODE -ne 0) { throw 'run_final_dev_gate failed.' }

# 6c. Fail-closed held-out acceptance (80/80 receipts, 0 failures)
uv run python -m scripts.accept_heldout `
  --receipts-root results\heldout_matrix\heldout_ae50615446d3 `
  --output (Join-Path $work 'heldout_acceptance.json')
if ($LASTEXITCODE -ne 0) { throw 'accept_heldout failed.' }

# 6d. Independent deep integrity audit (verify_final_lock=true; recomputes all
#     metrics, 48 Holm intervals, all 45 unique OOD manifests across 120 dev &
#     30 held-out OOD receipts, H2/L7 invariants, and final_protocol_lock.yaml)
uv run python scripts\verify_release_integrity.py `
  --verify-final-lock `
  --output (Join-Path $work 'deep_integrity_audit.json')
if ($LASTEXITCODE -ne 0) { throw 'verify_release_integrity failed.' }
```

Expected results:

- `receipt_audit`: `status: pass`, 320 parsed receipts, 320 summary rows, 12/12 checks, 0 findings.
- `run_final_dev_gate`: `status: pass`, 12/12 checks (zero OOD updates/admissions/cache occupancy, max drift `0.01884982 <= 0.02`, **36 passed** pytest tests, Ruff clean).
- `accept_heldout`: `status: pass`, 80 of 80 receipts, 0 failures, lock hash `ae50615446d36f291498235383fd392b40f8c43fc03c72837eb058333777207c`.
- `verify_release_integrity --verify-final-lock`: `status: pass`, `verify_final_lock: true`, `failure_count: 0`, 320/320 dev receipts and 80/80 held-out receipts verified against `observations.npz`, all 48 held-out paired hierarchical non-inferiority intervals recomputed (`atol=1e-12`), all 30 dev and 15 held-out unique OOD selection manifests (`45` unique manifests total, verified across `120` dev and `30` held-out OOD receipts) verified, and `configs/final_protocol_lock.yaml` plus all 34 listed artifact hashes verified.

## Technical notes and limitations

1. **External artifacts**: Raw datasets and OpenCLIP model weights are not
   redistributed; their paths and SHA-256 digests are locked and enforced.
2. **Scope of the four auditors & pre-lock vs post-lock deep audit**:
   `audit_receipts.py`, `run_final_dev_gate.py`, and `accept_heldout.py` are
   locked inside `code_files` (`d027a3b7...`) and check structural schema, lock
   hashes, summary parity, sidecar SHA-256s, and reported acceptance rules.
   `scripts/verify_release_integrity.py` adds deep end-to-end recomputation of
   all metrics and all 48 held-out non-inferiority Holm intervals directly from
   `observations.npz`, full OOD manifest verification (`30` dev and `15`
   held-out unique manifests across `120` dev and `30` held-out OOD receipts)
   against split and CIFAR-10 tar.gz labels, and `final_protocol_lock.yaml`
   verification. Note the non-circular distinction between (i) the packaged
   pre-lock snapshot `results/dev_matrix/v0.2.0_deep_integrity_audit.{json,md}`
   (`"verify_final_lock": false`), which is hashed inside
   `configs/final_protocol_lock.yaml` to avoid a circular self-digest, and (ii)
   post-lock verification (Step 6d above and `pytest`'s
   `test_full_release_deep_integrity_passes_when_results_present`), which runs
   with `"verify_final_lock": true` and validates `configs/final_protocol_lock.yaml`
   and all 34 listed artifacts with 0 failures.
3. **Statistical framing of held-out non-inferiority (`max Holm p = 0.00015`)**:
   - The `change_or_safe_rejection` acceptance policy (`post_diagnostic_repair: true`)
     was added after diagnosing earlier held-out zero-update rejections and is a
     post-diagnostic repair, not a preregistered confirmation.
   - 10 of 16 families (50 receipts) actively adapt, whereas 6 of 16 families
     (30 receipts: `blur_s5`, `jpeg_s5`, `noise_s5` × random/dirichlet) are
     zero-update safe-rejection streams (`mean_difference = 0.0`, CI `[0.0, 0.0]`)
     that trivially hit the `1/20001` -> Holm `3/20001 = 0.00015` floor.
   - Across the 10 actively adapting families, gated-minus-frozen mean
     differences are `-0.00068` to `-0.00167` in accuracy (all ten 95% CIs `< 0`),
     `+0.00090` to `+0.01502` in ECE, and `+0.00027` to `+0.01011` in Brier —
     satisfying non-inferiority bounds (`-0.01` accuracy, `+0.02` ECE/Brier)
     without claiming superiority over frozen CLIP.
   - Dirichlet OOD known metrics identically duplicate `clean` under zero OOD
     updates and are not statistically independent from `clean`.
   - All 5 seed blocks resample the same fixed 13,500-item EuroSAT held-out pool
     rather than 5 independent target datasets.
   - Holm adjustment controls `m = 3` primary metrics within each family
     (`within_family_m3`, not across all 16 families) using an uncentered
     percentile-bootstrap exceedance floor.
4. **Provenance and telemetry details**:
   - **Path portability**: Build-host working-copy/`.venv` paths appear **only**
     in the 3 raw CLI gate-runner invocation JSONs
     (`results/dev_matrix/final_v0.2.0_scale4_dev_gate.json`,
     `results/dev_matrix/heldout_v0.2.0_acceptance.json`, and historical
     `results/dev_matrix/final_scale20_dev_gate.json`), whereas the two
     `receipt_audit.json` files contain only relative Windows backslash paths
     (`results\\stress_matrix\\...`), and all 89 tracked files, all 400
     individual `receipt.json` files, `v0.2.0_deep_integrity_audit.{json,md}`,
     and `v0.2.0_scale4_vs_scale20_comparison.{json,md}` contain zero host
     paths.
   - **`source_calibration.manifest_sha256` format**: Development receipts
     record the raw file SHA-256 of the split JSON (`59bc6c3e...` EuroSAT,
     `7d88ff25...` Pet), whereas held-out receipts record the canonical split
     JSON `manifest_sha256` (`712d1edc...`); `verify_release_integrity.py`
     verifies both conventions explicitly.
   - **Calibration feature digest and threshold shift across dev vs held-out**:
     Development calibration encodes source images with `batch_size=16`
     (`features_sha256` `19ea6d00...`) while held-out pool workers encode with
     `batch_size=64` (`features_sha256` `d6905fd8...`). This fp16 GEMM
     batch-size rounding shifts calibrated thresholds by `< 3.6e-4`
     (`confidence_threshold` `0.831772` vs `0.831421`, `shift_threshold`
     `0.149704` vs `0.149752`, `ood_threshold` `0.766065` vs `0.766047`)
     alongside `features_sha256`.
   - **`known_inference_adapted_count` vs `has_updates`**: `inference_adapted`
     records OOD-gate eligibility (`ood_score <= ood_threshold`), whereas
     adapted logits are emitted only once at least one known update has occurred
     (`has_updates`), guaranteeing exact frozen logits and zero prediction
     changes prior to the first update.
   - **`heldout_evaluation_lock.yaml` status**: Remains frozen at
     `status: prepared` so the locked canonical `lock_sha256` (`ae506154...`) is
     preserved unchanged after execution.
5. **Historical `v0.1.1-final`**: Tag `36584de2c1bd90bfc6fee1dd7646fb527509f254`
   and `artifacts/final_results_scale4_2026-12-23.zip` (`ecf6f0a3...`) remain
   frozen with an erratum and are superseded by `v0.2.0-final`.
