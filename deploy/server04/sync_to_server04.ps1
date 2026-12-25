# Sync lightweight bi_tobotwin code and optional vendor repos to server04 via tar.gz + scp.
# Avoids PowerShell 5.1 binary pipe corruption.
# Usage:
#   .\deploy\server04\sync_to_server04.ps1
#   .\deploy\server04\sync_to_server04.ps1 -VendorStage "C:\path\to\vendor_stage"
param(
    [string]$RemoteHost = "yangxi@219.230.77.42",
    [string]$RemoteProjectDir = "/home/yangxi/bi_tobotwin",
    [string]$RemoteDataRoot = "/mnt/sda/students/yangxi",
    [string]$VendorStage = "",
    [switch]$OnlyMissingVendor
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$TmpDir = Join-Path $env:TEMP "bi_tobotwin_sync"
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null
$SshOpts = @("-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3")

function Send-TarGz {
    param(
        [string]$LocalArchive,
        [string]$RemoteDestDir,
        [string]$RemoteTmpName,
        [bool]$FixShellLf = $false
    )
    $remoteTmp = "${RemoteDataRoot}/tmp/${RemoteTmpName}"
    ssh @SshOpts $RemoteHost "mkdir -p ${RemoteDataRoot}/tmp ${RemoteDestDir}"
    scp @SshOpts $LocalArchive "${RemoteHost}:${remoteTmp}"
    if ($LASTEXITCODE -ne 0) { throw "scp failed for $LocalArchive" }
    $postCmd = "tar -xzf ${remoteTmp} -C ${RemoteDestDir} && rm -f ${remoteTmp}"
    if ($FixShellLf) {
        $postCmd += " && find ${RemoteDestDir}/deploy -name '*.sh' -exec sed -i 's/\r$//' {} +"
    }
    ssh @SshOpts $RemoteHost $postCmd
    if ($LASTEXITCODE -ne 0) { throw "remote extract failed for $RemoteTmpName" }
    Remove-Item -Force $LocalArchive -ErrorAction SilentlyContinue
}

Write-Host "=== [1/2] Sync bi_tobotwin code -> ${RemoteHost}:${RemoteProjectDir} ==="
$codeTar = Join-Path $TmpDir "bi_tobotwin_code.tar.gz"
Push-Location $RepoRoot
try {
    tar --exclude=".git" `
        --exclude=".env" `
        --exclude=".env.*" `
        --exclude="archive_v2" `
        --exclude="logs/videos" `
        --exclude="recovery_mvp/outputs" `
        --exclude="__pycache__" `
        --exclude=".pytest_cache" `
        -czf $codeTar README.md .gitignore .env.example deploy docs recovery_mvp
    if ($LASTEXITCODE -ne 0) { throw "tar failed for bi_tobotwin code" }
} finally {
    Pop-Location
}
Send-TarGz -LocalArchive $codeTar -RemoteDestDir $RemoteProjectDir -RemoteTmpName "bi_tobotwin_code.tar.gz" -FixShellLf $true
Write-Host "[OK] Code synced."

if ($VendorStage -ne "" -and (Test-Path $VendorStage)) {
    Write-Host "=== [2/2] Sync vendor repos -> ${RemoteHost}:${RemoteDataRoot} ==="

    $rtSrc = Join-Path $VendorStage "RoboTwin"
    if (Test-Path $rtSrc) {
        $skip = $false
        if ($OnlyMissingVendor) {
            ssh @SshOpts $RemoteHost "test -f ${RemoteDataRoot}/RoboTwin/envs/handover_block.py"
            if ($LASTEXITCODE -eq 0) { $skip = $true; Write-Host "[SKIP] RoboTwin already present." }
        }
        if (-not $skip) {
            $rtTar = Join-Path $TmpDir "robotwin.tar.gz"
            Push-Location $rtSrc
            try { tar --exclude=".git" -czf $rtTar . } finally { Pop-Location }
            Send-TarGz -LocalArchive $rtTar -RemoteDestDir "${RemoteDataRoot}/RoboTwin" -RemoteTmpName "robotwin.tar.gz"
            Write-Host "[OK] RoboTwin synced."
        }
    }

    $cuSrc = Join-Path $VendorStage "curobo"
    if (Test-Path $cuSrc) {
        $skip = $false
        if ($OnlyMissingVendor) {
            ssh @SshOpts $RemoteHost "test -f ${RemoteDataRoot}/RoboTwin/envs/curobo/pyproject.toml"
            if ($LASTEXITCODE -eq 0) { $skip = $true; Write-Host "[SKIP] Curobo already present." }
        }
        if (-not $skip) {
            $cuTar = Join-Path $TmpDir "curobo.tar.gz"
            Push-Location $cuSrc
            try { tar --exclude=".git" -czf $cuTar . } finally { Pop-Location }
            Send-TarGz -LocalArchive $cuTar -RemoteDestDir "${RemoteDataRoot}/RoboTwin/envs/curobo" -RemoteTmpName "curobo.tar.gz"
            Write-Host "[OK] Curobo v0.7.8 synced."
        }
    }

    $xpSrc = Join-Path $VendorStage "XPolicyLab"
    if (Test-Path (Join-Path $xpSrc ".git")) {
        $skip = $false
        if ($OnlyMissingVendor) {
            ssh @SshOpts $RemoteHost "test -f ${RemoteDataRoot}/RoboTwin/XPolicyLab/policy/DP/train.py"
            if ($LASTEXITCODE -eq 0) { $skip = $true; Write-Host "[SKIP] XPolicyLab DP already present." }
        }
        if (-not $skip) {
            $xpTar = Join-Path $TmpDir "xpolicylab_dp.tar.gz"
            git -C $xpSrc -c filter.lfs.smudge=cat -c filter.lfs.process= -c filter.lfs.required=false archive --format=tar.gz -o $xpTar HEAD pyproject.toml XPolicyLab.py __init__.py model_template.py client_server utils scripts policy/__init__.py policy/lib.sh policy/DP
            if ($LASTEXITCODE -ne 0) { throw "git archive failed for XPolicyLab" }
            Send-TarGz -LocalArchive $xpTar -RemoteDestDir "${RemoteDataRoot}/RoboTwin/XPolicyLab" -RemoteTmpName "xpolicylab_dp.tar.gz"
            Write-Host "[OK] XPolicyLab (core + policy/DP) synced."
        }
    }

    $dpSrc = Join-Path $VendorStage "diffusion_policy"
    if (Test-Path $dpSrc) {
        $skip = $false
        if ($OnlyMissingVendor) {
            ssh @SshOpts $RemoteHost "test -f ${RemoteDataRoot}/diffusion_policy/setup.py"
            if ($LASTEXITCODE -eq 0) { $skip = $true; Write-Host "[SKIP] diffusion_policy already present." }
        }
        if (-not $skip) {
            $dpTar = Join-Path $TmpDir "diffusion_policy.tar.gz"
            Push-Location $dpSrc
            try { tar --exclude=".git" -czf $dpTar . } finally { Pop-Location }
            Send-TarGz -LocalArchive $dpTar -RemoteDestDir "${RemoteDataRoot}/diffusion_policy" -RemoteTmpName "diffusion_policy.tar.gz"
            Write-Host "[OK] diffusion_policy synced."
        }
    }
}
