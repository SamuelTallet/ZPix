# ZPix building script for Windows.

param(
    [ValidateSet("exe", "whl")]
    [string]$Target,
    [string[]]$Component
)
# -Target exe only builds the launcher executable,
# -Target whl only the Gradio custom components, as wheels.
# Both are built when no target is given.
# -Component prompt,palette only builds these Gradio custom components,
# named as their folder in source\gr. All are built when none is given.

$ErrorActionPreference = 'Stop'

function New-LauncherExecutable {
    $vsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"

    if (-not (Test-Path $vsWhere)) {
        Write-Host "Visual Studio is required. Get it here: https://aka.ms/vs/download"
        exit 1
    }

    $vsPath = & $vsWhere -latest -property installationPath
    Import-Module "$vsPath\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation

    vcpkg install
    if ($LASTEXITCODE -ne 0) { exit 1 }

    cmake -B build -S .
    if ($LASTEXITCODE -ne 0) { exit 1 }

    cmake --build build --config Release
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

function New-GradioComponents {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        Write-Host "Node.js is required. Get it here: https://nodejs.org"
        exit 1
    }

    $env:GRADIO_ANALYTICS_ENABLED = "False"
    $uv = "tools\astral\uv.exe"

    # Gradio builds Python packages with the build module.
    & $uv pip install -r requirements-dev.txt
    if ($LASTEXITCODE -ne 0) { exit 1 }

    $directories = Get-ChildItem "source\gr" -Directory

    if ($Component) {
        $unknown = $Component | Where-Object { $_ -notin $directories.Name }
        if ($unknown) {
            Write-Host "Unknown components: $($unknown -join ', ')"
            exit 1
        }
        $directories = $directories | Where-Object { $_.Name -in $Component }
    }

    # Not $component, which PowerShell takes for $Component.
    foreach ($directory in $directories) {
        $componentDir = $directory.FullName

        # Gradio requires an editable install to build.
        & $uv pip install -e $componentDir
        if ($LASTEXITCODE -ne 0) { exit 1 }

        npm install --prefix "$componentDir\frontend"
        if ($LASTEXITCODE -ne 0) { exit 1 }

        if (Test-Path "$componentDir\dist") {
            Remove-Item "$componentDir\dist" -Recurse -Force
        }

        # Gradio writes a stub whole only if missing: one kept would ship stale code.
        Get-ChildItem "$componentDir\backend" -Filter "*.pyi" -Recurse | Remove-Item

        # Gradio rewrites pyproject.toml on build, breaking it on Windows.
        $pyproject = [IO.File]::ReadAllBytes("$componentDir\pyproject.toml")
        try {
            & $uv run gradio cc build $componentDir --no-generate-docs
        } finally {
            [IO.File]::WriteAllBytes("$componentDir\pyproject.toml", $pyproject)
        }
        if ($LASTEXITCODE -ne 0) { exit 1 }

        foreach ($wheel in Get-ChildItem "$componentDir\dist\*.whl") {
            # Removes previous versions of this wheel.
            $package = $wheel.Name.Split("-")[0]
            Remove-Item "wheels\$package-*.whl"

            Copy-Item $wheel.FullName "wheels"
        }
    }

    Write-Host "Wheels copied to $PSScriptRoot\wheels"
}

# Paths resolve from this script's directory.
Push-Location $PSScriptRoot

try {
    if ($Target -ne "whl") { New-LauncherExecutable }
    if ($Target -ne "exe") { New-GradioComponents }
} finally {
    Pop-Location
}
