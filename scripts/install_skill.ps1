param(
    [ValidateSet("codex", "claude", "gemini", "all")]
    [string]$Agent = "all",
    [ValidateSet("project", "user")]
    [string]$Scope = "project",
    [string]$Target,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$source = (Resolve-Path (Join-Path $repoRoot ".agents\skills\motionforge")).Path
if ($Scope -eq "project") {
    if (-not $Target) { throw "For project scope, provide -Target with the project directory." }
    $base = (Resolve-Path $Target -ErrorAction Stop).Path
} else {
    $base = $env:USERPROFILE
    if (-not $base -or -not (Test-Path $base)) { throw "Cannot find the current user's home directory." }
}

$agentList = if ($Agent -eq "all") { @("codex", "claude", "gemini") } else { @($Agent) }
$skillParents = @{
    codex = ".agents\skills"
    claude = ".claude\skills"
    gemini = ".agents\skills"
}
$seen = @{}
foreach ($name in $agentList) {
    $parent = Join-Path $base $skillParents[$name]
    $destination = Join-Path $parent "motionforge"
    $resolvedDestination = [System.IO.Path]::GetFullPath($destination)

    if ($resolvedDestination.Equals($source, [System.StringComparison]::OrdinalIgnoreCase)) {
        Write-Host "$name already discovers the source skill at $source"
        continue
    }
    if ($seen.ContainsKey($resolvedDestination)) { continue }
    $seen[$resolvedDestination] = $true

    if ((Test-Path $destination) -and -not $Force) {
        throw "Skill already exists at $destination. Use -Force to update it."
    }
    New-Item -ItemType Directory -Force -Path $parent | Out-Null
    Copy-Item -LiteralPath $source -Destination $parent -Recurse -Force
    Write-Host "Installed MotionForge skill for $name at $destination"
}

Write-Host "Open a new agent session so it discovers the installed skill."
