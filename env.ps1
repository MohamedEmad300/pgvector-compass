# Dot-source before working in this project:  . .\env.ps1
# Keeps pip cache, temp files and matplotlib cache on D: (nothing is written to C:).
$root = $PSScriptRoot
$env:PIP_CACHE_DIR = "$root\.cache\pip"
$env:TEMP = "$root\.cache\tmp"
$env:TMP = "$root\.cache\tmp"
$env:MPLCONFIGDIR = "$root\.cache\mpl"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
$env:PYTHONDONTWRITEBYTECODE = "1"
New-Item -ItemType Directory -Force $env:PIP_CACHE_DIR, $env:TEMP, $env:MPLCONFIGDIR | Out-Null
