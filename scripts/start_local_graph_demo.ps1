$projectRoot = Split-Path -Parent $PSScriptRoot
$demoRoot = Join-Path $env:LOCALAPPDATA 'VietLaborAI\neo4j-demo'
$serverRoot = Join-Path $demoRoot 'neo4j-community-5.15.0'
$credentialFile = Join-Path $demoRoot 'demo-user.xml'
$launcher = Join-Path $serverRoot 'bin\neo4j.bat'

# An explicitly configured Desktop or Docker instance takes precedence.
if (-not ($env:NEO4J_ENABLED -or $env:NEO4J_URI -or $env:NEO4J_PASSWORD) -and
    (Test-Path -LiteralPath $launcher) -and (Test-Path -LiteralPath $credentialFile)) {
    try {
        $listener = Get-NetTCPConnection -LocalPort 7687 -State Listen -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if (-not $listener) {
            $env:NEO4J_HOME = $serverRoot
            $server = Start-Process -FilePath $launcher -ArgumentList 'console' -WorkingDirectory $serverRoot -WindowStyle Hidden -PassThru
            $deadline = (Get-Date).AddSeconds(30)
            do {
                Start-Sleep -Milliseconds 400
                $listener = Get-NetTCPConnection -LocalPort 7687 -State Listen -ErrorAction SilentlyContinue |
                    Select-Object -First 1
            } until ($listener -or $server.HasExited -or (Get-Date) -ge $deadline)
        }
        if (-not $listener) { throw 'Neo4j did not open the demo port.' }
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
        if ($owner.Name -ne 'java.exe' -or $owner.CommandLine -notlike "*$serverRoot\*") {
            throw 'Port 7687 belongs to a different application.'
        }
        $credential = Import-Clixml -LiteralPath $credentialFile -ErrorAction Stop
        $env:NEO4J_PASSWORD = $credential.GetNetworkCredential().Password
        $env:NEO4J_USER = $credential.UserName
        $env:NEO4J_URI = 'bolt://127.0.0.1:7687'
        $env:NEO4J_ENABLED = 'true'
    } catch {
        Write-Warning "Local demo graph unavailable. $($_.Exception.Message)"
    }
}
Set-Location -LiteralPath $projectRoot
& (Join-Path $projectRoot '.venv\Scripts\python.exe') -m app.main
exit $LASTEXITCODE
