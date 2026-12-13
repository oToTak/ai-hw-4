# Queue server + cloudflared quick tunnel for Colab workers. Prints the URL, builds colab\_state\w1.ipynb / w2.ipynb.
# Ctrl+C stops both. A restart gives a NEW URL, so do not restart while workers are busy.
# Tunnel logic (incl. the api.trycloudflare.com IP bypass) comes from GreatSolutions/compute/colab-queue-workers.
param([int]$Port = 8766)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Repo
$Dir = Join-Path $Repo "colab\_state"
New-Item -ItemType Directory -Force $Dir | Out-Null
$env:PYTHONIOENCODING = "utf-8"

$CfPath = Join-Path $Dir "cloudflared.exe"
if (-not (Test-Path $CfPath)) {
    $Cf = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($null -eq $Cf) { Write-Host "No cloudflared.exe in colab\_state\"; exit 1 }
    $CfPath = $Cf.Source
}

$CfLog = Join-Path $Dir "cloudflared.log"
$CfOut = Join-Path $Dir "cloudflared.out"
$Srv = Start-Process -FilePath "python" -ArgumentList @("-u", "-m", "colab.server", "--port", "$Port") -WorkingDirectory $Repo `
    -PassThru -NoNewWindow -RedirectStandardOutput (Join-Path $Dir "server.log") -RedirectStandardError (Join-Path $Dir "server.err")
$Cfp = $null
try {
    $Url = $null
    Remove-Item $CfLog -ErrorAction SilentlyContinue
    $Q = $null
    foreach ($ip in @("104.16.0.1", "104.18.2.1", "104.17.1.1", "162.159.140.1")) {
        try {
            $raw = & curl.exe -s -m 20 -X POST --resolve "api.trycloudflare.com:443:$ip" "https://api.trycloudflare.com/tunnel" -H "Content-Type: application/json"
            $res = ($raw -join "") | ConvertFrom-Json
            if ($res.result.hostname) { $Q = $res.result; break }
        } catch { }
    }
    if ($Q) {
        $tokJson = ([ordered]@{ a = $Q.account_tag; t = $Q.id; s = $Q.secret } | ConvertTo-Json -Compress)
        $Tok = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($tokJson))
        $Cfp = Start-Process -FilePath $CfPath -PassThru -NoNewWindow -RedirectStandardError $CfLog -RedirectStandardOutput $CfOut `
            -ArgumentList @("tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port", "run", "--token", $Tok)
        for ($i = 0; $i -lt 60 -and -not $Url -and -not $Cfp.HasExited; $i++) {
            Start-Sleep -Seconds 1
            if ((Test-Path $CfLog) -and (Select-String -Path $CfLog -Pattern "Registered tunnel connection" -Quiet)) { $Url = "https://$($Q.hostname)" }
        }
        if (-not $Url -and -not $Cfp.HasExited) { Stop-Process -Id $Cfp.Id -Force -ErrorAction SilentlyContinue }
    }
    for ($try = 1; $try -le 3 -and -not $Url; $try++) {
        Remove-Item $CfLog -ErrorAction SilentlyContinue
        $Cfp = Start-Process -FilePath $CfPath -ArgumentList @("tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port") `
            -PassThru -NoNewWindow -RedirectStandardError $CfLog -RedirectStandardOutput $CfOut
        for ($i = 0; $i -lt 90 -and -not $Url -and -not $Cfp.HasExited; $i++) {
            Start-Sleep -Seconds 1
            if (Test-Path $CfLog) {
                $m = Select-String -Path $CfLog -Pattern "https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
                if ($m) { $Url = $m.Matches[0].Value }
            }
        }
        if (-not $Url) {
            Write-Host "tunnel attempt $try failed"
            if (-not $Cfp.HasExited) { Stop-Process -Id $Cfp.Id -Force -ErrorAction SilentlyContinue }
            Start-Sleep -Seconds 10
        }
    }
    if (-not $Url) { throw "no tunnel URL, see $CfLog" }
    $Url | Out-File (Join-Path $Dir "url.txt") -Encoding ascii
    & python -m colab.cli notebooks --server $Url
    Write-Host "SERVER = $Url"
    Write-Host "Upload colab\_state\w1.ipynb and w2.ipynb to Colab (T4), add secret HF_TOKEN, Run all. Do not publish them (token inside)."
    while (-not $Srv.HasExited -and -not $Cfp.HasExited) { Start-Sleep -Seconds 5 }
    Write-Host "server or tunnel exited, see colab\_state"
}
finally {
    foreach ($p in @($Cfp, $Srv)) { if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } }
}
