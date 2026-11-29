import json
import subprocess
import sys
from pathlib import Path

import KOSPI_Backend_v2 as backend

ROOT = Path(__file__).resolve().parents[1]


def test_exports_json_prints_the_exports_payload():
    result = subprocess.run([sys.executable, "-B", "KOSPI_Backend_v2.py", "--exports-json"], cwd=ROOT,
                            capture_output=True, text=True, timeout=120, check=True)
    # pykrx prints a KRX login notice on import when no credentials are set; the payload follows it.
    payload = json.loads(result.stdout[result.stdout.index("{"):])
    assert payload["total_exports_b"] > 0
    assert all("share_of_total_exports" in item for item in payload["items"])


def test_json_runs_the_full_sweep(monkeypatch, capsys):
    seen = {}

    def fake_sweep(req):
        seen["sectors"], seen["timeframe"] = req.sectors, req.timeframe
        return {"results": [], "volatility": {}, "interpretation": {}, "timestamp": "t", "timeframe": req.timeframe}

    monkeypatch.setattr(backend, "run_sweep", fake_sweep)
    assert backend.cli_json(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["timeframe"] == "1y"
    assert seen == {"sectors": backend.ALL_SECTORS, "timeframe": "1y"}


def test_json_reports_benchmark_failure(monkeypatch, capsys):
    def failing_sweep(req):
        raise backend.HTTPException(status_code=502, detail="Benchmark fetch failed")

    monkeypatch.setattr(backend, "run_sweep", failing_sweep)
    assert backend.cli_json(["--json"]) == 1
    assert "Benchmark fetch failed" in capsys.readouterr().err
