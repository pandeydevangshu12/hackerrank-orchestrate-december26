from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

import main as entrypoint
from recommendation.output import OUTPUT_COLUMNS


ROOT = Path(__file__).resolve().parents[2]


def test_entrypoint_supplies_scored_defaults_without_duplicate_business_logic(monkeypatch, tmp_path):
    captured = {}

    def fake_cli():
        captured["argv"] = list(sys.argv)

    monkeypatch.setattr(entrypoint, "_run_cli", fake_cli)
    monkeypatch.setattr(sys, "argv", [str(ROOT / "code/main.py")])
    entrypoint.main()
    assert captured["argv"][1:5] == ["--output", str(ROOT / "output.csv"), "--source", "scored"]


def test_entrypoint_preserves_custom_source_output_summary_and_llm_flags(monkeypatch):
    captured = {}

    def fake_cli():
        captured["argv"] = list(sys.argv)

    monkeypatch.setattr(entrypoint, "_run_cli", fake_cli)
    args = [str(ROOT / "code/main.py"), "--source", "sample", "--output", "custom.csv",
            "--summary", "summary.json", "--llm-enabled", "--creative-analysis-enabled"]
    monkeypatch.setattr(sys, "argv", args)
    entrypoint.main()
    assert captured["argv"] == args


def test_entrypoint_executes_scored_pipeline_with_custom_output(tmp_path, monkeypatch):
    output = tmp_path / "scored.csv"
    with (ROOT / "dataset/marketing_requests.csv").open(encoding="utf-8-sig", newline="") as stream:
        budgets = {row["case_id"]: float(row["budget_usd"]) for row in csv.DictReader(stream)}
    monkeypatch.setattr(sys, "argv", [str(ROOT / "code/main.py"), "--output", str(output)])
    entrypoint.main()
    with output.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert reader.fieldnames == OUTPUT_COLUMNS
    assert len(rows) == 500
    for row in rows:
        allocations = json.loads(row["allocations_json"])
        assert isinstance(allocations, list)
        spent = sum(float(item["allocation_usd"]) for item in allocations)
        assert spent + float(row["unallocated_budget_usd"]) == pytest.approx(budgets[row["case_id"]], abs=0.01)
        for column in ("allocations_json", "decision_metrics_json", "creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
            assert isinstance(json.loads(row[column]), list)


def test_entrypoint_rejects_invalid_source(monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(ROOT / "code/main.py"), "--source", "invalid"])
    with pytest.raises(SystemExit) as exc:
        entrypoint.main()
    assert exc.value.code == 2
