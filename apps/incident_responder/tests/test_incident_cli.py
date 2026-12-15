from shutil import copy

import pytest
from conftest import CONFIG
from incident_responder.__main__ import main


def test_demo_auto_approve_completes(capsys):
    assert main(["demo", "--scenario", "bad-deploy", "--auto-approve"]) == 0
    out = capsys.readouterr().out
    assert "rollback require-approval" in out
    assert "SLO checkout-availability" in out and "Alarm: checkout-availability" in out
    assert "Approve rollback on orders? [y/N] y" in out
    assert "final state: completed" in out
    assert "verified: True" in out and "faithful: True" in out
    assert "postmortem: agent/postmortem-demo-bad-deploy" in out
    assert "composition hierarchical, commander react, autonomy balanced" in out
    assert "consensus: bad-deploy (score 1.00)" in out
    assert "closing: Incident demo-bad-deploy on checkout-availability: decided cause" in out
    assert "escalation to on-call: Incident demo-bad-deploy resolved: bad-deploy" in out


def test_demo_auto_reject_leaves_the_world_on_the_bad_build(capsys):
    assert main(["demo", "--scenario", "bad-deploy", "--auto-reject"]) == 0
    out = capsys.readouterr().out
    assert "Approve rollback on orders? [y/N] n" in out
    assert "effect rollback ok" not in out
    assert "serving: v42" in out
    assert "verified: True" not in out


def test_demo_prompts_on_stdin(capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: (print(prompt, end=""), "y")[1])
    assert main(["demo", "--scenario", "bad-deploy"]) == 0
    out = capsys.readouterr().out
    assert "Approve rollback on orders? [y/N] " in out
    assert "effect rollback ok" in out
    assert "serving: v41" in out


def test_demo_runs_every_catalogue_scenario_such_as_a_throttle(capsys):
    assert main(["demo", "--scenario", "ddb-throttle", "--auto-approve"]) == 0
    out = capsys.readouterr().out
    assert "effect set_concurrency ok" in out
    assert "consensus: ddb-throttle (score 1.00)" in out
    assert "verified: True" in out


def test_demo_latency_flag_on_production_prints_a_notify_line(capsys):
    assert main(["demo", "--scenario", "latency-flag"]) == 0
    out = capsys.readouterr().out
    assert "notify: set_flag on orders" in out
    assert "Approve" not in out
    assert "verified: True" in out


def test_demo_rejects_both_answer_flags():
    with pytest.raises(SystemExit) as exit_info:
        main(["demo", "--auto-approve", "--auto-reject"])
    assert exit_info.value.code == 2


def test_demo_shows_each_message_once_and_query_calls(capsys):
    assert main(["demo", "--scenario", "bad-deploy", "--auto-approve"]) == 0
    out = capsys.readouterr().out
    assert "metrics-analyst  metrics-analyst query budget_status" in out
    assert out.count("on-call -> remediator approve") == 1


def test_demo_bold_autonomy_notifies_instead_of_asking(capsys):
    assert main(["demo", "--scenario", "bad-deploy", "--autonomy", "bold"]) == 0
    out = capsys.readouterr().out
    assert "autonomy bold" in out and "Approve" not in out
    assert "notify: rollback on orders" in out and "serving: v41" in out


def test_demo_noise_tells_on_call_there_is_nothing_to_do(capsys):
    assert main(["demo", "--scenario", "noise"]) == 0
    out = capsys.readouterr().out
    assert "escalation to on-call: Incident demo-noise: nothing to do (no-incident)" in out


def test_demo_defaults_come_from_the_app_config(tmp_path, monkeypatch, capsys):
    copy(CONFIG / "slos.yaml", tmp_path / "slos.yaml")
    (tmp_path / "app.yaml").write_text("composition: single\nautonomy: cautious\n")
    monkeypatch.setattr("incident_responder.__main__.CONFIG_ROOT", tmp_path)
    assert main(["demo", "--scenario", "noise"]) == 0
    out = capsys.readouterr().out
    assert "composition single, commander react, autonomy cautious" in out
    assert "consensus: n/a" in out
