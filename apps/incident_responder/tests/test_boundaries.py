from conftest import CORE_SRC


def test_core_never_imports_the_app():
    offenders = [p for p in CORE_SRC.rglob("*.py") if "incident_responder" in p.read_text()]
    assert offenders == []
