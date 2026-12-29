"""Streamlit integration: render the app headlessly with streamlit.testing (no browser)."""
from pathlib import Path

import pytest

pytestmark = pytest.mark.models


def test_app_renders_empty_state(isolated_settings):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app.py"), default_timeout=120).run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Ask anything about your documents" in html
    assert any("Clear chat" in b.label for b in at.button)


def test_app_chat_flow_with_document(isolated_settings, pdfs):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app.py"), default_timeout=180).run()
    client = at.session_state["client"]
    client.upload(pdfs["education"].read_bytes(), pdfs["education"].name)
    at.run()
    assert any("synthetic_education_notes.pdf" in c.label for c in at.checkbox)
    at.chat_input[0].set_value("What is the scholarship eligibility?").run()
    assert not at.exception
    assert any("85 percent" in m.value for m in at.markdown)
    # second turn re-renders the history (regression: invalid assistant avatar crashed the rerun)
    at.chat_input[0].set_value("And what is the attendance requirement?").run()
    assert not at.exception
    at.run()
    assert not at.exception


def test_document_scope_actions_and_isolation(isolated_settings, pdfs):
    from streamlit.testing.v1 import AppTest

    path = str(Path(__file__).resolve().parents[2] / "app.py")
    at = AppTest.from_file(path, default_timeout=180).run()
    other = AppTest.from_file(path, default_timeout=180).run()
    client = at.session_state["client"]
    for name in ["education", "annual_report"]:
        client.upload(pdfs[name].read_bytes(), pdfs[name].name)
    at.run()
    assert not other.session_state["client"].documents()
    assert len(at.checkbox) == 2
    for label, task in [("Summarize", "summarize"), ("Compare", "compare"), ("Tables", "tables")]:
        at.button(key="act_" + label).click().run()
        assert not at.exception
        assert at.session_state["messages"][-1]["data"]["task"] == task
    at.button(key="act_Ask").click().run()
    assert at.session_state["mode"] == "Ask"
    at.checkbox[0].uncheck().run()
    assert sum(at.session_state["selected"].values()) == 1
    at.button(key="act_Compare").click().run()
    assert any("at least two" in w.value for w in at.warning)
    at.button(key="clear").click().run()
    assert not at.session_state["messages"] and len(client.documents()) == 2
    doc_id = client.documents()[0]["doc_id"]
    at.button(key="rm_" + doc_id).click().run()
    assert doc_id not in at.session_state["selected"]
    assert len(client.documents()) == 1 and not at.exception
