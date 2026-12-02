from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_workspace_handles_empty_series_selection():
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=90)
    app.session_state["nm_modality"] = None

    app.run()

    assert not app.exception
    assert app.session_state["nm_modality"] == "FLAIR"
    assert len(app.get("plotly_chart")) == 4
