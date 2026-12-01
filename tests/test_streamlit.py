from __future__ import annotations

import pytest


def test_streamlit_initial_state() -> None:
    streamlit = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("streamlit_app.py").run(timeout=20)
    assert not app.exception
    if app.radio[0].value == "Built-in sample":
        sample_picker = next(
            box for box in app.sidebar.selectbox if box.label == "Full-volume example"
        )
        assert sample_picker.value.startswith("F-009")
        assert any(metric.label == "Input" for metric in app.metric)
    else:
        assert any("upload a CBCT volume" in info.value for info in app.info)


def test_actionable_error_messages() -> None:
    from tf3_demo.pipeline import friendly_error_message

    assert "host NVIDIA driver" in friendly_error_message(
        RuntimeError("CUDA is unavailable; fix the host NVIDIA driver")
    )
    assert "more VRAM" in friendly_error_message(RuntimeError("CUDA out of memory"))
    assert "checkpoint" in friendly_error_message(RuntimeError("Task 1 checkpoint missing"))
