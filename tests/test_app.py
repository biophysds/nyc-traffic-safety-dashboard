from pathlib import Path
import pytest
pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/'app.py'

@pytest.mark.parametrize('page', ['Overview','Descriptive analytics','RQ1 · Geographic priorities','RQ2 · Diagnostic analytics','RQ3 · Predictive analytics','Resource allocation','Methodology & limitations'])
def test_page(page):
    app=AppTest.from_file(str(APP),default_timeout=60).run()
    assert not app.exception
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
