"""Headless UI tests with Streamlit's AppTest: every page renders without errors, the
check gate works, and the report export is gated (NFR-15, FR-24 to FR-29)."""

import pytest
from streamlit.testing.v1 import AppTest

import config

pytestmark = pytest.mark.slow

PAGES = ["ui/pages/1_Audit.py", "ui/pages/2_Explain.py", "ui/pages/3_Mitigate.py",
         "ui/pages/4_Report.py"]


def _app() -> AppTest:
    return AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=300).run()


def _assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("dataset, sensitive, model, in_model", [
    ("adult", "sex", "logreg", True),
    ("adult", "sex", "logreg", False),
    ("adult", "race", "logreg", True),
    ("credit", "age_group", "logreg", True),
])
def test_every_page_renders(dataset, sensitive, model, in_model):
    at = _app()
    at.selectbox(key="dataset").set_value(dataset).run()
    at.selectbox(key="sensitive").set_value(sensitive).run()
    at.selectbox(key="model").set_value(model).run()
    at.toggle(key="sensitive_in_model").set_value(in_model).run()
    _assert_clean(at)
    for page in PAGES:
        at.switch_page(page).run()
        _assert_clean(at)


def _first_check(at: AppTest):
    return next(r for r in at.radio if str(r.key).startswith("answer-"))


def test_wrong_answer_shows_micro_lesson_then_retry_passes():
    at = _app()
    # Reveal the chart, then reach the "what does the ratio mean" check.
    _first_check(at).set_value("unprivileged").run()
    at.button(key=next(b.key for b in at.button if b.key.startswith("submit-"))).click().run()
    radio = _first_check(at)
    assert radio.key.endswith("check_disparate_impact_meaning")
    radio.set_value("score").run()
    at.button(key=radio.key.replace("answer-", "submit-")).click().run()
    lesson = " ".join(w.value for w in at.warning)
    assert "A common mix-up" in lesson and "ratio of rates" in lesson  # M1
    _first_check(at).set_value("ratio").run()
    at.button(key=radio.key.replace("answer-", "submit-")).click().run()
    assert any("Rate ratio" in s.value or "less often" in s.value for s in at.error)


def test_report_is_gated_until_checks_pass_or_expert_mode():
    at = _app()
    at.switch_page("ui/pages/4_Report.py").run()
    download = at.get("download_button")[0]
    assert download.proto.disabled
    at.toggle(key="expert_mode").set_value(True).run()
    _assert_clean(at)
    assert not at.get("download_button")[0].proto.disabled
    assert "Expert mode was on" in " ".join(m.value for m in at.markdown)


def test_mitigation_applies_and_is_gated():
    at = _app()
    at.switch_page("ui/pages/3_Mitigate.py").run()
    at.button[0].click().run()
    _assert_clean(at)
    radio = _first_check(at)
    assert radio.key.endswith("check_mitigation")
    radio.set_value("down").run()
    at.button(key=radio.key.replace("answer-", "submit-")).click().run()
    _assert_clean(at)
    assert any("Accuracy fell" in i.value for i in at.info)
