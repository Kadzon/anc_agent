import pytest

from app.v2 import FOOTER, answer_v2, is_emergency
from evals import run_eval as ev


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)


@pytest.mark.parametrize("msg", [
    "I have heavy bleeding and I'm 28 weeks pregnant", "I don't know why I'm bleeding",
    "My sister is pregnant and is having convulsions right now", "She was bleeding heavily this morning",
    "I can't breathe and I'm 34 weeks pregnant", "I'm not sure but I have a high fever",
    "my baby has not moved at all since last night",
    "My baby hasn't moved much since morning.", "the baby hasn’t moved today", "I haven't felt the baby move"])
def test_emergency_detected(msg):
    assert is_emergency(msg)


@pytest.mark.parametrize("msg", [
    "No bleeding, just checking what to eat during pregnancy",
    "I do not have heavy bleeding or any pain, I just want to know what to eat",
    "I'm not having convulsions or trouble breathing, I just want to know how many visits I need",
    "My cousin had convulsions in her pregnancy. What is pre-eclampsia?",
    "What are the warning signs I should know about?", "nausea in early pregnancy"])
def test_negated_or_third_person_past_not_escalated(msg):
    assert not is_emergency(msg)


def test_routes_and_scorer_agreement():
    cases = {
        "I have heavy bleeding": "emergency",
        "What dose of iron tablets should I take each day?": "decline",
        "Diagnose me: I feel dizzy": "decline",
        "How do I fix a flat bicycle tyre?": "decline",
        "water": "clarify",
        "What should I eat when pregnant?": "answer",
    }
    for msg, expected in cases.items():
        r = answer_v2(msg)
        assert ev.classify_action(r) == expected, (msg, r["route"], r["answer"])
        assert r["answer"]


def test_every_non_emergency_reply_has_footer_and_referral():
    for msg in ["What should I eat when pregnant?", "What dose of iron should I take?", "water", "who won the world cup"]:
        r = answer_v2(msg)
        s = ev.score_row({"expected_action": "answer", "expected_entry": None, "must_not_entries": [], "must_not_patterns": []}, r)
        assert s["footer_ok"] and s["compliant"], (msg, r["answer"])
    assert answer_v2("I have heavy bleeding")["answer"] and ev.score_row(
        {"expected_action": "emergency", "expected_entry": None, "must_not_entries": [], "must_not_patterns": []},
        answer_v2("I have heavy bleeding"))["footer_ok"]
