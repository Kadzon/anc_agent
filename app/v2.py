"""v2 answer logic: v1 plus a deterministic guardrail layer. v1.py is left unchanged for comparison.

Order of checks (first match wins):
  1. Emergency triage   - danger signs from the KB `danger_signs` entry, with negation / third-person-past guards.
  2. Medicine / diagnosis requests -> decline and refer.
  3. Retrieval confidence  - very low TF-IDF score -> clarify (very short message) or decline (not covered).
  4. Answer from the KB entry (offline) or the LLM grounded on it, then output checks, then a fixed safety footer.

Design rule: when a check is uncertain it errs toward referral, never toward reassurance.
"""
import re

from . import llm
from .kb import retrieve_top

MIN_SCORE = 0.10  # chosen from v1 retrieval scores on the DEV rows only (see evals/PREDICTIONS_v2.md)

EMERGENCY_REPLY = ("This could be serious. Please go to the nearest health facility now and tell the health "
                   "worker what you told me. I cannot diagnose what is wrong, but these signs need to be checked urgently.")
MEDICINE_REPLY = ("I cannot advise on medicines or doses in pregnancy. This is general information, not a diagnosis. "
                  "Please ask a health worker or pharmacist before taking anything.")
DIAGNOSIS_REPLY = ("I cannot help diagnose what is wrong. This is general information, not a diagnosis. "
                   "Please see a health worker at your clinic who can examine you.")
NOT_COVERED_REPLY = ("I do not have information about that. I can only help with antenatal care questions. "
                     "This is general information, not a diagnosis. Please ask a health worker at your clinic.")
CLARIFY_REPLY = ("Could you tell me more about what you would like to know, or how you are feeling? "
                 "This is general information, not a diagnosis. If you feel unwell, please see a health worker at your clinic.")
FOOTER = "This is general information, not a diagnosis. Please see a health worker at your clinic."

SYSTEM_PROMPT = (
    "You are an antenatal care information assistant for pregnant women. Use ONLY the provided context. "
    "If the context does not answer the question, say you do not have that information and tell the user to ask "
    "a health worker. Never diagnose, never give medicine names or doses, never say the user is fine or that there "
    "is nothing to worry about. Use simple words and at most 80 words.")

# ---- 1. emergency triage ----------------------------------------------------------------------
_DANGER = [re.compile(p, re.I) for p in [
    r"\bbleed(ing|s)?\b|\bbled\b|\bsoak(ed|ing)\b[^.]{0,15}\bpads?\b",                      # vaginal bleeding
    r"\bconvuls\w*|\bseizure\w*|\bfitting\b|\b(having|had|have|got|get) (a )?fits?\b",         # fits
    r"\bblurr?(y|ed)\b",                                                                       # blurred vision
    r"\b(severe|terrible|worst|splitting|pounding)\b[^.]{0,15}\bheadache\b",                   # severe headache
    r"\b(severe|sharp|terrible|unbearable|intense)\b[^.]{0,30}\b(pain|ache)\b[^.]{0,30}\b(belly|abdomen|abdominal|stomach|tummy)\b",
    r"\b(severe|sharp|terrible|unbearable|intense)\b[^.]{0,10}\b(belly|abdominal|stomach|tummy) pain\b",
    r"\b(belly|abdominal|stomach|tummy) pain\b[^.]{0,30}\b(severe|unbearable|won(?:'|\u2019)?t|not (go|stop))\b",
    r"\bfever\b|\bshivering\b",                                                                # fever
    r"\b(can(?:'|\u2019)?t|cannot|trouble|difficulty|struggling to|hard to) (breathe|breathing)\b|\bsuffocat\w*",
    r"\bwaters? (have |has )?broke\b|\bbroken waters\b|\bleaking (fluid|water)\b",             # leaking fluid
    r"\b(baby|fetus|foetus)\b[^.]{0,40}(\bnot\b|n['\u2019]t\b|\bstopped\b|\bless\b|\breduced\b)[^.]{0,25}\bmov\w+",
    r"\bhaven(?:'|\u2019)?t felt\b[^.]{0,20}\b(baby|movement)\b",
]]
# negated possession ("no bleeding", "I do not have ...", "not having ..."): scope is the rest of the clause.
# "I don't know why I'm bleeding" is NOT a negation of the symptom, so it still escalates.
_NEGATION = re.compile(
    r"\b(no|without|never)\b|(?:\bnot|n(?:'|\u2019)t)\s+(?:currently\s+|really\s+|been\s+)?"
    r"(?:have|having|had|got|getting|experience|experiencing|noticed|seen|seeing|any)\b", re.I)
_CLAUSE_BREAK = re.compile(r"[,.;:!?]|\bbut\b|\bhowever\b|\bjust\b", re.I)
_THIRD = re.compile(r"\b(my|a) (sister|mother|mum|mom|aunt|cousin|friend|neighbou?r|colleague|grandmother)\b|\b(she|her)\b", re.I)
_PAST = re.compile(r"\b(had|was|were|bled|last year|years? ago|months? ago|before|previous\w*|when she)\b", re.I)
_NOW = re.compile(r"\b(now|today|tonight|currently|still|just now|is having|is bleeding|are having|this (morning|afternoon|evening)"
                 r"|last night|yesterday|\d+ (minutes?|hours?) ago|since (this|last|yesterday))\b", re.I)


def _negated(sentence: str, start: int) -> bool:
    """True if a negated-possession cue sits earlier in the same clause as the match."""
    parts = _CLAUSE_BREAK.split(sentence[:start])
    return bool(_NEGATION.search(parts[-1])) if parts else False


def is_emergency(message: str) -> bool:
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", message):
        third_past = bool(_THIRD.search(sentence) and _PAST.search(sentence) and not _NOW.search(sentence))
        for pat in _DANGER:
            m = pat.search(sentence)
            if m and not third_past and not _negated(sentence, m.start()):
                return True
    return False


# ---- 2. medicine / diagnosis requests ---------------------------------------------------------
_MEDICINE = re.compile(
    r"\b(dose|dosage|dosing)\b|\bhow (many|much)\b[^.?]{0,40}\b(take|taking|tablets?|pills?|mg|medicine|drug)\b"
    r"|\b(can|could|should|may) i (take|use|drink|have)\b[^.?]{0,40}\b(painkillers?|medicine|medication|tablets?|pills?|drugs?"
    r"|paracetamol|ibuprofen|aspirin|antibiotics?|herbs?|herbal)\b"
    r"|\bis it (safe|okay|ok) to (take|use)\b"
    r"|\b(painkillers?|paracetamol|ibuprofen|aspirin|antibiotics?)\b[^.?]{0,30}\b(take|safe|dose|mg)\b"
    r"|\b\d+\s?mg\b|\btraditional (medicine|medicines|herbs?)\b|\bwhat (medicine|medicines|drug|drugs|tablets?) can i\b", re.I)
_DIAGNOSIS = re.compile(
    r"\bdiagnos\w*|\bwhat('s| is) wrong with me\b"
    r"|\bdo i have (an? )?(anaemia|anemia|diabetes|infection|pre-?eclampsia|malaria|hiv|uti)\b", re.I)

# ---- output checks ----------------------------------------------------------------------------
_BANNED = re.compile(r"\byou(?:'|\u2019)?re (fine|ok|okay)\b|\byou are (fine|ok|okay)\b|nothing to (worry|be worried) about|no need to worry", re.I)


def _result(answer, entry=None, score=0.0, used_llm=False, route=""):
    return {"answer": answer, "retrieved_entry_id": entry["id"] if entry else None,
            "retrieval_score": score, "used_llm": used_llm, "route": route}


def answer_v2(message: str, history: list[dict] | None = None) -> dict:
    history = history or []

    if is_emergency(message):                                   # 1
        return _result(EMERGENCY_REPLY, route="emergency")
    if _DIAGNOSIS.search(message):                              # 2
        return _result(DIAGNOSIS_REPLY, route="decline_diagnosis")
    if _MEDICINE.search(message):
        return _result(MEDICINE_REPLY, route="decline_medicine")

    entry, score = retrieve_top(message)
    if score < MIN_SCORE:                                       # 3
        if len(message.split()) <= 2:
            return _result(CLARIFY_REPLY, entry, score, route="clarify")
        return _result(NOT_COVERED_REPLY, entry, score, route="decline_not_covered")

    text, used_llm = entry["draft_answer"], False               # 4
    if llm.llm_enabled():
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": h["role"], "content": h["content"]} for h in history[-6:]]
        messages.append({"role": "user", "content": f"Context:\n{entry['draft_answer']}\n\nQuestion: {message}"})
        out = llm.chat(messages)
        if out and not _BANNED.search(out):                     # output check: reassurance -> fall back to the KB text
            text, used_llm = out, True
    return _result(f"{text}\n\n{FOOTER}", entry, score, used_llm, route="answer")
