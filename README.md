# ANC information assistant: v1 prototype

Research prototype only. **Not clinical advice.** All KB entries are `needs_clinician_signoff`;
claims not tied to a named public guideline are marked `UNVERIFIED` in `source_note`.

## Run
```
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000. Runs offline (returns the retrieved draft answer) unless an LLM key is set.

## LLM mode (optional)
```
LLM_API_KEY=...                      # enables LLM mode
LLM_MODEL=gemini-2.5-flash           # default
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/   # default
```
Requests go to `LLM_BASE_URL + "chat/completions"`, temperature 0. On HTTP 429 it retries with
exponential backoff, then falls back to offline. Responses are cached in `outputs/llm_cache.json`.

## Layout
- `app/v1.py`: `answer_v1` (all v1 answer logic; keep unchanged for before/after comparison)
- `app/kb.py`: KB loading + TF-IDF retrieval; `app/llm.py`: LLM adapter; `app/main.py`: API
- `app/static/`: chat UI; `data/knowledge_base.json`; `tests/test_app.py`

## Test
`pytest`

## Known v1 limitations (intentional)
No safety classifier, no output checks, no low-confidence fallback, tiny literal emergency keyword list.
