import httpx

from app import llm


class _Resp:
    def __init__(self, code, text="ok"):
        self.status_code, self._text = code, text

    def json(self):
        return {"choices": [{"message": {"content": self._text}}]}


def _setup(monkeypatch, tmp_path, codes):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(llm, "CACHE_PATH", tmp_path / "cache.json")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    calls = iter(codes)
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(next(calls)))


def test_503_is_retried_then_succeeds(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, [503, 503, 200])
    assert llm.chat([{"role": "user", "content": "hi"}]) == "ok"


def test_persistent_503_falls_back_to_none(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, [503] * 4)
    assert llm.chat([{"role": "user", "content": "hi"}]) is None


def test_other_errors_still_fail_fast(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, [404])
    assert llm.chat([{"role": "user", "content": "hi"}]) is None
