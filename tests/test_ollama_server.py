import pytest

from planner import ollama_server as srv
from planner.config import settings


def test_configured_wins(monkeypatch, tmp_path):
    monkeypatch.setattr(srv.shutil, "which", lambda name: "/usr/bin/ollama")
    assert srv.find_ollama_bin("C:/custom/ollama.exe") == "C:/custom/ollama.exe"


def test_which_before_localappdata(monkeypatch, tmp_path):
    exe = tmp_path / "Programs" / "Ollama" / "ollama.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(srv.shutil, "which", lambda name: "/usr/bin/ollama")
    assert srv.find_ollama_bin(None) == "/usr/bin/ollama"


def test_localappdata_fallback(monkeypatch, tmp_path):
    exe = tmp_path / "Programs" / "Ollama" / "ollama.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(srv.shutil, "which", lambda name: None)
    assert srv.find_ollama_bin(None) == str(exe)


def test_nothing_found(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(srv.shutil, "which", lambda name: None)
    assert srv.find_ollama_bin(None) is None


def test_closed_port_no_binary(monkeypatch):
    monkeypatch.setattr(srv, "port_open", lambda host, port: False)
    monkeypatch.setattr(srv, "find_ollama_bin", lambda configured: None)
    monkeypatch.setattr(srv.subprocess, "Popen", lambda *a, **k: pytest.fail("Popen called"))
    with pytest.raises(srv.OllamaUnavailable, match="bulunamadı"):
        srv.ensure_ollama("http://localhost:11434/v1", 1)


def test_open_port_no_popen(monkeypatch):
    monkeypatch.setattr(srv, "port_open", lambda host, port: True)
    monkeypatch.setattr(srv, "wait_ready", lambda host, port, t: True)
    monkeypatch.setattr(srv.subprocess, "Popen", lambda *a, **k: pytest.fail("Popen called"))
    assert srv.ensure_ollama(settings.llm.base_url, 1) is False


def test_closed_port_starts_process(monkeypatch):
    calls = []
    monkeypatch.setattr(srv, "port_open", lambda host, port: False)
    monkeypatch.setattr(srv, "find_ollama_bin", lambda configured: "ollama-bin")
    monkeypatch.setattr(srv.subprocess, "Popen", lambda *a, **k: calls.append(a[0]))
    monkeypatch.setattr(srv, "wait_ready", lambda host, port, t: True)
    assert srv.ensure_ollama("http://localhost:11434/v1", 1) is True
    assert calls == [["ollama-bin", "serve"]]


def test_not_ready_raises(monkeypatch):
    monkeypatch.setattr(srv, "port_open", lambda host, port: True)
    monkeypatch.setattr(srv, "wait_ready", lambda host, port, t: False)
    with pytest.raises(srv.OllamaUnavailable, match="hazır olmadı"):
        srv.ensure_ollama("http://localhost:11434/v1", 1)
