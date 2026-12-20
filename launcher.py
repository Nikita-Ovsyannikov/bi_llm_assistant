import sys

if len(sys.argv) >= 4 and sys.argv[1] == "--run-streamlit":
    sys.argv = [
        "streamlit",
        "run",
        sys.argv[2],
        "--server.address",
        "127.0.0.1",
        "--server.port",
        sys.argv[3],
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--global.developmentMode",
        "false",
    ]
    from streamlit.web import cli as _stcli

    sys.exit(_stcli.main())

import atexit
import contextlib
import importlib.util
import json
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import webview

# Определяем корень проекта (работает и как .py, и как собранный .exe)
IS_FROZEN = bool(getattr(sys, "frozen", False))
APP_DIR = Path(sys.executable).resolve().parent if IS_FROZEN else Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from config import LLM_MODEL, validate_sqlite_db


def _resolve_runtime_dir() -> Path:
    try:
        probe = APP_DIR / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return APP_DIR
    except OSError:
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "BI_Assistant"
        base.mkdir(parents=True, exist_ok=True)
        return base


RUNTIME_DIR = _resolve_runtime_dir()
os.environ["BI_RUNTIME_DIR"] = str(RUNTIME_DIR)
LOG_DIR = RUNTIME_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=str(LOG_DIR / "launcher.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    encoding="utf-8",
)
log = logging.getLogger("bi_launcher")

OLLAMA_PORT = 11435
OLLAMA_BIND = f"127.0.0.1:{OLLAMA_PORT}"
OLLAMA_URL = f"http://{OLLAMA_BIND}"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Открыватель без системного прокси для локальных health-чеков
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_SPAWNED_PROCS: list[subprocess.Popen] = []
_STOP_EVENT = threading.Event()
_CLEANUP_DONE = False
_CLEANUP_LOCK = threading.Lock()


SPLASH_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #0E1117;
    color: #F8FAFC;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
  }
  .card {
    width: 480px;
    background: #161B22;
    border: 1px solid #30363D;
    border-radius: 16px;
    padding: 36px 32px;
    text-align: center;
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
  }
  .badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(37, 99, 235, 0.18);
    color: #60A5FA;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.4px;
    margin-bottom: 16px;
  }
  h1 { font-size: 21px; font-weight: 700; margin-bottom: 8px; }
  .sub { color: #94A3B8; font-size: 13px; margin-bottom: 28px; }
  .spinner {
    width: 40px;
    height: 40px;
    border: 3px solid #30363D;
    border-top-color: #3B82F6;
    border-radius: 50%;
    animation: spin 0.85s linear infinite;
    margin: 0 auto 20px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  #status {
    font-size: 14px;
    color: #E2E8F0;
    min-height: 22px;
  }
  #error {
    display: none;
    margin-top: 18px;
    padding: 12px 14px;
    border-radius: 10px;
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.4);
    color: #FCA5A5;
    font-size: 13px;
    text-align: left;
    line-height: 1.45;
    word-break: break-word;
  }
</style>
</head>
<body>
  <div class="card">
    <h1>BI-ассистент производственного цеха</h1>
    <div class="sub">Локальная аналитическая система на базе Ollama + Python</div>
    <div class="spinner" id="spinner"></div>
    <div id="status">Инициализация локального окружения...</div>
    <div id="error"></div>
  </div>
  <script>
    function setStatus(text) {
      document.getElementById("status").textContent = text;
    }
    function showError(text) {
      document.getElementById("spinner").style.display = "none";
      document.getElementById("status").textContent = "Не удалось запустить систему";
      const box = document.getElementById("error");
      box.textContent = text;
      box.style.display = "block";
    }
  </script>
</body>
</html>
"""


def _parse_cli_db_arg(argv: list[str]) -> Path | None:
    for idx, arg in enumerate(argv):
        if arg == "--db" and idx + 1 < len(argv):
            return Path(argv[idx + 1]).expanduser().resolve()
        if arg.startswith("--db="):
            return Path(arg.split("=", 1)[1]).expanduser().resolve()
        if not arg.startswith("-") and Path(arg).suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
            return Path(arg).expanduser().resolve()
    return None


def _ensure_model_pulled(window: webview.Window, model_name: str) -> tuple[bool, str]:
    try:
        with _NO_PROXY_OPENER.open(f"{OLLAMA_URL}/api/tags", timeout=3.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        installed = {m.get("name", "") for m in data.get("models", [])}
        if model_name in installed or f"{model_name}:latest" in installed:
            return True, "ok"
    except Exception as exc:
        return False, f"Ошибка проверки модели Ollama: {exc}"
    _ui_status(window, f"Первичная загрузка модели {model_name} (~2 ГБ)...")
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/pull",
        data=json.dumps({"name": model_name, "stream": True}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _NO_PROXY_OPENER.open(req, timeout=600.0) as resp:
            last_pct = -1
            for raw_ln in resp:
                if _STOP_EVENT.is_set():
                    return False, "Остановлено пользователем"
                ev = json.loads(raw_ln.decode("utf-8"))
                if ev.get("error"):
                    return False, str(ev["error"])
                tot = int(ev.get("total", 0) or 0)
                comp = int(ev.get("completed", 0) or 0)
                if tot > 0:
                    pct = int(comp * 100 / tot)
                    if pct != last_pct:
                        last_pct = pct
                        _ui_status(
                            window,
                            f"Загрузка модели {model_name}: {pct}% ({comp // 1048576} / {tot // 1048576} МБ)...",
                        )
        return True, "ok"
    except Exception as exc:
        return False, f"Не удалось скачать модель {model_name}: {exc}"


def _http_ok(url: str, timeout: float = 1.2) -> bool:
    try:
        with _NO_PROXY_OPENER.open(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _find_free_port(preferred: int = 8501) -> int:
    for port in [preferred, *list(range(preferred + 1, preferred + 20))]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_ollama_exe() -> str | None:
    bundled = APP_DIR / "ollama" / "ollama.exe"
    if bundled.is_file():
        return str(bundled)
    found = shutil.which("ollama")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(local_app) / "Programs" / "Ollama" / "ollama.exe",
        Path("C:/Program Files/Ollama/ollama.exe"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return None


def _find_venv_python() -> Path | None:
    candidates = [
        APP_DIR / ".venv" / "Scripts" / "python.exe",
        APP_DIR / "venv" / "Scripts" / "python.exe",
    ]
    for p in candidates:
        if p.exists():
            return p
    if not getattr(sys, "frozen", False):
        return Path(sys.executable)
    return None


_JOB_HANDLE: int | None = None


def _assign_to_job(proc: subprocess.Popen) -> None:
    global _JOB_HANDLE
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.windll.kernel32
        if _JOB_HANDLE is None:

            class _Basic(ctypes.Structure):
                _fields_ = [
                    ("a", ctypes.c_int64),
                    ("b", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("c", ctypes.c_size_t),
                    ("d", ctypes.c_size_t),
                    ("e", wintypes.DWORD),
                    ("f", ctypes.c_size_t),
                    ("g", wintypes.DWORD),
                    ("h", wintypes.DWORD),
                ]

            class _Io(ctypes.Structure):
                _fields_ = [(n, ctypes.c_uint64) for n in "abcdef"]

            class _Ext(ctypes.Structure):
                _fields_ = [
                    ("Basic", _Basic),
                    ("Io", _Io),
                    ("p", ctypes.c_size_t),
                    ("j", ctypes.c_size_t),
                    ("pp", ctypes.c_size_t),
                    ("pj", ctypes.c_size_t),
                ]

            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            h = k32.CreateJobObjectW(None, None)
            if h:
                info = _Ext()
                info.Basic.LimitFlags = 0x2000
                k32.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info))
                _JOB_HANDLE = int(h)
        if _JOB_HANDLE:
            k32.AssignProcessToJobObject(_JOB_HANDLE, int(proc._handle))
    except Exception as exc:
        log.warning("Job Object unavailable: %s", exc)


def _kill_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
                timeout=5,
            )
        else:
            proc.terminate()
            proc.wait(timeout=3)
    except Exception as exc:
        log.warning("Ошибка остановки PID=%s: %s", proc.pid, exc)


def cleanup_processes() -> None:
    global _CLEANUP_DONE
    with _CLEANUP_LOCK:
        if _CLEANUP_DONE:
            return
        _CLEANUP_DONE = True
        _STOP_EVENT.set()
        log.info("Завершение фоновых процессов (%d шт.)...", len(_SPAWNED_PROCS))
        for proc in reversed(_SPAWNED_PROCS):
            _kill_process_tree(proc)
        _SPAWNED_PROCS.clear()


atexit.register(cleanup_processes)


def _ui_status(window: webview.Window, text: str) -> None:
    log.info("STATUS: %s", text)
    if _STOP_EVENT.is_set():
        return
    with contextlib.suppress(Exception):
        window.evaluate_js(f"setStatus({json.dumps(text)})")


def _ui_error(window: webview.Window, text: str) -> None:
    log.error("ERROR: %s", text)
    if _STOP_EVENT.is_set():
        return
    with contextlib.suppress(Exception):
        window.evaluate_js(f"showError({json.dumps(text)})")


def _wait_until(check_fn, timeout_sec: float, step: float = 0.3) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if _STOP_EVENT.is_set():
            return False
        if check_fn():
            return True
        time.sleep(step)
    return False


def _bootstrap_services(window: webview.Window) -> None:
    try:
        # 1. Проверяем наличие app.py и Python из .venv
        app_py = APP_DIR / "app.py"
        if not app_py.exists():
            _ui_error(window, f"Не найден файл {app_py}. Запускайте BI_Assistant.exe из корня проекта.")
            return

        custom_db = _parse_cli_db_arg(sys.argv[1:])
        if custom_db is not None:
            ok_db, msg_db = validate_sqlite_db(custom_db)
            if not ok_db:
                _ui_error(window, f"Некорректная БД {custom_db}: {msg_db}")
                return
            os.environ["BI_DB_PATH"] = str(custom_db)
            _ui_status(window, f"Подключена БД: {custom_db.name} ({msg_db})")

        # 2. Поднимаем изолированный сервер Ollama (если ещё не поднят на 11435)
        if _http_ok(f"{OLLAMA_URL}/api/tags"):
            _ui_status(window, f"Локальная Ollama уже активна на порту {OLLAMA_PORT}")
        else:
            ollama_exe = _find_ollama_exe()
            if not ollama_exe:
                _ui_error(
                    window,
                    "Не найден исполняемый файл ollama.exe. Установите Ollama или добавьте её в PATH.",
                )
                return

            bundled_models = APP_DIR / "ollama_models"
            models_dir = bundled_models if bundled_models.is_dir() else (RUNTIME_DIR / "ollama_models")
            models_dir.mkdir(parents=True, exist_ok=True)
            _ui_status(window, "Запуск локального сервера Ollama (127.0.0.1:11435)...")

            ollama_env = os.environ.copy()
            ollama_env["OLLAMA_MODELS"] = str(models_dir)
            ollama_env["OLLAMA_HOST"] = OLLAMA_BIND
            ollama_env["NO_PROXY"] = ollama_env["no_proxy"] = "127.0.0.1,localhost"

            with open(LOG_DIR / "ollama.log", "w", encoding="utf-8") as ollama_log:
                p_ollama = subprocess.Popen(
                    [ollama_exe, "serve"],
                    cwd=str(APP_DIR),
                    env=ollama_env,
                    stdout=ollama_log,
                    stderr=subprocess.STDOUT,
                    creationflags=CREATE_NO_WINDOW,
                )
            _SPAWNED_PROCS.append(p_ollama)
            _assign_to_job(p_ollama)

            if not _wait_until(lambda: _http_ok(f"{OLLAMA_URL}/api/tags"), timeout_sec=25.0):
                if not _STOP_EVENT.is_set():
                    _ui_error(window, f"Ollama не ответила за 25 сек. Подробности в {LOG_DIR / 'ollama.log'}")
                return

        if _STOP_EVENT.is_set():
            return

        # 3. Запускаем Streamlit на свободном локальном порту
        ok_m, msg_m = _ensure_model_pulled(window, LLM_MODEL)
        if not ok_m:
            if not _STOP_EVENT.is_set():
                _ui_error(window, msg_m)
            return

        st_port = _find_free_port(8501)
        st_url = f"http://127.0.0.1:{st_port}"
        _ui_status(window, f"Запуск аналитического движка и интерфейса (порт {st_port})...")

        st_env = os.environ.copy()
        st_env["OLLAMA_HOST"] = OLLAMA_URL
        st_env.setdefault("LLM_MODEL", LLM_MODEL)
        st_env.setdefault("OLLAMA_NUM_THREAD", "8")
        st_env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
        st_env["NO_PROXY"] = st_env["no_proxy"] = "127.0.0.1,localhost"

        if IS_FROZEN and importlib.util.find_spec("streamlit") is not None:
            st_cmd = [sys.executable, "--run-streamlit", str(app_py), str(st_port)]
        else:
            venv_python = _find_venv_python()
            if not venv_python:
                _ui_error(window, f"Не найдено виртуальное окружение .venv в папке {APP_DIR}.")
                return
            st_cmd = [
                str(venv_python),
                "-m",
                "streamlit",
                "run",
                str(app_py),
                "--server.address",
                "127.0.0.1",
                "--server.port",
                str(st_port),
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
                "--global.developmentMode",
                "false",
            ]
        with open(LOG_DIR / "streamlit.log", "w", encoding="utf-8") as st_log:
            p_st = subprocess.Popen(
                st_cmd,
                cwd=str(APP_DIR),
                env=st_env,
                stdout=st_log,
                stderr=subprocess.STDOUT,
                creationflags=CREATE_NO_WINDOW,
            )
        _SPAWNED_PROCS.append(p_st)
        _assign_to_job(p_st)

        if not _wait_until(lambda: _http_ok(f"{st_url}/_stcore/health"), timeout_sec=45.0):
            if not _STOP_EVENT.is_set():
                _ui_error(
                    window, f"Streamlit не запустился за 45 сек. Подробности в {LOG_DIR / 'streamlit.log'}"
                )
            return

        if _STOP_EVENT.is_set():
            return

        # 4. Переключаем нативное окно на готовый интерфейс
        _ui_status(window, "Открытие BI-интерфейса...")
        time.sleep(0.3)
        window.load_url(st_url)

    except Exception as exc:
        _ui_error(window, f"Внутренняя ошибка лаунчера: {exc}\nЛог: {LOG_DIR / 'launcher.log'}")


def _get_screen_work_area() -> tuple[int, int, int, int]:
    """Возвращает (x, y, width, height) рабочей области основного экрана без панели задач."""
    screens = []
    try:
        screens = webview.screens
    except Exception as exc:
        log.warning("Не удалось получить webview.screens: %s", exc)

    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            rect = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                w = int(rect.right - rect.left)
                h = int(rect.bottom - rect.top)
                if w >= 800 and h >= 600:
                    return int(rect.left), int(rect.top), w, h
        except Exception as exc:
            log.warning("Не удалось прочитать SPI_GETWORKAREA: %s", exc)

    if screens:
        primary = screens[0]
        return 0, 0, int(primary.width), int(primary.height)

    return 0, 0, 1360, 860


def main() -> None:
    log.info("=== Запуск BI-ассистента из %s ===", APP_DIR)
    with contextlib.suppress(Exception):
        webview.settings["ALLOW_DOWNLOADS"] = True

    x, y, width, height = _get_screen_work_area()
    log.info("Размер окна по экрану: %dx%d (pos=%d,%d)", width, height, x, y)

    window = webview.create_window(
        title="BI-ассистент производственного цеха",
        html=SPLASH_HTML,
        x=x,
        y=y,
        width=width,
        height=height,
        min_size=(1024, 680),
        background_color="#0E1117",
        maximized=True,
    )
    window.events.closed += lambda: cleanup_processes()

    try:
        webview.start(func=_bootstrap_services, args=(window,))
    finally:
        cleanup_processes()


if __name__ == "__main__":
    main()
