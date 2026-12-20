import argparse
import ast
import re
import sqlite3
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent

SKIP_DIRS = {
    ".venv",
    "release",
    "build_cache",
    "dist_rel",
    "build_rel",
    "venv",
    "ollama_models",
    "logs",
    "build",
    "dist",
    "assets",
    "__pycache__",
    ".pytest_cache",
    ".git",
}

PROD_PATHS = ("config.py", "schemas.py", "app.py", "launcher.py", "core")

FORBIDDEN_CLOUD_PATTERNS = [
    (
        re.compile(r"\b(?:import|from)\s+(?:openai|anthropic|google\.generativeai|groq|cohere)\b"),
        "импорт облачного LLM SDK",
    ),
    (
        re.compile(
            r"api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com|api\.deepseek\.com|api\.x\.ai",
            re.IGNORECASE,
        ),
        "URL внешнего облачного LLM API",
    ),
]


def iter_project_py_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        rel_parts = set(path.relative_to(root).parts[:-1])
        if rel_parts & SKIP_DIRS:
            continue
        files.append(path)
    return files


def iter_prod_py_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for item in PROD_PATHS:
        p = root / item
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
    return files


def check_style(root: Path = ROOT) -> list[str]:
    """Проверяет локальные правила стиля, чистоты ядра и отсутствия облачных API."""
    errors: list[str] = []

    for path in iter_project_py_files(root):
        rel = path.relative_to(root).as_posix()
        raw = path.read_bytes()

        # 1. Запрет UTF-8 BOM
        if raw.startswith(b"\xef\xbb\xbf"):
            errors.append(f"{rel}: файл сохранён с UTF-8 BOM (используйте UTF-8 без BOM)")

        try:
            text = raw.decode("utf-8").removeprefix(chr(0xFEFF))
        except UnicodeDecodeError as exc:
            errors.append(f"{rel}: некорректная кодировка UTF-8 ({exc})")
            continue

        # 2. Запрет pd.Timedelta (вызывает DeprecationWarning на NumPy 2+)
        if path.name not in {"ci_style_guard.py", "test_ci_style_guard.py"} and "pd.Timedelta(" in text:
            errors.append(f"{rel}: используйте datetime.timedelta вместо pd.Timedelta()")

        # 3. AST-проверки: запрет bare except и print() внутри core/
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            errors.append(f"{rel}: синтаксическая ошибка ({exc})")
            continue

        in_core = path.relative_to(root).parts[0] == "core"
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                errors.append(f"{rel}:{node.lineno}: запрещён голый 'except:' — укажите тип исключения")
            if (
                in_core
                and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                errors.append(
                    f"{rel}:{node.lineno}: запрещён print() в модуле core/ (используйте logging или возврат значений)"
                )

    # 4. Проверка закрытого контура в продакшн-файлах
    for path in iter_prod_py_files(root):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8-sig")
        for pat, desc in FORBIDDEN_CLOUD_PATTERNS:
            if pat.search(text):
                errors.append(f"{rel}: нарушение закрытого контура — обнаружен {desc}")

    return errors


def _is_loopback_host(url_or_host: str) -> bool:
    candidate = url_or_host.strip()
    if "://" not in candidate:
        candidate = f"http://{candidate}"
    host = (urlparse(candidate).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def check_contracts(root: Path = ROOT) -> list[str]:
    """Проверяет живой оффлайн-контракт: Streamlit config, config.py и целостность factory.db."""
    errors: list[str] = []

    # 1. Проверка .streamlit/config.toml (отключённая телеметрия)
    st_cfg_path = root / ".streamlit" / "config.toml"
    if not st_cfg_path.is_file():
        errors.append(".streamlit/config.toml отсутствует")
    else:
        try:
            st_cfg = tomllib.loads(st_cfg_path.read_text(encoding="utf-8"))
            if st_cfg.get("browser", {}).get("gatherUsageStats") is not False:
                errors.append(".streamlit/config.toml: требуется [browser] gatherUsageStats = false")
        except Exception as exc:
            errors.append(f".streamlit/config.toml: ошибка парсинга ({exc})")

    # 2. Проверка config.py (loopback Ollama + справочник станков)
    sys.path.insert(0, str(root))
    try:
        import config

        if not _is_loopback_host(config.OLLAMA_HOST):
            errors.append(
                f"config.py: OLLAMA_HOST='{config.OLLAMA_HOST}' не указывает на loopback (127.0.0.1/localhost)"
            )

        mids = [m["machine_id"] for m in config.MACHINES_META]
        if len(mids) != len(set(mids)) or not mids:
            errors.append("config.py: дублирующиеся или пустые machine_id в MACHINES_META")
        if any(int(m["rate_per_hour"]) <= 0 for m in config.MACHINES_META):
            errors.append("config.py: rate_per_hour должен быть > 0 для всех станков")
        db_path = Path(config.DB_PATH)
        if not db_path.is_absolute():
            db_path = root / db_path
    except Exception as exc:
        errors.append(f"config.py: ошибка импорта ({exc})")
        return errors

    # 3. Контракт живой базы data/factory.db
    if not db_path.is_file():
        errors.append(f"БД не найдена: {db_path}")
        return errors

    required_tables = {"machines", "shifts", "orders", "production_hourly", "downtimes", "incidents"}
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        existing = {
            row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        missing = required_tables - existing
        if missing:
            errors.append(f"factory.db: отсутствуют таблицы {sorted(missing)}")
            return errors

        prod_cnt = int(cur.execute("SELECT COUNT(*) FROM production_hourly").fetchone()[0])
        shifts_cnt = int(cur.execute("SELECT COUNT(*) FROM shifts").fetchone()[0])
        if prod_cnt != 8640:
            errors.append(f"factory.db: ожидалось 8640 строк в production_hourly, найдено {prod_cnt}")
        if shifts_cnt != 120:
            errors.append(f"factory.db: ожидалось 120 смен в shifts, найдено {shifts_cnt}")

        lost_min = int(
            cur.execute("SELECT COALESCE(SUM(60 - run_minutes), 0) FROM production_hourly").fetchone()[0]
        )
        dt_min = int(cur.execute("SELECT COALESCE(SUM(duration_min), 0) FROM downtimes").fetchone()[0])
        if lost_min != dt_min:
            errors.append(
                f"factory.db: рассинхрон простоев — SUM(60 - run_minutes)={lost_min}, SUM(downtimes)={dt_min}"
            )
    finally:
        conn.close()

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Локальный style-guard и проверка оффлайн-контрактов.")
    parser.add_argument(
        "--contracts", action="store_true", help="Проверить живую БД и оффлайн-конфиги вместо стиля"
    )
    args = parser.parse_args()

    mode_name = "contracts" if args.contracts else "style"
    errors = check_contracts(ROOT) if args.contracts else check_style(ROOT)

    if errors:
        print(f"[FAIL] {mode_name}: обнаружено нарушений — {len(errors)}")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"[OK] {mode_name}: нарушений не обнаружено")
    return 0


if __name__ == "__main__":
    sys.exit(main())
