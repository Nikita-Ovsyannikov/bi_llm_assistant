import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TextIO

ROOT = Path(__file__).resolve().parent
DEFAULT_LOG_FILE = ROOT / "logs" / "ci_last.txt"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

ALL_STEPS = ("ruff", "format", "style", "vulture", "mypy", "contracts", "pytest")
TOOL_REQUIREMENTS: dict[str, str] = {
    "ruff": "ruff",
    "format": "ruff",
    "vulture": "vulture",
    "mypy": "mypy",
    "pytest": "pytest",
}


class TeeLogger:
    """Дублирует вывод в stdout и в лог-файл с удалением ANSI escape-кодов."""

    def __init__(self, log_path: Path | None) -> None:
        self._file: TextIO | None = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._file = log_path.open("w", encoding="utf-8")

    def write(self, text: str = "", end: str = "\n") -> None:
        line = f"{text}{end}"
        sys.stdout.write(line)
        sys.stdout.flush()
        if self._file is not None:
            self._file.write(ANSI_RE.sub("", line))
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


@dataclass
class StepOutcome:
    name: str
    passed: bool
    returncode: int
    duration_sec: float


def _run_cmd(cmd: list[str], logger: TeeLogger) -> tuple[int, float]:
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        logger.write(raw_line, end="")
    returncode = proc.wait()
    return returncode, time.perf_counter() - t0


def _build_step_command(step: str, pytest_k: str | None) -> list[str]:
    py = sys.executable
    if step == "ruff":
        return [py, "-m", "ruff", "check", "."]
    if step == "format":
        return [py, "-m", "ruff", "format", "--check", "."]
    if step == "style":
        return [py, str(ROOT / "ci_style_guard.py")]
    if step == "vulture":
        return [py, "-m", "vulture"]
    if step == "mypy":
        return [py, "-m", "mypy", "config.py", "schemas.py", "core"]
    if step == "contracts":
        return [py, str(ROOT / "ci_style_guard.py"), "--contracts"]
    if step == "pytest":
        cmd = [py, "-m", "pytest"]
        if pytest_k:
            cmd.extend(["-k", pytest_k])
        return cmd
    raise ValueError(f"Неизвестный шаг CI: {step}")


def _resolve_steps(args: argparse.Namespace) -> list[str]:
    if args.only:
        unknown = [s for s in args.only if s not in ALL_STEPS]
        if unknown:
            raise ValueError(
                f"Неизвестные шаги в --only: {', '.join(unknown)}. Доступны: {', '.join(ALL_STEPS)}"
            )
        return list(dict.fromkeys(args.only))

    steps = list(ALL_STEPS)
    if args.fast:
        steps = [s for s in steps if s not in ("mypy", "format")]
    if args.no_format:
        steps = [s for s in steps if s != "format"]
    return steps


def _check_required_tools(steps: list[str], fix_mode: bool) -> list[str]:
    needed: set[str] = set()
    if fix_mode:
        needed.add("ruff")
    for s in steps:
        mod = TOOL_REQUIREMENTS.get(s)
        if mod:
            needed.add(mod)
    return sorted(m for m in needed if importlib.util.find_spec(m) is None)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Единый локальный CI-гейт для bi_llm_assistant (7 ступеней)."
    )
    parser.add_argument(
        "--fix", action="store_true", help="Предварительно выполнить ruff check --fix и ruff format"
    )
    parser.add_argument(
        "--fast", action="store_true", help="Быстрый цикл разработки: пропустить mypy и format"
    )
    parser.add_argument("--no-format", action="store_true", help="Пропустить только ruff format --check")
    parser.add_argument(
        "--only", nargs="+", metavar="STEP", help=f"Запустить только указанные шаги ({', '.join(ALL_STEPS)})"
    )
    parser.add_argument("-k", dest="pytest_k", default=None, help="Передать фильтр -k напрямую в pytest")
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_FILE,
        help="Путь к лог-файлу (по умолчанию logs/ci_last.txt)",
    )
    parser.add_argument("--no-log", action="store_true", help="Отключить запись лог-файла")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        steps = _resolve_steps(args)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    missing_tools = _check_required_tools(steps, args.fix)
    if missing_tools:
        print(
            f"[ERROR] Не установлены инструменты CI: {', '.join(missing_tools)}.\n"
            f"Установите командой: pip install {' '.join(missing_tools)}",
            file=sys.stderr,
        )
        return 2

    log_path = None if args.no_log else args.log_file
    logger = TeeLogger(log_path)
    t_total = time.perf_counter()

    try:
        logger.write("=" * 76)
        logger.write(f"BI-LLM-ASSISTANT LOCAL CI GATE | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.write(f"Шаги ({len(steps)}): {', '.join(steps)}")
        if log_path is not None:
            logger.write(f"Лог: {log_path}")
        logger.write("=" * 76)

        if args.fix:
            logger.write("\n[AUTO-FIX] python -m ruff check --fix . && python -m ruff format .")
            _run_cmd([sys.executable, "-m", "ruff", "check", "--fix", "."], logger)
            _run_cmd([sys.executable, "-m", "ruff", "format", "."], logger)

        outcomes: list[StepOutcome] = []
        for idx, step in enumerate(steps, start=1):
            cmd = _build_step_command(step, args.pytest_k)
            logger.write(f"\n[{idx}/{len(steps)}] STEP: {step} -> {' '.join(cmd)}")
            logger.write("-" * 76)
            rc, dur = _run_cmd(cmd, logger)
            passed = rc == 0
            outcomes.append(StepOutcome(name=step, passed=passed, returncode=rc, duration_sec=dur))
            tag = "PASS" if passed else f"FAIL (rc={rc})"
            logger.write(f"--> {step}: {tag} ({dur:.2f}s)")

        passed_cnt = sum(1 for o in outcomes if o.passed)
        total_dur = time.perf_counter() - t_total
        logger.write("\n" + "=" * 76)
        logger.write("СВОДКА CI-ГЕЙТА")
        for o in outcomes:
            status = "PASS" if o.passed else "FAIL"
            logger.write(f"  {o.name:<12} | {status:<4} | {o.duration_sec:6.2f}s")
        logger.write("-" * 76)

        if passed_cnt == len(outcomes):
            logger.write(f"ALL PASS ({passed_cnt}/{len(outcomes)}) за {total_dur:.2f}s")
            return 0

        logger.write(f"GATE FAILED ({passed_cnt}/{len(outcomes)} passed) за {total_dur:.2f}s")
        return 1
    finally:
        logger.close()


if __name__ == "__main__":
    sys.exit(main())
