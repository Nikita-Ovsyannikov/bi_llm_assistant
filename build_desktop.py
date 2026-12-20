import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
ICON_PATH = ASSETS_DIR / "app.ico"


def generate_icon(path: Path) -> None:
    """Генерирует минималистичную тёмную иконку BI-дашборда (256x256 -> multi-size .ico)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Тёмно-графитовый скруглённый фон
    draw.rounded_rectangle(
        [(12, 12), (244, 244)], radius=48, fill=(15, 23, 42, 255), outline=(59, 130, 246, 255), width=8
    )

    # 3 столбца аналитического графика (синий, изумрудный, янтарный/красный акцент)
    draw.rounded_rectangle([(56, 132), (96, 206)], radius=10, fill=(59, 130, 246, 255))
    draw.rounded_rectangle([(108, 86), (148, 206)], radius=10, fill=(34, 197, 94, 255))
    draw.rounded_rectangle([(160, 108), (200, 206)], radius=10, fill=(239, 68, 68, 255))

    # Акцентная «AI-искра» в правом верхнем углу
    draw.ellipse([(178, 46), (208, 76)], fill=(96, 165, 250, 255))

    img.save(
        path,
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )
    print(f"OK: Иконка создана -> {path}")


def create_vbs_fallback() -> None:
    """Резервный запуск без консоли и без .exe (на случай жёсткого антивируса на чужом ПК)."""
    vbs_path = ROOT / "Запуск_без_EXE.vbs"
    vbs_code = (
        'Set fso = CreateObject("Scripting.FileSystemObject")\r\n'
        "base = fso.GetParentFolderName(WScript.ScriptFullName)\r\n"
        'Set sh = CreateObject("WScript.Shell")\r\n'
        "sh.CurrentDirectory = base\r\n"
        'sh.Run """" & base & "\\.venv\\Scripts\\pythonw.exe"" """ & base & "\\launcher.py""", 0, False\r\n'
    )
    vbs_path.write_text(vbs_code, encoding="cp1251")
    print(f"OK: Резервный лаунчер создан -> {vbs_path}")


def build_exe() -> None:
    generate_icon(ICON_PATH)
    create_vbs_fallback()

    # Исключаем тяжёлые пакеты проекта — они запускаются внутри .venv, а не внутри тонкого .exe
    excludes = [
        "pandas",
        "numpy",
        "plotly",
        "streamlit",
        "pyarrow",
        "scipy",
        "matplotlib",
        "pytest",
        "altair",
        "tornado",
        "PIL",
        "ollama",
        "pydantic",
    ]
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--noconsole",
        "--name",
        "BI_Assistant",
        "--icon",
        str(ICON_PATH),
        "--collect-all",
        "webview",
    ]
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "launcher.py"))

    print("Сборка BI_Assistant.exe...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    built_exe = ROOT / "dist" / "BI_Assistant.exe"
    target_exe = ROOT / "BI_Assistant.exe"
    if target_exe.exists():
        target_exe.unlink()
    shutil.move(str(built_exe), str(target_exe))

    # Чистим временные артефакты сборки
    for tmp in (ROOT / "build", ROOT / "dist", ROOT / "BI_Assistant.spec"):
        if tmp.is_dir():
            shutil.rmtree(tmp, ignore_errors=True)
        elif tmp.exists():
            tmp.unlink()

    size_mb = target_exe.stat().st_size / (1024 * 1024)
    print(f"\nГОТОВО: {target_exe} ({size_mb:.1f} МБ)")


if __name__ == "__main__":
    build_exe()
