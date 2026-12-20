import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from build_desktop import generate_icon

ROOT = Path(__file__).resolve().parent
RELEASE_DIR = ROOT / "release"
APP_BUNDLE_DIR = RELEASE_DIR / "app"
OFFLINE_OUT_DIR = RELEASE_DIR / "offline"
CACHE_DIR = ROOT / "build_cache"
ICON_PATH = ROOT / "assets" / "app.ico"
OLLAMA_SETUP_URL = "https://ollama.com/download/OllamaSetup.exe"

PS_ONLINE_SCRIPT = (
    "$exe = Join-Path $env:LOCALAPPDATA 'Programs\\Ollama\\ollama.exe'\n"
    "if (-not (Get-Command ollama -ErrorAction SilentlyContinue) -and -not (Test-Path $exe)) {\n"
    "    $tmp = Join-Path $env:TEMP 'OllamaSetup.exe'\n"
    "    curl.exe -L 'https://ollama.com/download/OllamaSetup.exe' -o $tmp\n"
    "    Start-Process $tmp -ArgumentList '/VERYSILENT' -Wait\n"
    "    Remove-Item $tmp -Force -ErrorAction SilentlyContinue\n"
    "}\n"
)

PS_OFFLINE_SCRIPT = (
    "param([string]$SetupExe)\n"
    "$exe = Join-Path $env:LOCALAPPDATA 'Programs\\Ollama\\ollama.exe'\n"
    "if (-not (Get-Command ollama -ErrorAction SilentlyContinue) -and -not (Test-Path $exe)) {\n"
    "    Start-Process $SetupExe -ArgumentList '/VERYSILENT' -Wait\n"
    "}\n"
)


def find_iscc() -> Path | None:
    found = shutil.which("iscc")
    if found:
        return Path(found)
    candidates = [
        Path("C:/Program Files (x86)/Inno Setup 6/ISCC.exe"),
        Path("C:/Program Files/Inno Setup 6/ISCC.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def ensure_ollama_setup() -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = CACHE_DIR / "OllamaSetup.exe"
    if dst.is_file() and dst.stat().st_size > 10 * 1024 * 1024:
        print(f"OK: Кэш OllamaSetup.exe -> {dst}")
        return dst
    print("Скачивание OllamaSetup.exe...")
    urllib.request.urlretrieve(OLLAMA_SETUP_URL, dst)
    return dst


def build_onedir_bundle() -> None:
    generate_icon(ICON_PATH)
    if APP_BUNDLE_DIR.exists():
        shutil.rmtree(APP_BUNDLE_DIR, ignore_errors=True)
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    dist_tmp = ROOT / "dist_rel"
    work_tmp = ROOT / "build_rel"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--noconsole",
        "--name",
        "BI_Assistant",
        "--icon",
        str(ICON_PATH),
        "--distpath",
        str(dist_tmp),
        "--workpath",
        str(work_tmp),
        "--collect-all",
        "streamlit",
        "--collect-all",
        "webview",
        "--collect-all",
        "plotly",
        "--collect-all",
        "altair",
        "--copy-metadata",
        "streamlit",
        "--copy-metadata",
        "pydantic",
        "--copy-metadata",
        "ollama",
        "--collect-all",
        "ollama",
        "--collect-all",
        "pydantic",
        "--collect-all",
        "pydantic_core",
        "--collect-all",
        "httpx",
        "--collect-all",
        "httpcore",
        "--collect-all",
        "anyio",
        "--collect-all",
        "certifi",
        str(ROOT / "launcher.py"),
    ]
    print("Сборка --onedir бандла...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    shutil.move(str(dist_tmp / "BI_Assistant"), str(APP_BUNDLE_DIR))
    for tmp in (dist_tmp, work_tmp, ROOT / "BI_Assistant.spec"):
        if tmp.is_dir():
            shutil.rmtree(tmp, ignore_errors=True)
        elif tmp.exists():
            tmp.unlink()

    for rel_file in ["app.py", "config.py", "schemas.py"]:
        shutil.copy2(ROOT / rel_file, APP_BUNDLE_DIR / rel_file)
    shutil.copytree(
        ROOT / "core",
        APP_BUNDLE_DIR / "core",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copytree(ROOT / ".streamlit", APP_BUNDLE_DIR / ".streamlit")
    shutil.copytree(ROOT / "assets", APP_BUNDLE_DIR / "assets")
    (APP_BUNDLE_DIR / "data").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "data" / "factory.db", APP_BUNDLE_DIR / "data" / "factory.db")
    print(f"OK: Бандл готов -> {APP_BUNDLE_DIR}")


def write_iss_scripts(
    offline_ready: bool,
    ollama_setup_path: Path | None,
) -> tuple[Path, Path]:
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    OFFLINE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    ps_online_path = RELEASE_DIR / "install_ollama_online.ps1"
    ps_offline_path = RELEASE_DIR / "install_ollama_offline.ps1"
    ps_online_path.write_text(PS_ONLINE_SCRIPT, encoding="utf-8-sig")
    ps_offline_path.write_text(PS_OFFLINE_SCRIPT, encoding="utf-8-sig")

    app_name = "BI-ассистент цеха"
    common_setup = "\n".join(
        [
            "[Setup]",
            "AppId={{B7E49C12-4F2A-4D91-9A3E-81C0D5F24B10}",
            f"AppName={app_name}",
            "AppVersion=1.0.0",
            r"DefaultDirName={localappdata}\Programs\BI_Assistant",
            f"DefaultGroupName={app_name}",
            "PrivilegesRequired=lowest",
            "Compression=lzma2/fast",
            "SolidCompression=no",
            "WizardStyle=modern",
            f"SetupIconFile={ICON_PATH}",
            r"UninstallDisplayIcon={app}\BI_Assistant.exe",
        ]
    )
    common_body = "\n".join(
        [
            "[Languages]",
            r'Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"',
            "[Tasks]",
            'Name: "desktopicon"; '
            'Description: "Создать ярлык '
            'на Рабочем столе"; '
            'GroupDescription: "Дополнительные '
            'значки:"',
            "[Icons]",
            f'Name: "{{group}}\\{app_name}"; Filename: "{{app}}\\BI_Assistant.exe"',
            f'Name: "{{autodesktop}}\\{app_name}"; Filename: "{{app}}\\BI_Assistant.exe"; Tasks: desktopicon',
            "[Files]",
            f'Source: "{APP_BUNDLE_DIR}\\*"; DestDir: "{{app}}"; '
            "Flags: ignoreversion recursesubdirs createallsubdirs",
        ]
    )

    online_iss = RELEASE_DIR / "installer_online.iss"
    online_txt = "\n".join(
        [
            common_setup,
            "OutputDir=.",
            "OutputBaseFilename=BI_Assistant_Setup_Online",
            common_body,
            f'Source: "{ps_online_path}"; DestDir: "{{tmp}}"; Flags: deleteafterinstall',
            "[Run]",
            'Filename: "powershell.exe"; '
            'Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{tmp}\\install_ollama_online.ps1"""; '
            'StatusMsg: "Проверка и '
            'установка Ollama..."; '
            "Flags: runhidden waituntilterminated",
            'Filename: "{app}\\BI_Assistant.exe"; '
            f'Description: "Запустить {app_name}"; '
            "Flags: nowait postinstall skipifsilent",
        ]
    )
    online_iss.write_text(online_txt + "\n", encoding="utf-8-sig")

    models_src = ROOT / "ollama_models"
    extra_files = [
        f'Source: "{ps_offline_path}"; DestDir: "{{tmp}}"; Flags: deleteafterinstall',
    ]
    if offline_ready and ollama_setup_path is not None:
        extra_files.append(f'Source: "{ollama_setup_path}"; DestDir: "{{tmp}}"; Flags: deleteafterinstall')
        extra_files.append(
            f'Source: "{models_src}\\*"; DestDir: "{{app}}\\ollama_models"; '
            "Flags: ignoreversion recursesubdirs createallsubdirs"
        )

    offline_iss = RELEASE_DIR / "installer_offline.iss"
    offline_txt = "\n".join(
        [
            common_setup,
            "OutputDir=offline",
            "OutputBaseFilename=BI_Assistant_Setup_Offline_Full",
            "DiskSpanning=yes",
            common_body,
            *extra_files,
            "[Run]",
            'Filename: "powershell.exe"; '
            'Parameters: "-NoProfile -ExecutionPolicy Bypass '
            '-File ""{tmp}\\install_ollama_offline.ps1"" '
            '-SetupExe ""{tmp}\\OllamaSetup.exe"""; '
            'StatusMsg: "Установка Ollama (offline)..."; '
            "Flags: runhidden waituntilterminated",
            'Filename: "{app}\\BI_Assistant.exe"; '
            f'Description: "Запустить {app_name}"; '
            "Flags: nowait postinstall skipifsilent",
        ]
    )
    offline_iss.write_text(offline_txt + "\n", encoding="utf-8-sig")
    return online_iss, offline_iss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--online-only", action="store_true")
    parser.add_argument("--offline-only", action="store_true")
    args = parser.parse_args()

    build_onedir_bundle()
    need_offline = not args.online_only
    need_online = not args.offline_only

    ollama_setup: Path | None = None
    if need_offline:
        if not (ROOT / "ollama_models").is_dir():
            raise FileNotFoundError("ollama_models/ not found for offline build")
        ollama_setup = ensure_ollama_setup()

    online_iss, offline_iss = write_iss_scripts(need_offline, ollama_setup)
    iscc = find_iscc()
    if iscc is None:
        print("Inno Setup (ISCC.exe) not found. Install: winget install --id JRSoftware.InnoSetup -e")
        return

    if need_online:
        subprocess.run([str(iscc), str(online_iss)], check=True)
    if need_offline:
        subprocess.run([str(iscc), str(offline_iss)], check=True)
    print("OK: Installers built in release/")


if __name__ == "__main__":
    main()
