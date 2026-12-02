"""Install a per-user scheduler using each platform's service manager."""

import hashlib
import os
import plistlib
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from ppe_detection.jobs import Workspace


def service_name(workspace: Workspace) -> str:
    installation = hashlib.sha256(os.fsencode(workspace.root)).hexdigest()[:12]
    return f"ppe-detection-{installation}"


def command(workspace: Workspace) -> list[str]:
    result = [sys.executable, "-m", "ppe_detection.scheduler", "run", "--root", str(workspace.root)]
    for key, value in workspace.settings.items():
        result.extend((f"--{key}", value))
    return result


def execute(*args: str, tolerate_failure: bool = False) -> subprocess.CompletedProcess:
    result = subprocess.run(args, capture_output=True, text=True, errors="replace", check=False)
    if result.returncode and not tolerate_failure:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{args[0]}: {detail or result.returncode}")
    return result


def launch_agent(label: str, argv: list[str], root: Path) -> bytes:
    return plistlib.dumps(
        {
            "Label": label,
            "ProgramArguments": argv,
            "WorkingDirectory": str(root),
            "RunAtLoad": True,
            "KeepAlive": True,
            "ThrottleInterval": 10,
            "StandardOutPath": str(root / "service.stdout.log"),
            "StandardErrorPath": str(root / "service.stderr.log"),
        }
    )


def mac_manage(action: str, workspace: Workspace, label: str) -> None:
    label = "local." + label
    plist = Path.home() / "Library/LaunchAgents" / f"{label}.plist"
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{label}"
    if action == "install":
        plist.parent.mkdir(parents=True, exist_ok=True)
        if execute("launchctl", "print", target, tolerate_failure=True).returncode == 0:
            execute("launchctl", "bootout", target)
        plist.write_bytes(launch_agent(label, command(workspace), workspace.root))
        execute("launchctl", "enable", target)
        execute("launchctl", "bootstrap", domain, str(plist))
    elif action == "start":
        if not plist.is_file():
            raise RuntimeError("Сначала установите службу командой install.")
        execute("launchctl", "enable", target)
        if execute("launchctl", "print", target, tolerate_failure=True).returncode:
            execute("launchctl", "bootstrap", domain, str(plist))
    elif execute("launchctl", "print", target, tolerate_failure=True).returncode == 0:
        execute("launchctl", "bootout", target)
    if action == "remove":
        plist.unlink(missing_ok=True)


def systemd_quote(text: str) -> str:
    text = text.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    text = text.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return f'"{text}"'


def systemd_unit(argv: list[str]) -> str:
    args = " ".join(systemd_quote(part) for part in argv)
    # The colon prefix disables environment substitution in literal paths.
    return (
        "[Unit]\nDescription=PPE Detection scheduler\n\n"
        "[Service]\n"
        f"ExecStart=:{args}\nRestart=on-failure\nRestartSec=10s\nKillMode=process\n\n"
        "[Install]\nWantedBy=default.target\n"
    )


def linux_manage(action: str, workspace: Workspace, label: str) -> None:
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    unit = config / "systemd/user" / f"{label}.service"
    prefix = ("systemctl", "--user")
    if action == "install":
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(systemd_unit(command(workspace)), encoding="utf-8")
        execute(*prefix, "daemon-reload")
        execute(*prefix, "enable", unit.name)
        execute(*prefix, "restart", unit.name)
    elif action == "remove":
        if unit.exists():
            execute(*prefix, "disable", "--now", unit.name)
            unit.unlink()
            execute(*prefix, "daemon-reload")
    else:
        execute(*prefix, action, unit.name)


def windows_task(argv: list[str], root: Path, user: str) -> bytes:
    task = ET.Element(
        "Task", {"version": "1.2", "xmlns": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    )

    def add(parent: ET.Element, tag: str, text: str) -> None:
        ET.SubElement(parent, tag).text = text

    trigger = ET.SubElement(ET.SubElement(task, "Triggers"), "LogonTrigger")
    add(trigger, "UserId", user)
    principal = ET.SubElement(ET.SubElement(task, "Principals"), "Principal", {"id": "Owner"})
    add(principal, "UserId", user)
    add(principal, "LogonType", "InteractiveToken")
    add(principal, "RunLevel", "LeastPrivilege")
    settings = ET.SubElement(task, "Settings")
    add(settings, "MultipleInstancesPolicy", "IgnoreNew")
    add(settings, "DisallowStartIfOnBatteries", "false")
    add(settings, "StopIfGoingOnBatteries", "false")
    add(settings, "ExecutionTimeLimit", "PT0S")
    restart = ET.SubElement(settings, "RestartOnFailure")
    add(restart, "Interval", "PT1M")
    add(restart, "Count", "3")
    action = ET.SubElement(ET.SubElement(task, "Actions", {"Context": "Owner"}), "Exec")
    add(action, "Command", argv[0])
    add(action, "Arguments", subprocess.list2cmdline(argv[1:]))
    add(action, "WorkingDirectory", str(root))
    return ET.tostring(task, encoding="utf-16", xml_declaration=True)


def windows_manage(action: str, workspace: Workspace, label: str) -> None:
    name = "\\" + label
    if action == "install":
        user = execute("whoami").stdout.strip()
        xml = workspace.root / "scheduler-task.xml"
        xml.write_bytes(windows_task(command(workspace), workspace.root, user))
        execute("schtasks", "/End", "/TN", name, tolerate_failure=True)
        execute("schtasks", "/Create", "/TN", name, "/XML", str(xml), "/F")
        execute("schtasks", "/Run", "/TN", name)
    elif action == "remove":
        if execute("schtasks", "/Query", "/TN", name, tolerate_failure=True).returncode == 0:
            execute("schtasks", "/End", "/TN", name, tolerate_failure=True)
            execute("schtasks", "/Delete", "/TN", name, "/F")
        (workspace.root / "scheduler-task.xml").unlink(missing_ok=True)
    else:
        execute("schtasks", "/Run" if action == "start" else "/End", "/TN", name)


def manage(action: str, workspace: Workspace) -> None:
    handlers = {"darwin": mac_manage, "linux": linux_manage, "win32": windows_manage}
    if sys.platform not in handlers:
        raise RuntimeError("Для этой платформы используйте ppe-scheduler run.")
    handlers[sys.platform](action, workspace, service_name(workspace))
