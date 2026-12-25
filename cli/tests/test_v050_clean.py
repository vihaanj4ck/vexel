"""v0.5.0: `vexel clean`, and old offload files collected when a proxy starts."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vexel_cli import cli, launcher, offload  # noqa: E402
from vexel_cli.offload import (  # noqa: E402
    Offloader, clean, collect, describe, offload_dir_of, read_pointer, start_collecting, ttl_days,
)
from vexel_cli.prefix_cache import PrefixTracker  # noqa: E402

DAY = 86_400


def put(directory: Path, name: str, days: float = 0, data: str = "x" * 1000) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(data, encoding="utf-8")
    age(path, days)
    return path


def age(path: Path, days: float) -> None:
    at = time.time() - days * DAY
    os.utime(path, (at, at))


def name(i: int) -> str:
    return f"{i:012x}.txt"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Offload files of 0, 10, 20 and 40 days, and files that are not Vexel's."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VEXEL_OFFLOAD_TTL_DAYS", raising=False)
    monkeypatch.setenv("VEXEL_STATE_DIR", str(tmp_path / "state"))
    off = tmp_path / ".vexel" / "offload"
    for i, days in enumerate((0, 10, 20, 40)):
        put(off, name(i), days)
    for other in (".gitignore", "notes.txt", "0123456789AB.txt", "0123456789ab.txt.bak", "0123456789abc.txt",
                  ".0123456789ab.x1.tmp"):
        put(off, other, 400)
    put(off / "ba9876543210.txt", "inner.txt", 400)  # a directory named like an offload file
    put(tmp_path / ".vexel", name(9), 400)  # next to, not in, the offload directory
    return tmp_path


def left(project: Path) -> list[int]:
    return [i for i in range(4) if (project / ".vexel" / "offload" / name(i)).exists()]


def others(project: Path) -> int:
    return sum(1 for p in (project / ".vexel").rglob("*") if p.is_file()) - len(left(project))


# ---- vexel clean ----------------------------------------------------------------------------


@pytest.mark.parametrize("argv, kept, said", [
    ([], [0, 1], "Removed 2 offload files (2.0 KB) older than 14 days from .vexel/offload"),
    (["--older-than", "30"], [0, 1, 2], "Removed 1 offload file (1.0 KB) older than 30 days from .vexel/offload"),
    (["--older-than", "0"], [], "Removed 4 offload files (4.0 KB) older than 0 days from .vexel/offload"),
    (["--older-than", "1"], [0], "Removed 3 offload files (3.0 KB) older than 1 day from .vexel/offload"),
    (["--older-than", "99"], [0, 1, 2, 3], "No offload files older than 99 days in .vexel/offload"),
    (["--all"], [], "Removed 4 offload files (4.0 KB) from .vexel/offload"),
    (["--dry-run"], [0, 1, 2, 3], "Would remove 2 offload files (2.0 KB) older than 14 days from .vexel/offload"),
    (["--all", "--dry-run"], [0, 1, 2, 3], "Would remove 4 offload files (4.0 KB) from .vexel/offload"),
])
def test_clean(project, capsys, argv, kept, said):
    before = others(project)
    cli.main(["clean", *argv])
    assert capsys.readouterr().out.splitlines() == [said]
    assert left(project) == kept and others(project) == before


def test_clean_another_project(project, tmp_path_factory, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    cli.main(["clean", "--dir", str(project), "--dry-run"])
    cli.main(["clean", "--dir", str(project / ".vexel" / "offload")])  # the offload directory itself
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("Would remove 2 ") and out[1].startswith("Removed 2 ")
    assert out[1].endswith((project / ".vexel" / "offload").as_posix()) and left(project) == [0, 1]


def test_clean_with_nothing_there(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.main(["clean", "--all"])
    (tmp_path / ".vexel" / "offload").mkdir(parents=True)
    cli.main(["clean", "--all"])
    assert capsys.readouterr().out.splitlines() == ["No offload files in .vexel/offload"] * 2


@pytest.mark.parametrize("argv", [["--older-than", "-1"], ["--older-than", "nan"], ["--older-than", "x"],
                                  ["--older-than", "3", "--all"], ["--dir", "no-such-directory"]])
def test_clean_rejects_what_it_does_not_understand(project, argv):
    with pytest.raises(SystemExit) as stop:
        cli.main(["clean", *argv])
    assert stop.value.code and left(project) == [0, 1, 2, 3]


def test_a_file_in_use_is_reported_not_fatal(project, monkeypatch, capsys):
    real = Path.unlink
    monkeypatch.setattr(Path, "unlink", lambda self, **kw: (_ for _ in ()).throw(PermissionError("in use"))
                        if self.name == name(3) else real(self, **kw))
    cli.main(["clean"])
    assert capsys.readouterr().out.strip().endswith("from .vexel/offload; 1 could not be removed")
    assert left(project) == [0, 1, 3]


def test_sizes():
    done = offload.Cleaned(files=18, bytes=4_200_000)
    assert describe(done, 14, Path(".vexel/offload")) == (
        "Removed 18 offload files (4.2 MB) older than 14 days from .vexel/offload")
    assert [offload._size(n) for n in (0, 999, 1_000, 2_500_000_000)] == ["0 B", "999 B", "1.0 KB", "2.5 GB"]


# ---- links ------------------------------------------------------------------------------------


def link(target: Path, at: Path) -> None:
    """A symbolic link, or on Windows without that right, a junction."""
    try:
        os.symlink(target, at, target_is_directory=target.is_dir())
    except OSError:
        if os.name != "nt" or not target.is_dir():
            pytest.skip("cannot create links here")
        subprocess.run(["cmd", "/c", "mklink", "/J", str(at), str(target)], check=True, capture_output=True)


@pytest.mark.parametrize("linked", [".vexel", ".vexel/offload"])
def test_linked_directories_are_not_followed(tmp_path, monkeypatch, capsys, linked):
    real = tmp_path / "real"
    precious = put(real if linked.endswith("offload") else real / "offload", name(1), 400)
    project = tmp_path / "p"
    (project / linked).parent.mkdir(parents=True)
    link(real, project / linked)
    with pytest.raises(SystemExit):
        cli.main(["clean", "--all", "--dir", str(project)])
    assert "is a link" in capsys.readouterr().err and precious.exists()
    assert collect(Offloader(project / ".vexel" / "offload"), 1).files == 0 and precious.exists()


@pytest.mark.parametrize("linked", [".vexel", ".vexel/offload"])
def test_a_link_to_another_offload_directory_is_not_collected(tmp_path, monkeypatch, linked):
    """The place it leads to has the right name, so only the link itself gives it away."""
    shared, project = tmp_path / "shared", tmp_path / "p"
    old = put(shared / ".vexel" / "offload", name(1), 400)
    (project / linked).parent.mkdir(parents=True)
    link(shared / linked, project / linked)
    monkeypatch.chdir(project)
    for directory in (project / ".vexel" / "offload", Path(".vexel") / "offload"):
        assert collect(Offloader(directory), 1).files == 0 and old.exists()
    assert collect(Offloader(old.parent), 1).files == 1  # not through the link


def test_a_link_to_an_offload_directory_is_not_collected(tmp_path):
    old = put(tmp_path / ".vexel" / "offload", name(1), 400)
    link(old.parent, tmp_path / "mine")
    assert collect(Offloader(tmp_path / "mine"), 1).files == 0 and old.exists()


def test_linked_files_are_not_touched(project):
    target = put(project, "precious.txt", 400)
    try:
        os.symlink(target, project / ".vexel" / "offload" / name(7))
    except OSError:
        pytest.skip("cannot create symbolic links here")
    clean(offload_dir_of(project), None)
    assert target.exists() and (project / ".vexel" / "offload" / name(7)).is_symlink()


# ---- when a proxy starts -------------------------------------------------------------------------


def run(off: Offloader, state=None) -> list[str]:
    said: list[str] = []
    thread = start_collecting(off, state, said.append)
    if thread is not None:
        thread.join(10)
    return said


def test_old_files_are_collected(project):
    before = others(project)
    assert run(Offloader(project / ".vexel" / "offload")) == [
        "vexel: Removed 1 offload file (1.0 KB) older than 30 days from .vexel/offload"]
    assert left(project) == [0, 1, 2] and others(project) == before


@pytest.mark.parametrize("ttl, kept, warned", [("0", 4, 0), ("15", 2, 0), ("0.5", 1, 0), (" ", 3, 0),
                                               ("-1", 4, 1), ("soon", 4, 1), ("inf", 4, 1), ("nan", 4, 1)])
def test_the_ttl_is_configurable(project, monkeypatch, ttl, kept, warned):
    monkeypatch.setenv("VEXEL_OFFLOAD_TTL_DAYS", ttl)
    said = run(Offloader(project / ".vexel" / "offload"))
    assert len(left(project)) == kept and sum("not a number of days" in line for line in said) == warned


def test_files_of_this_session_are_kept(project):
    off = Offloader(project / ".vexel" / "offload")
    text = "same output\n" * 400
    pointer = off.offload(text, 1_000)
    (path,) = [off.directory / f for f in off.files]
    age(path, 400)  # however old it looks
    assert collect(off, 1).files == 3 and read_pointer(pointer) == text


def test_offloading_the_same_text_again_makes_the_file_young_again(project):
    text = "same output\n" * 400
    pointer = Offloader(project / ".vexel" / "offload").offload(text, 1_000)
    path = Path(pointer.split(" -> ")[1][:-1])
    age(path, 400)
    Offloader(project / ".vexel" / "offload").offload(text, 1_000)
    assert collect(Offloader(project / ".vexel" / "offload"), 30).files == 1 and path.exists()


def conversation(project: Path, state: Path) -> Path:
    """A saved conversation with a pointer in it, whose file was written long ago."""
    off = Offloader(project / ".vexel" / "offload")
    call = {"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": "make"}}
    messages = [{"role": "user", "content": "go"}, {"role": "assistant", "content": [call]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                              "content": "".join(f"compiled {i}\n" for i in range(900))}]}]
    tracker = PrefixTracker(state_dir=state)
    for n in (1, 3):
        tracker.prune({"model": "m", "cache_control": {"type": "ephemeral"}, "messages": messages[:n]}, offload=off)
    (path,) = [off.directory / f for f in off.files]
    age(path, 400)
    return path


def test_files_a_live_conversation_points_to_are_kept(project):
    state = project / "state"
    path = conversation(project, state)
    assert collect(Offloader(path.parent), 30, state).files == 1 and path.exists()
    for record in state.iterdir():
        age(record, 31)  # not used for as long either
    assert collect(Offloader(path.parent), 30, state).files == 1 and not path.exists()


def test_clean_keeps_what_a_live_conversation_points_to(project, monkeypatch, capsys):
    path = conversation(project, project / "state")
    for argv, said in ((["--dry-run"], "Would remove 2 "), (["--older-than", "0"], "Removed 4 ")):
        cli.main(["clean", *argv])
        out = capsys.readouterr().out.strip()
        assert path.exists() and out.startswith(said) and out.endswith("; 1 kept for a recent conversation")
    cli.main(["clean"])
    assert capsys.readouterr().out.strip() == (
        "No offload files older than 14 days in .vexel/offload; 1 kept for a recent conversation")
    cli.main(["clean", "--all", "--dry-run"])
    assert capsys.readouterr().out.startswith("Would remove 1 ")
    for record in (project / "state").iterdir():
        age(record, 15)  # a conversation nobody has used lately
    cli.main(["clean"])
    assert not path.exists()


def test_clean_finds_the_conversations(project, monkeypatch, capsys):
    path = conversation(project, project / "elsewhere")
    cli.main(["clean", "--prefix-state-dir", str(project / "elsewhere")])
    assert path.exists()
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(project))
    monkeypatch.setenv("VEXEL_STATE_DIR", "~/elsewhere")  # as the proxy understands it
    cli.main(["clean"])
    assert path.exists() and collect(Offloader(path.parent), 14, "~/elsewhere").files == 0
    cli.main(["clean", "--all"])
    assert not path.exists()


def test_clean_removes_nothing_when_conversations_cannot_be_read(project, monkeypatch, capsys):
    conversation(project, project / "state")
    monkeypatch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(PermissionError("in use")))
    with pytest.raises(SystemExit) as stop:
        cli.main(["clean"])
    assert stop.value.code == 1 and "nothing was removed" in capsys.readouterr().err and left(project) == [0, 1, 2, 3]
    cli.main(["clean", "--all"])
    assert left(project) == []


@pytest.mark.parametrize("argv", [["clean", "--help"], ["proxy", "--help"], ["claude", "--vexel-help"]])
def test_help_names_the_ttl(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert not stop.value.code and "VEXEL_OFFLOAD_TTL_DAYS" in capsys.readouterr().out


def test_nothing_is_collected_when_references_cannot_be_checked(project, monkeypatch):
    state = project / "state"
    path = conversation(project, state)
    monkeypatch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(PermissionError("in use")))
    assert collect(Offloader(path.parent), 30, state).files == 0 and len(left(project)) == 4
    monkeypatch.undo()
    monkeypatch.setattr(offload, "GC_SECONDS", -1.0)  # out of time
    assert collect(Offloader(path.parent), 30, state).files == 0 and path.exists()


def test_a_directory_the_user_chose_is_left_alone(tmp_path):
    kept = put(tmp_path / "mine", name(1), 400)
    assert collect(Offloader(tmp_path / "mine"), 1).files == 0 and kept.exists()


def test_work_per_start_is_bounded_and_errors_are_swallowed(project, monkeypatch):
    monkeypatch.setattr(offload, "GC_MAX_FILES", 2)
    directory = project / ".vexel" / "offload"
    assert collect(Offloader(directory), 1).files == 2
    assert collect(Offloader(directory), 1).files == 1 and left(project) == [0]
    put(directory, name(2), 40)
    monkeypatch.setattr(Path, "unlink", lambda self, **kw: (_ for _ in ()).throw(PermissionError("in use")))
    assert run(Offloader(directory)) == [] and 2 in left(project)
    assert run(Offloader(project / "gone" / ".vexel" / "offload")) == [] and start_collecting(None) is None


def test_vexel_claude_collects_in_the_background(project, monkeypatch):
    """Claude Code starts without waiting for it."""
    release, waited = threading.Event(), []
    real = offload.collect
    monkeypatch.setattr(offload, "collect", lambda *a: (release.wait(10), real(*a))[1])

    def child(cmd, env):
        waited.append(left(project))
        release.set()
        for thread in threading.enumerate():
            if thread.name == "vexel-offload-gc":
                thread.join(10)
        return 0

    monkeypatch.setattr(launcher, "find_claude", lambda explicit=None: ["claude"])
    monkeypatch.setattr(launcher, "run_child", child)
    log = project / "l.log"
    assert launcher.run(["--prefix-state-dir", str(project / "s"), "--log-file", str(log), "--quiet-receipt"]) == 0
    assert waited == [[0, 1, 2, 3]] and left(project) == [0, 1, 2]
    assert "Removed 1 offload file" in log.read_text(encoding="utf-8")


def test_ttl_default(monkeypatch):
    monkeypatch.delenv("VEXEL_OFFLOAD_TTL_DAYS", raising=False)
    assert ttl_days() == 30
