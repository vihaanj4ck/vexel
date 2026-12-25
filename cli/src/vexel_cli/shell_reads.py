"""What does a shell command read? A small reader of sh / PowerShell command lines,
not a parser of either.

`inspects_files`: does the command do nothing but show files or a diff (`cat`,
`sed -n`, `git show`)? Its output is then what the model asked to see, like that of
the `Read` tool, and is not trimmed. When in doubt the answer is no.

`prints_offload`: does it print the content of an offload file? Only used for the
read-back count in the stats; whether a result may be trimmed because of that is
decided by `tools.references_offload`, which errs on the side of keeping it.
It looks for a command that prints files (`cat`, `Get-Content`, `sed`, ...) with
an offload file as an operand, directly, through a variable or a `cd`, or fed by
a listing (`ls dir | xargs cat`, `find dir -exec cat {} +`). A search pattern, a
commit message, a here-document or a redirect target is not an operand.
"""

from __future__ import annotations

import re
from typing import Callable

_PRINTERS = frozenset({
    "cat", "tac", "bat", "batcat", "nl", "head", "tail", "less", "more", "type", "get-content", "gc", "cut", "sort",
    "uniq", "strings", "fold", "column", "diff", "comm", "paste", "xxd", "od", "hexdump", "base64",
})
# Their first operand is a pattern or a script. Value: the short options that take an argument.
_SEARCHERS = {
    **dict.fromkeys(("grep", "egrep", "fgrep", "zgrep", "rg", "ag"), "ABCmefgtTd"),
    "sed": "ef", "awk": "Ffv", "gawk": "Ffv", "mawk": "Ffv", "jq": "", "select-string": "", "sls": "",
}
_READERS = _PRINTERS | _SEARCHERS.keys()
_LISTERS = frozenset({"ls", "dir", "find", "fd", "get-childitem", "gci", "echo", "printf"})
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "cmd", "powershell", "pwsh"})
_INTERPRETERS = re.compile(r"(?:python|node|perl|ruby)[\d.]*$")
_CD = frozenset({"cd", "pushd", "set-location"})
# Words that may precede the command itself.
_PREFIXES = frozenset({"sudo", "time", "env", "command", "nohup", "do", "then", "else", "if", "while", "!", "{", "$"})

# Commands that show files as they are, and what may stand next to them.
_INSPECTORS = frozenset({"cat", "tac", "bat", "batcat", "nl", "head", "tail", "less", "more", "type", "get-content", "gc"})
_NEUTRAL = _CD | {"popd", "echo", "printf", "write-host", "write-output", "pwd", "ls", "wc", "for", "done", "fi", "true"}

_HEREDOC = re.compile(r"(?<!<)<<-?[ \t]*(['\"]?)(\w+)\1")
_HERE_STRING = re.compile(r"@(['\"])\s*$")
_TOKEN = re.compile(
    r"(?P<space>(?:[ \t\r]|\\\r?\n|`\r?\n)+)|(?P<redirect>\d*>&\d|&>>?|\d*>>?|<)|(?P<end>&&|\|\||[;|&\n()])"
    # A string without its closing quote runs to the end (as in sh), so no quote is scanned twice.
    r"|(?P<word>(?:\\[\"']|\"(?:\\.?|[^\"\\])*(?:\"|$)|'[^']*(?:'|$)|[^\s;|&()<>\"'])+)", re.S
)
_SUBSTITUTION = re.compile(r"\$\(([^()]*)\)")
_ASSIGNMENT = re.compile(r"\$?(\w+)=(.*)", re.S)
_VARIABLE = re.compile(r"\$\{?(\w+)")


def _without_documents(command: str) -> str:
    """`command` without the text of its here-documents (sh) and here-strings
    (PowerShell). Line by line, so its time is linear in the length."""
    lines = command.split("\n")
    last = {line.strip(): i for i, line in enumerate(lines)}
    last.update({line[:2]: i for i, line in enumerate(lines) if line[:2] in ("'@", '"@')})
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        ends = [m.group(2) for m in _HEREDOC.finditer(line) if last.get(m.group(2), 0) >= i]
        string = _HERE_STRING.search(line)
        if ends:
            line = _HEREDOC.sub(" ", line)
            for end in ends:
                while i < len(lines) and lines[i].strip() != end:
                    i += 1
                i += 1
        elif string and last.get(string.group(1) + "@", 0) >= i:
            line = line[: string.start()]
            while not lines[i].startswith(string.group(1) + "@"):
                i += 1
            lines[i] = lines[i][2:]  # the command goes on after the closing '@
        out.append(line)
    return "\n".join(out)


def _segments(command: str) -> list[tuple[bool, list[str], list[str]]]:
    """(fed by a pipe, words, input files) of every simple command. Words keep
    their quotes; redirect targets and comments are dropped."""
    out: list[tuple[bool, list[str], list[str]]] = []
    piped, words, inputs, redirect, comment = False, [], [], "", False
    for match in _TOKEN.finditer(command):
        kind, value = match.lastgroup, match.group()
        if comment and value != "\n":
            continue
        if kind == "end":
            if words or inputs:
                out.append((piped, words, inputs))
            piped, words, inputs, redirect, comment = value == "|", [], [], "", False
        elif kind == "redirect":
            redirect = "" if "&" in value and value[-1].isdigit() else value
        elif kind == "word":
            if redirect:
                if redirect == "<":
                    inputs.append(value)
                redirect = ""
            elif value.startswith("#"):
                comment = True
            else:
                words.append(value)
    if words or inputs:
        out.append((piped, words, inputs))
    return out


def _bare(word: str) -> str:
    return word.replace('"', "").replace("'", "")


def _name(word: str) -> str:
    """`/usr/bin/Cat`, `cat.exe` -> `cat`."""
    return re.split(r"[\\/]", _bare(word).lower())[-1].removesuffix(".exe")


def _files(name: str, words: list[str]) -> list[str]:
    """The operands of a reader that are files, not its pattern or script."""
    takes_value = _SEARCHERS.get(name)
    if takes_value is None:
        return [_bare(w) for w in words if not w.startswith("-")]
    files: list[str] = []
    pattern_given = False
    skip = ""  # the option whose value comes next
    for word in map(_bare, words):
        if skip:
            if skip in ("-path", "-literalpath"):
                files.append(word)
            skip = ""
        elif word.lower() in ("-pattern", "-path", "-literalpath", "--regexp", "--file", "--expression"):
            skip = word.lower()
            pattern_given = pattern_given or skip not in ("-path", "-literalpath")
        elif word.startswith("-") and len(word) > 1:
            pattern_given = pattern_given or word.startswith(("--regexp=", "--file=", "--expression="))
            if not word.startswith("--") and word[-1] in takes_value:
                skip = word
                # -e PATTERN / -f FILE stand in for the first operand (awk's -F and -v do not)
                pattern_given = pattern_given or word[-1] in "ef"
        elif not pattern_given:
            pattern_given = True
        else:
            files.append(word)
    return files


def _reader_at(words: list[str]) -> int | None:
    return next((i for i, w in enumerate(words) if _name(w.strip("{}")) in _READERS), None)


def _script(words: list[str]) -> str | None:
    """The command line in the arguments of a shell (`bash -lc "..."`)."""
    at = next((i for i, w in enumerate(words) if re.fullmatch(r"-\w*c|/c|-command", w.lower())), None)
    script = words[at + 1:] if at is not None else []
    if len(script) == 1 and script[0][:1] in ("'", '"'):
        script = [script[0][1:-1]]
    return " ".join(script) or None


def _git_shows(words: list[str]) -> bool:
    """`git diff ...` / `git show ...`, after any global options."""
    words = [_bare(w) for w in words]
    while words and words[0].startswith("-"):
        words = words[2:] if words[0] in ("-C", "-c", "--git-dir", "--work-tree") else words[1:]
    return bool(words) and words[0] in ("diff", "show")


def inspects_files(command: str, *, depth: int = 0) -> bool:
    """True if `command` only shows files or diffs: `cat a b`, `cd x && sed -n 1,80p f`,
    `git diff | head -200`, `for f in *.py; do cat $f; done`. One command that does
    anything else (`make; cat log`, `cat f | sort`) makes it False."""
    shows = False
    for piped, words, inputs in _segments(_without_documents(command)):
        while words and (_ASSIGNMENT.fullmatch(words[0]) or _name(words[0]) in _PREFIXES):
            words = words[1:]
        if not words:
            continue
        name, rest = _name(words[0]), words[1:]
        if name in _NEUTRAL and not piped:
            continue
        options = [_bare(w) for w in rest if w.startswith("-")]
        if name == "git" and not piped:
            shown = _git_shows(rest)
        elif name in _SHELLS and not piped:
            script = _script(rest)
            shown = script is not None and depth < 3 and inspects_files(script, depth=depth + 1)
        elif name == "sed":
            shown = any(re.fullmatch(r"-[nErsuz]*n[Ersuze]*|--quiet|--silent", o) for o in options) and not any(
                o.startswith(("-i", "--in-place")) for o in options) and (piped or bool(_files(name, rest) or inputs))
        else:
            shown = name in _INSPECTORS and (piped or bool(_files(name, rest) or inputs))
        if not shown:
            return False
        shows = True
    return shows


def prints_offload(command: str, names: Callable[[str], bool], is_file: Callable[[str], bool], *,
                   powershell: bool = False, depth: int = 0) -> bool:
    """True if `command` prints offloaded content. `names(text)`: does it name the
    offload directory or a file in it; `is_file(text)`: does it name such a file."""
    command = _without_documents(command)
    if depth < 3:
        for inner in _SUBSTITUTION.findall(command):
            if prints_offload(inner, names, is_file, powershell=powershell, depth=depth + 1):
                return True
    inside = False  # a `cd` into the offload directory came first
    listed = False  # this pipeline carries names of offload files
    variables: set[str] = set()  # hold a path in the offload directory

    def offloaded(operand: str) -> bool:
        if names(operand) or any(v.lower() in variables for v in _VARIABLE.findall(operand)):
            return True
        return inside and not re.match(r"[\\/~]|\.\.|[A-Za-z]:", operand)

    for piped, words, inputs in _segments(command):
        listed = listed and piped
        while words:
            assigned = _ASSIGNMENT.fullmatch(words[0])
            if assigned:  # NAME=value [command]
                if names(_bare(assigned.group(2))):
                    variables.add(assigned.group(1).lower())
                words = words[1:]
            elif len(words) > 2 and words[1] == "=" and words[0].startswith("$"):  # PowerShell: $name = ...
                if _name(words[2]) not in _READERS and names(_bare(words[2])):
                    variables.add(words[0][1:].lower())
                words = words[2:]
            elif _name(words[0]) in _PREFIXES:
                words = words[1:]
            else:
                break
        if not words:
            continue
        name, rest = _name(words[0]), words[1:]
        if name == "for" and len(rest) > 2 and rest[1] == "in":
            if any(offloaded(_bare(w)) for w in rest[2:]):
                variables.add(rest[0].lower())
            continue
        if name in _CD:
            target = " ".join(_bare(w) for w in rest if not w.startswith("-"))
            inside = names(target) or (inside and target in ("", "."))
            continue
        if name in _SHELLS:
            script = _script(rest)
            if script and depth < 3 and prints_offload(script, names, is_file, depth=depth + 1,
                                                       powershell=name in ("powershell", "pwsh")):
                return True
            continue
        if _INTERPRETERS.fullmatch(name):
            if any(is_file(w) for w in rest):
                return True
            continue
        if name in ("xargs", "foreach-object", "%", "foreach"):
            at = _reader_at(rest)
            if at is None:
                continue
            if listed:
                return True
            name, rest = _name(rest[at].strip("{}")), rest[at + 1:]
        elif name == "find":
            at = next((i for i, w in enumerate(rest) if w in ("-exec", "-execdir", "-ok")), None)
            if at is not None and _reader_at(rest[at + 1:at + 2]) is not None and (
                    inside or any(offloaded(_bare(w)) for w in rest[:at])):
                return True
        if name in _READERS:
            if any(map(offloaded, _files(name, rest))) or any(offloaded(_bare(w)) for w in inputs):
                return True
            if listed and (powershell or name in ("get-content", "gc", "select-string", "sls")):
                return True  # Get-ChildItem dir | Get-Content
        elif name in _LISTERS:
            listed = listed or inside or any(offloaded(_bare(w)) for w in rest)
    return False
