"""Checks on the files that git tracks, which is what the public repository shows."""
import json
import posixpath
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import pytest

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]

# A home directory: C:\Users\<name>\ on Windows, /Users/<name>/ on macOS,
# /home/<name>/ on Linux, /Workspace/Users/<name>/ on Databricks. Executed
# notebooks pick these paths up from temporary folders and warnings, and publish
# the account name with them. Templates such as /Users/{user}/ are fine.
HOME_PATH = re.compile(
    r"(?i:\b[a-z]:[\\/]+users[\\/]+)[^\\/\s\"'<>{}$%]+"
    r"|(?<![\w.])/(?:home|Users)/[^/\s\"'<>{}$%]+/"
    r"|/Workspace/Users/[^/\s\"'<>{}$%]+/"
)


def tracked_files():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"],
                             capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / p for p in out.decode("utf-8").split("\0") if p]


def notebook_strings(node):
    """Every string in a notebook cell, except base64 image payloads."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, list):
        for item in node:
            yield from notebook_strings(item)
    elif isinstance(node, dict):
        for key, value in node.items():
            if not key.startswith("image/"):
                yield from notebook_strings(value)


def test_pattern_matches_home_paths_only():
    for path in (r"C:\Users\jdoe\AppData\Local\Temp\x.py", "c:/users/jdoe/data",
                 "/home/jdoe/repo/a.png", "/Users/jdoe/Downloads",
                 "/Workspace/Users/jdoe@example.com/.bundle"):
        assert HOME_PATH.search(path), path
    for path in (r"C:\Users\<name>\x", r"C:\Users\%USERNAME%\x", "/home/<name>/",
                 "/home/$USER/x", "/Users/{ctx.userName().get()}/x",
                 "/Workspace/Users/${workspace.current_user.userName}/x",
                 "data/home/x/", "https://example.com/Users/jdoe/", r"D:\data\Users"):
        assert not HOME_PATH.search(path), path


def crlf_files(paths):
    """The text files among ``paths`` (no NUL byte) that hold a carriage return on disk."""
    found = []
    for path in paths:
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\0" not in raw and b"\r" in raw:
            count = raw.count(b"\r")
            found.append(f"{path.relative_to(ROOT).as_posix()}: {count} carriage returns")
    return found


def test_tracked_text_files_end_their_lines_with_lf_on_disk():
    # git stores LF (.gitattributes), but the pre-registered runs hash the files as they are on
    # disk: a protocol or a runner that a Windows tool rewrote with CRLF gets another SHA-256
    # than the committed file, and a run records digests that no checkout reproduces.
    found = crlf_files(tracked_files())
    assert not found, ("tracked files with CRLF line endings on disk (rewrite them with LF, "
                       "e.g. git restore, or open(..., newline='\\n')):\n" + "\n".join(found))


def test_a_carriage_return_is_found(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    (tmp_path / "a.md").write_bytes(b"one\r\ntwo\r\n")
    (tmp_path / "b.md").write_bytes(b"one\ntwo\n")
    (tmp_path / "c.png").write_bytes(b"\x89PNG\0\r\n")
    assert crlf_files([tmp_path / n for n in ("a.md", "b.md", "c.png", "gone.md")]) == [
        "a.md: 2 carriage returns"]


#: What is no text of a Markdown page: its blocks of code, and code inside a line.
BLOCK = r"^ *(```|~~~).*?^ *\1"
CODE = re.compile(BLOCK + r"|`[^`\n]+`", flags=re.M | re.S)
#: The target of a link or of an image, between angle brackets or not.
LINK = re.compile(r"\]\((?:<([^>\n]+)>|([^)\s]+))")
HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", flags=re.M)


def anchors(text):
    """The anchors that GitHub gives to the headings of a page: their words in lower case, a hyphen
    for each space, no punctuation but hyphens and underscores, and a number from the second
    heading of the same words on."""
    found, times = set(), {}
    for heading in HEADING.findall(re.sub(BLOCK, "", text, flags=re.M | re.S)):
        words = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading).lower()
        anchor = re.sub(r"[^\w\- ]", "", words).replace(" ", "-")
        times[anchor] = times.get(anchor, -1) + 1
        found.add(f"{anchor}-{times[anchor]}" if times[anchor] else anchor)
    return found


def dead_links(documents, names):
    """The relative links of ``documents`` (path: text) that lead neither to one of ``names`` nor
    to a folder that holds one: a file that git ignores is on its author's disk alone. And those to
    a part of one of ``documents`` that no heading starts: they open the top of the page. HTML and
    links by reference are not read."""
    there = {str(p) for n in names for p in (PurePosixPath(n), *PurePosixPath(n).parents)}
    parts = {name: anchors(text) for name, text in documents.items()}
    found = []
    for name, text in documents.items():
        for target in map("".join, LINK.findall(CODE.sub("", text))):
            if re.match(r"[a-z]+:|//", target, flags=re.I):
                continue                                       # an address
            path, _, part = target.partition("#")
            path = unquote(path.split("?")[0]) or posixpath.basename(name)
            path = path[1:] if path[0] == "/" else posixpath.join(posixpath.dirname(name), path)
            path = posixpath.normpath(path)
            if path not in there or part and path in parts and part not in parts[path]:
                found.append(f"{name}: {target}")
    return found


def test_the_relative_links_of_the_documents_lead_to_tracked_files_and_to_headings():
    names = [p.relative_to(ROOT).as_posix() for p in tracked_files() if p.is_file()]
    documents = {n: (ROOT / n).read_text(encoding="utf-8") for n in names if n.endswith(".md")}
    found = dead_links(documents, names)
    assert not found, ("links to files that git does not track, or to no heading:\n"
                       + "\n".join(found))


def test_a_dead_link_is_found():
    page = ("[a](b.md) [b](b.md#part) [c](../src/) [d](../src/x.py#L1) [e](https://x.org/y#z)"
            " ![g](g.png) [h](../b.md)\n```\n[i](code.md)\n```\n[j](sub/none.md#part)")
    names = ["docs/a.md", "docs/b.md", "docs/my page.md", "src/x.py"]
    assert dead_links({"docs/a.md": page}, names) == [
        "docs/a.md: g.png", "docs/a.md: ../b.md", "docs/a.md: sub/none.md#part"]
    # the other ways to write a link, and what is none
    page = ("[a](<my page.md>) [b](my%20page.md) [c](/src/x.py) [d](b.md?plain=1) [e](//x.org/y)"
            " [f](HTTPS://x.org) `of[name](event)`\n~~~\n[g](code.md)\n~~~\n[h](<no page.md>)"
            " [i](/none.py) [j](no%20page.md) `x` [k](none.md) `y`")
    assert dead_links({"docs/a.md": page}, names) == [
        "docs/a.md: no page.md", "docs/a.md: /none.py", "docs/a.md: no%20page.md",
        "docs/a.md: none.md"]
    # the parts of a page
    page = ("# Here\n[a](#here) [b](b.md#two-words) [c](/docs/b.md#two-words-1) [d](#Here)"
            " [e](#two) [f](b.md#here) [g](b.md#two-words-2)")
    pages = {"docs/a.md": page, "docs/b.md": "## Two words\n## Two words\n```\n# Here\n```\n"}
    assert dead_links(pages, names) == ["docs/a.md: #Here", "docs/a.md: #two",
                                        "docs/a.md: b.md#here", "docs/a.md: b.md#two-words-2"]


def test_the_anchors_are_those_of_github():
    page = ("# Results on NEU-DET\n## H5-G: the same, on `head.py`\n## 6. Run it → screenshot #1"
            "\n## A [page](x.md) of a_name ##\n~~~\n# a comment\n~~~\n"
            "    # code\nnot # one\n#nor-this\n")
    assert anchors(page) == {"results-on-neu-det", "h5-g-the-same-on-headpy",
                             "6-run-it--screenshot-1", "a-page-of-a_name"}


def test_no_home_directory_path_in_tracked_files():
    found = []
    for path in tracked_files():
        # Skip files deleted in the working tree, and this file, whose samples
        # above are home-directory paths on purpose.
        if not path.is_file() or path.resolve() == THIS_FILE:
            continue
        raw = path.read_bytes()
        if b"\0" in raw:  # binary
            continue
        text = raw.decode("utf-8", errors="replace")
        name = path.relative_to(ROOT).as_posix()
        if path.suffix == ".ipynb":
            for ci, cell in enumerate(json.loads(text)["cells"]):
                found += [f"{name} cell {ci}: {m.group(0)}"
                          for s in notebook_strings(cell) for m in HOME_PATH.finditer(s)]
        else:
            found += [f"{name}:{i}: {m.group(0)}"
                      for i, line in enumerate(text.splitlines(), 1)
                      for m in HOME_PATH.finditer(line)]
    assert not found, "home-directory paths in tracked files:\n" + "\n".join(found)
