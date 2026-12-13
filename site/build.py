"""Render a reviewed, data-independent journal using only the standard library."""
import argparse
from datetime import date
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
from string import Template

ROOT = Path(__file__).absolute().parents[1]
PREFIX = "/market-observatory"
HOST = "https://lasthxpe.github.io"
REPO = "https://github.com/Lasthxpe/market-observatory"
REPORTS = ("EXP-001", "EXP-002")
SECTIONS = {"home": "Home", "experiments": "Experiments", "methods": "Methods",
            "about": "About", "corrections": "Corrections"}
ASSETS = ("journal.css", "mark.svg", "paths.svg")
TEMPLATES = (*SECTIONS, "base", "report", "card")
LOCK = "site/reviewed.json"
INPUTS = {
    "README.md", "site/disclosure.txt", "research/README.md", "research/TEMPLATE.md",
    "site/build.py", "site/preview.py", "site/verify.py",
    *(f"research/{key}.md" for key in REPORTS),
    *(f"site/templates/{name}.html" for name in TEMPLATES),
    *(f"site/assets/{name}" for name in ASSETS)
}
SENSITIVE = re.compile(
    r"(?i)(?:\b[a-z]:[\\/]|/(?:home|users)/[^\s/]+/|(?:file|vscode):/+|localhost|127\.0\.0\.1"
    r"|BEGIN (?:[A-Z]+ )?PRIVATE KEY|gh[pousr]_\w{20,}|github_pat_\w{20,}|AKIA[A-Z0-9]{16}"
    r"|(?:password|token|api[_-]?key|secret)\s*[:=]\s*['\"]?\S{6,}"
    r"|[\w.+-]+@[\w.-]+\.[a-z]{2,}|://[^/\s]+@|\.sqlite\b|history\.part\d+|<script\b"
    r"|<iframe\b|javascript:|(?:src|href)=[\"'](?:data:|//)|\bon\w+=[\"']|@import\b)"
)


def require(valid, message):
    if not valid:
        raise ValueError(message)


def regular(path):
    require(not path.is_symlink() and not path.is_junction(), "Links are forbidden")
    if path.exists() and not path.is_dir():
        require(path.is_file() and path.stat().st_nlink == 1, "Expected an unlinked regular file")


def inventory(folder, allowed):
    """Walk only explicit input/output directories. Reject unexpected empty directories too."""
    regular(folder)
    require(folder.is_dir(), "Missing required directory")
    found = set()

    def visit(directory):
        for path in directory.iterdir():
            regular(path)
            name = path.relative_to(folder).as_posix()
            if path.is_dir():
                require(any(v.startswith(name + "/") for v in allowed), "Unapproved directory")
                visit(path)
            else:
                require(name in allowed, "Unapproved file")
                found.add(name)
    visit(folder)
    return found


def read_inputs(root):
    for folder in ("site", "research"):
        allowed = {p.split("/", 1)[1] for p in INPUTS | {LOCK} if p.startswith(folder + "/")}
        require(inventory(root / folder, allowed) == allowed, f"Incomplete {folder} source set")
    regular(root / "README.md")
    sources = {}
    for path in sorted(INPUTS):
        item = root / path
        require(item.stat().st_size < 256_000, "Oversize source")
        text = item.read_text(encoding="utf-8")
        require("\x00" not in text, "Binary content")
        if path.startswith(("site/assets/", "site/templates/", "research/")) or path == "site/disclosure.txt":
            require(not SENSITIVE.search(text), f"Review restricted content in {path}")
        sources[path] = text
    return sources


def fingerprint(sources):
    return {p: sha256(v.encode()).hexdigest() for p, v in sorted(sources.items())}


def inline(line):
    # Experiment Markdown is deliberately small. No HTML or live external embeds.
    safe = escape(line)
    safe = re.sub(r"\x60([^\x60]+)\x60", r"<code>\1</code>", safe)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", safe)


def table(lines):
    cells = [[c.strip() for c in row.strip("|").split("|")] for row in lines]
    require(len(cells) >= 3 and all(len(row) == len(cells[0]) for row in cells), "Bad table")
    require(all(re.fullmatch("-{3,}", c) for c in cells[1]), "Bad table rule")
    header = "".join(f'<th scope="col">{inline(v)}</th>' for v in cells[0])
    rows = []
    for row in cells[2:]:
        body = "".join(f"<td>{inline(v)}</td>" for v in row[1:])
        rows.append(f'<tr><th scope="row">{inline(row[0])}</th>{body}</tr>')
    return ('<div class="scroll" tabindex="0" role="region" aria-label="Measurement table">'
            f'<table><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def article(body):
    sections, links = [], []
    for block in body.strip().split("\n\n"):
        lines = block.splitlines()
        if block.startswith("## "):
            label = block[3:].strip()
            anchor = re.sub("[^a-z0-9]+", "-", label.lower()).strip("-")
            require(len(lines) == 1 and anchor not in links, "Invalid heading")
            links.append(anchor)
            sections.append((anchor, escape(label), f'<h2 id="{anchor}">{escape(label)}</h2>'))
        elif block.startswith("### "):
            sections.append(("", "", f"<h3>{inline(block[4:])}</h3>"))
        elif block.startswith("- "):
            require(all(l.startswith("- ") for l in lines), "Use single-line list items")
            items = "".join(f"<li>{inline(l[2:])}</li>" for l in lines)
            sections.append(("", "", f"<ul>{items}</ul>"))
        elif block.startswith("|"):
            sections.append(("", "", table(lines)))
        elif block.startswith("\x60\x60\x60"):
            require(lines[-1] == "\x60\x60\x60", "Invalid code block")
            code = escape("\n".join(lines[1:-1]))
            sections.append(("", "", f"<pre><code>{code}</code></pre>"))
        else:
            sections.append(("", "", f"<p>{inline(block)}</p>"))
    toc = "".join(f'<a href="#{key}">{label}</a>' for key, label, _ in sections if key)
    return toc, "\n".join(tag for _, _, tag in sections)


def report(text, key, disclosure):
    heading, rest = text.split("\n\n", 1)
    prefix = f"# {key} · "
    require(heading.startswith(prefix) and rest.startswith(disclosure + "\n\n"), "Missing author disclosure")
    meta, body = rest.removeprefix(disclosure + "\n\n").split("\n\n", 1)
    fields = dict(row.removeprefix("- ").split(": ", 1) for row in meta.splitlines())
    require(fields["Author"] == "Lasthxpe" and fields["Question"] == heading[len(prefix):], "Report metadata")
    require(fields["Status"] in ("Completed · exploratory", "Proposed protocol"), "Unapproved status")
    revised = date.fromisoformat(fields["Last revision"])
    if fields["Date"] != "Unknown":
        require(date.fromisoformat(fields["Date"]) <= revised, "Report date")
    toc, content = article(body)
    return dict(id=key, title=escape(fields["Question"]), status=escape(fields["Status"]),
                date=fields["Date"], revision=fields["Last revision"], evidence=escape(fields["Evidence"]),
                link=f"{PREFIX}/experiments/{key.lower()}/", toc=toc, article=content)


def render(root=ROOT):
    files = read_inputs(root)
    approved = json.loads((root / LOCK).read_text(encoding="utf-8"))
    require(approved == fingerprint(files), "Review the changed files and update the approved list")
    disclosure = files["site/disclosure.txt"].strip()
    require(len(disclosure.split("\n\n")) == 3 and len(disclosure) > 650, "Incomplete disclosure")
    require(files["README.md"].split("\n\n", 2)[2].startswith(disclosure + "\n\n"), "README disclosure")
    require(files["research/TEMPLATE.md"].split("\n\n", 1)[1].startswith(disclosure + "\n\n"), "Template disclosure")
    note = ('<section class="disclosure" aria-label="Author disclosure">'
            '<h2>A note from the author</h2><div>' +
            "".join(f"<p>{escape(p)}</p>" for p in disclosure.split("\n\n")) + "</div></section>")
    records = [report(files[f"research/{key}.md"], key, disclosure) for key in REPORTS]

    def fill(name, **data):
        template = Template(files[f"site/templates/{name}.html"])
        return template.substitute(root=PREFIX, repo=REPO, disclosure=note, **data).replace(
            '<time datetime="Unknown">Unknown</time>', '<span>Unknown date</span>')

    cards = "".join(fill("card", **row) for row in records)
    pages = {f"assets/{asset}": files[f"site/assets/{asset}"] for asset in ASSETS}

    def url(section):
        return PREFIX + ("/" if section == "home" else f"/{section}/")

    def add(link, current, title, content):
        nav = []
        for key, label in SECTIONS.items():
            state = ""
            if key == current:
                state = ' aria-current="page"' if link == url(key) else ' aria-current="true"'
            nav.append(f'<a href="{url(key)}"{state}>{label}</a>')
        page = fill("base", title=title, canonical=HOST + link, content=content,
                    description=title + " · A simulation research journal by Lasthxpe.",
                    nav="".join(nav))
        if current in ("about", "home") or link.startswith(url("experiments") + "exp-"):
            require(page.count(note) == 1, "Disclosure omitted from page")
        require(not SENSITIVE.search(page), "Restricted output")
        pages[link.removeprefix(PREFIX + "/") + "index.html"] = page

    for section, title in SECTIONS.items():
        heading = {"home": "A journal of ten learning agents",
                   "about": "Authorship, methods and limitations"}.get(section, title)
        add(url(section), section, heading, fill(section, cards=cards))
    for row in records:
        add(row["link"], "experiments", row["id"] + " · " + row["title"], fill("report", **row))
    return {name: raw.encode("utf-8") for name, raw in sorted(pages.items())}


def output(pages, check_only=False, root=ROOT):
    dest = root / "_site"
    regular(dest)
    if not check_only:
        dest.mkdir(exist_ok=True)
    existing = inventory(dest, pages)
    if not check_only:
        # Only remove recognizable output. Never clean an arbitrary directory recursively.
        for name in existing:
            (dest / name).unlink()
        for name, data in pages.items():
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(data)
    require(inventory(dest, pages) == set(pages), "Incomplete artifact")
    for name, data in pages.items():
        require((dest / name).read_bytes() == data, "Unexpected artifact content")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="Compare artifact to reviewed source")
    group.add_argument("--hashes", action="store_true", help="Print proposed input digests for review")
    args = parser.parse_args()
    if args.hashes:
        print(json.dumps(fingerprint(read_inputs(ROOT)), indent=2))
    else:
        result = render()
        output(result, args.check)
        for name, data in result.items():
            print(sha256(data).hexdigest(), len(data), name)
