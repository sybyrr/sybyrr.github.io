"""Bring a post from velog, Notion or a Markdown file into content/blog/<slug>/, images included.

    python3 tools/import_post.py velog  https://velog.io/@sybyrr/<post>     --slug ppo-1 --category 강화학습
    python3 tools/import_post.py notion https://www.notion.so/<page>        --slug ppo-1 --category 강화학습
    python3 tools/import_post.py file   post.md --title "제목"              --slug ppo-1 --category 강화학습
    python3 tools/import_post.py check  ppo-1

An existing post is only replaced with --update, which keeps its front matter (title, date, category).
After writing, the site is built and the formulas, images and code blocks on the page are counted against the source.
The Notion token is read from $NOTION_BLOG_TOKEN or from the macOS Keychain item "notion-blog-token".
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOG = ROOT / "content" / "blog"
KST = dt.timezone(dt.timedelta(hours=9))
EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif", "image/webp": "webp", "image/svg+xml": "svg"}

CODE = r"^(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^(?P=fence)[ \t]*$|`[^`\n]+`"
MATH = r"\$\$.+?\$\$|(?<![\\$])\$[^$\n]+\$"
PROTECTED = re.compile(f"{CODE}|{MATH}", re.S | re.M)
IMAGE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<md>[^)\s]+)[^)]*\)|<img\b[^>]*?\bsrc=[\"']?(?P<tag>[^\"'\s>]+)[^>]*>")


# ---------------------------------------------------------------- sources

def request(url: str, data: dict | None = None, headers: dict | None = None) -> tuple[bytes, str]:
    body = json.dumps(data).encode() if data is not None else None
    head = {"User-Agent": "Mozilla/5.0", **({"Content-Type": "application/json"} if data is not None else {}), **(headers or {})}
    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=head), timeout=60) as r:
        return r.read(), r.headers.get_content_type()


def from_velog(url: str) -> dict:
    user, slug = re.search(r"velog\.io/@([^/]+)/([^/?#]+)", url).groups()
    query = "query($input:ReadPostInput!){post(input:$input){title body released_at tags series{name}}}"
    raw, _ = request("https://v3.velog.io/graphql", {"query": query, "variables": {"input": {"username": user, "url_slug": urllib.parse.unquote(slug)}}})
    post = (json.loads(raw).get("data") or {}).get("post")
    if not post:
        raise SystemExit(f"velog returned no post for {url}: {raw[:300].decode(errors='replace')}")
    released = dt.datetime.fromisoformat(post["released_at"].replace("Z", "+00:00"))  # the time keeps posts of one day in order
    return {"title": post["title"].strip(), "body": post["body"], "date": released.astimezone(KST).isoformat(timespec="seconds"), "tags": post["tags"] or [],
            "category": ((post["series"] or {}).get("name") or "").strip(), "canonical": url}


def notion_token() -> str:
    if token := os.environ.get("NOTION_BLOG_TOKEN"):
        return token
    found = subprocess.run(["security", "find-generic-password", "-s", "notion-blog-token", "-w"], capture_output=True, text=True)
    if found.returncode:
        raise SystemExit("No Notion token: set NOTION_BLOG_TOKEN or add the Keychain item notion-blog-token")
    return found.stdout.strip()


def from_notion(url: str) -> dict:
    parts = urllib.parse.urlsplit(url)
    peek = urllib.parse.parse_qs(parts.query).get("p", [""])[0]
    ids = re.findall(r"[0-9a-f]{32}", (peek or parts.path).replace("-", ""))
    if not ids:
        raise SystemExit(f"No Notion page id in {url}")
    head = {"Authorization": f"Bearer {notion_token()}", "Notion-Version": "2026-03-11"}
    api = f"https://api.notion.com/v1/pages/{ids[-1]}"
    try:
        page = json.loads(request(api, headers=head)[0])
        text = json.loads(request(f"{api}/markdown?markdown_version=v2", headers=head)[0])
    except urllib.error.HTTPError as e:
        hint = " Is the page (or a page above it) added to the connection's Content access?" if e.code == 404 else ""
        raise SystemExit(f"Notion answered {e.code}.{hint}\n{e.read().decode(errors='replace')[:300]}")
    if text["truncated"] or text["unknown_block_ids"]:
        raise SystemExit(f"Notion left out blocks: {text['unknown_block_ids'][:5]}")
    title = "".join(t["plain_text"] for p in page["properties"].values() if p["type"] == "title" for t in p["title"])
    return {"title": title.strip(), "body": notion_to_markdown(text["markdown"]), "date": dt.date.today().isoformat(), "tags": [], "category": "", "canonical": ""}


def from_file(path: str) -> dict:
    return {"title": "", "body": Path(path).read_text(encoding="utf-8"), "date": dt.date.today().isoformat(), "tags": [], "category": "", "canonical": ""}


# ---------------------------------------------------------------- conversion

def outside(text: str, change) -> str:
    """Apply change() to everything except code and formulas."""
    out, last = [], 0
    for m in PROTECTED.finditer(text):
        out += [change(text[last:m.start()]), m.group(0)]
        last = m.end()
    return "".join(out + [change(text[last:])])


def notion_table(m: re.Match) -> str:
    rows = [[re.sub(r"\s*\n\s*", " ", c).strip().replace("|", "\\|") for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, re.S)]
            for r in re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(0), re.S)]
    lines = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n\n" + "\n".join([lines[0], "|" + "---|" * len(rows[0]), *lines[1:]]) + "\n\n"


def notion_to_markdown(text: str) -> str:
    """Notion-flavored Markdown (v2) -> Markdown that Hugo renders. Tags it does not know are reported, not hidden."""
    text = re.sub(r"<table\b[^>]*>.*?</table>", notion_table, text, flags=re.S)
    text = re.sub(r"<equation[^>]*>(.*?)</equation>", lambda m: f"$$\n{m[1].strip()}\n$$", text, flags=re.S)

    def tags(t: str) -> str:
        t = re.sub(r"<image\b[^>]*?source=\"([^\"]+)\"[^>]*?(?:/>|>(.*?)</image>)", lambda m: f"![{(m[2] or '').strip()}]({html.unescape(m[1])})", t, flags=re.S)
        t = re.sub(r"<(?:bookmark|embed|video|audio|file|pdf)\b[^>]*?source=\"([^\"]+)\"[^>]*?(?:/>|>(.*?)</\w+>)",
                   lambda m: f"[{(m[2] or '').strip() or m[1]}]({m[1]})", t, flags=re.S)
        t = re.sub(r"<mention\b[^>]*?url=\"([^\"]+)\"[^>]*?(?:/>|>(.*?)</mention>)", lambda m: m[2] or m[1], t, flags=re.S)
        t = re.sub(r"<date start=\"([^\"]+)\"[^>]*/>", r"\1", t)
        t = re.sub(r"<p\s*/>|<table-of-contents[^>]*/>|</?columns?\b[^>]*>|</?span\b[^>]*>|</?synced-block[^>]*>", "", t)
        t = re.sub(r"<toggle\b[^>]*>\s*([^\n]*)\n", r"<details>\n<summary>\1</summary>\n\n", t)
        return t.replace("</toggle>", "\n</details>")

    text = outside(text, tags)

    def quote(m: re.Match) -> str:
        icon = re.search(r"icon=\"([^\"]+)\"", m[1])
        body = (f"{icon[1]} " if icon and not icon[1].isascii() else "") + m[2].strip()
        return "\n".join("> " + line if line else ">" for line in body.split("\n"))

    for _ in range(4):  # innermost first
        text = re.sub(r"<(?:callout|quote)\b([^>]*)>((?:(?!<(?:callout|quote)\b).)*?)</(?:callout|quote)>", quote, text, flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", text)


def fix_bold(text: str) -> str:
    """`**용어(term)**는` is not bold in CommonMark: a closing ** between punctuation and a letter does not close."""
    def punct(c: str) -> bool:
        return bool(c) and unicodedata.category(c)[0] in "PS"

    def one(m: re.Match) -> str:
        before, after = m.string[m.start() - 1:m.start()], m.string[m.end():m.end() + 1]
        inner = m[1]
        opens = not punct(inner[0]) or not before or before.isspace() or punct(before)
        closes = not punct(inner[-1]) or not after or after.isspace() or punct(after)
        return m[0] if opens and closes else f"<strong>{inner}</strong>"

    text = re.sub(r"(?<![\\*])\*\*(?=[^\s*])([^*\n]+?)[ \t]+\*\*[ \t]*$", r"**\1**", text, flags=re.M)  # `**bold **` at the end of a line
    return re.sub(r"(?<![\\*])\*\*(?=[^\s*])((?:[^*\n]|(?<!\*)\*(?!\*))+?)(?<=\S)\*\*(?!\*)", one, text)


def bold(text: str) -> str:
    """fix_bold on whole lines (bold text may contain formulas), but not inside code."""
    held: list[str] = []

    def hold(m: re.Match) -> str:
        held.append(m[0])
        return f"\ue000{len(held) - 1}\ue001"

    text = fix_bold(PROTECTED.sub(hold, text))
    return re.sub("\ue000(\\d+)\ue001", lambda m: held[int(m[1])], text)


def quotes(text: str) -> str:
    """Keep formulas and numbered lists that start in a quote inside the quote."""
    code = [m.span() for m in re.finditer(CODE, text, re.S | re.M)]

    def one_line(m: re.Match) -> str:  # otherwise the > of the next line becomes part of the formula
        if any(a <= m.start() < b for a, b in code):
            return m[0]
        return m[1] + " ".join(re.sub(r"^[ \t]*>[ \t]?", "", line).strip() for line in m[2].split("\n"))

    text = re.sub(r"^([ \t]*>[ \t]*)(\$\$.+?\$\$)", one_line, text, flags=re.S | re.M)
    lines = text.split("\n")
    for i in range(1, len(lines)):
        if re.match(r">[ \t]*\d+[.)] ", lines[i - 1]) and re.match(r"\d+[.)] ", lines[i]):
            lines[i] = "> " + lines[i]
    return "\n".join(lines)


def localise_images(text: str, folder: Path, captions: bool) -> str:
    """Download every image next to the post and point the post at the copy."""
    names: dict[str, str] = {}

    def fetch(url: str) -> str:
        if url not in names:
            data, kind = request(html.unescape(url))
            if kind not in EXTENSIONS:
                kind = {b"\x89PNG": "image/png", b"\xff\xd8\xff\xe0": "image/jpeg", b"\xff\xd8\xff\xe1": "image/jpeg", b"GIF8": "image/gif", b"RIFF": "image/webp"}.get(data[:4], kind)
            if kind not in EXTENSIONS:
                raise SystemExit(f"Not an image ({kind}): {url[:120]}")
            names[url] = f"{len(names) + 1:02d}.{EXTENSIONS[kind]}"
            (folder / names[url]).write_bytes(data)
        return names[url]

    def swap(m: re.Match) -> str:
        url = m["md"] or m["tag"]
        if not url.startswith("http"):
            return m[0]
        new = m[0].replace(url, fetch(url))
        return f"{new}\n\n*{m['alt']}*" if captions and m["alt"] else new

    return outside(text, lambda t: IMAGE.sub(swap, t))


# ---------------------------------------------------------------- writing and checking

def count_source(text: str) -> dict[str, int]:
    plain = re.sub(CODE, "", text, flags=re.S | re.M)
    return {"formulas": len(re.findall(MATH, plain, re.S)), "images": len(IMAGE.findall(plain)),
            "code blocks": sum(m.group("fence") is not None for m in re.finditer(CODE, text, re.S | re.M))}


def check(slug: str) -> bool:
    text = (BLOG / slug / "index.md").read_text(encoding="utf-8").split("---\n", 2)[2]
    want = count_source(text)
    with tempfile.TemporaryDirectory() as out:
        built = subprocess.run(["hugo", "--source", str(ROOT), "--destination", out, "--buildDrafts", "--quiet"], capture_output=True, text=True)
        if built.returncode:
            print(built.stdout + built.stderr)
            return False
        page = (Path(out) / "blog" / slug / "index.html").read_text(encoding="utf-8")
        sources = re.findall(r"<img\b[^>]*?\bsrc=[\"']?([^\"'\s>]+)", page.split('class="post-content', 1)[1].split('<footer class="post-footer"', 1)[0])
        missing = [s for s in sources if not (Path(out) / (s.lstrip("/") if s.startswith("/") else f"blog/{slug}/{s}")).is_file()]
    body = page.split('class="post-content', 1)[1].split('<footer class="post-footer"', 1)[0]
    got = {"formulas": len(re.findall(r'<span class="katex">', body)), "images": len(sources), "code blocks": len(re.findall(r"<pre\b", body))}
    ok = True
    for key in want:
        same = want[key] == got[key]
        ok &= same
        print(f"  {'ok ' if same else 'BAD'} {key}: source {want[key]}, page {got[key]}")
    seen = re.sub(r"<pre\b.*?</pre>|<code\b.*?</code>|<math\b.*?</math>", "", body, flags=re.S)
    seen = html.unescape(re.sub(r"<[^>]+>", "", seen))
    left = {"image file missing": missing, "unrendered ** or $": re.findall(r".{0,25}(?:\*\*|\$).{0,25}", seen),
            "unknown tag": sorted(set(re.findall(r"<(?:unknown|callout|toggle|quote|tabs?|page|database|equation|meeting-notes|custom-block|external_object_instance|li|todo)\b[^>]*>", text)))}
    for what, items in left.items():
        if items:
            ok = False
            print(f"  BAD {what}: {items[:8]}")
    return ok


def summary(text: str, limit: int = 160) -> str:
    """The first plain sentences of the post, for the list and for search engines. Formulas cannot be shown there."""
    text = re.sub(CODE, "", text, flags=re.S | re.M)
    text = re.sub(r"^#{1,6} .*$|<br\s*/?>", "\n\n", text, flags=re.M)
    words = ""
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block or re.match(r"[#>|<!]|[-*+] |\d+\. |---", block) or re.search(MATH, block, re.S):
            continue
        words += " " + re.sub(r"[*_`]|<[^>]+>", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", " ".join(block.split())))
        if len(words) > limit:
            return " ".join(words.split())[:limit].rsplit(" ", 1)[0].strip() + "…"
    return " ".join(words.split())


def write(post: dict, args: argparse.Namespace) -> None:
    folder = BLOG / args.slug
    index = folder / "index.md"
    if index.exists() and not args.update:
        raise SystemExit(f"{index.relative_to(ROOT)} exists. Use --update to replace its text and images.")
    title, category = args.title or post["title"], args.category or post["category"]
    if index.exists():
        front = index.read_text(encoding="utf-8").split("---\n", 2)[1]
    else:
        if not title:
            raise SystemExit("--title is needed")
        fields = {"title": title, "date": post["date"], "categories": [category] if category else [], "tags": post["tags"],
                  "summary": summary(post["body"])}
        if post["canonical"]:
            fields["canonicalURL"] = post["canonical"]
        front = "".join(f"{k}: {json.dumps(v, ensure_ascii=False) if k != 'date' else v}\n" for k, v in fields.items())

    with tempfile.TemporaryDirectory() as tmp:  # the old post stays until every image has arrived
        source = post["body"].replace("\r\n", "\n").strip()
        body = localise_images(quotes(bold(source)), Path(tmp), captions=args.source == "notion")
        if count_source(source) != count_source(body):
            raise SystemExit(f"conversion changed the post: {count_source(source)} -> {count_source(body)}")
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():
            if re.fullmatch(r"\d{2,}\.\w+", old.name):
                old.unlink()
        for image in Path(tmp).iterdir():
            shutil.copy(image, folder / image.name)
    index.write_text(f"---\n{front}---\n\n{body}\n", encoding="utf-8")
    size = sum(f.stat().st_size for f in folder.iterdir()) / 1e6
    print(f"{index.relative_to(ROOT)} ({size:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=["velog", "notion", "file", "check"])
    ap.add_argument("target", help="URL, file path, or the slug for check")
    ap.add_argument("--slug", help="folder name and URL of the post, in English")
    ap.add_argument("--category")
    ap.add_argument("--title")
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args()
    if args.source == "check":
        args.slug = args.target
    else:
        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", args.slug or ""):
            raise SystemExit("--slug must be lowercase letters, digits and hyphens")
        write({"velog": from_velog, "notion": from_notion, "file": from_file}[args.source](args.target), args)
    sys.exit(0 if check(args.slug) else 1)


if __name__ == "__main__":
    main()
