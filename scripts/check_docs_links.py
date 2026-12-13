"""Check that local HTML links, assets and HTML fragments resolve."""

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__(convert_charrefs=True)
        self.anchors = set()
        self.references = set()
        self.feed(path.read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        for key in ("id", "name"):
            if key in attributes:
                self.anchors.add(attributes[key])
        for key in ("src", "href", "poster", "data-url_root"):
            if attributes.get(key):
                self.references.add(attributes[key])


def check_links(root):
    root = root.resolve()
    pages = {path: Page(path) for path in root.rglob("*.html")}
    failures = []
    checked = 0
    for origin, page in pages.items():
        for reference in sorted(page.references):
            url = urlsplit(reference)
            if url.scheme or url.netloc:
                continue
            path = unquote(url.path)
            if path.startswith("/"):
                target = (root / path.lstrip("/")).resolve()
            elif path:
                target = (origin.parent / path).resolve()
            else:
                target = origin
            if target.is_dir():
                target /= "index.html"
            checked += 1
            if not target.is_file() or not target.is_relative_to(root):
                failures.append(f"{origin.relative_to(root)}: {reference}")
            elif url.fragment and target in pages and unquote(url.fragment) not in pages[target].anchors:
                failures.append(f"{origin.relative_to(root)}: {reference} (missing fragment)")
    if failures:
        raise SystemExit("\n".join(failures))
    if not pages or not checked:
        raise SystemExit(f"No HTML links found under {root}")
    print(f"{checked} local references across {len(pages)} HTML pages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    check_links(parser.parse_args().html)
