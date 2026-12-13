"""Publication boundary tests. No simulator imports, credentials or run data."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.dont_write_bytecode = True
import build


class Publication(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        source = build.read_inputs(build.ROOT)
        for key, text in source.items():
            target = self.root / key
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_text(text, encoding="utf-8")
        (self.root / build.LOCK).write_bytes((build.ROOT / build.LOCK).read_bytes())

    def test_clean_repeat(self):
        a = build.render(self.root)
        build.output(a, root=self.root)
        b = build.render(self.root)
        build.output(b, root=self.root)
        self.assertEqual(a, b)
        self.assertEqual(len(a), len(build.ASSETS) + len(build.SECTIONS) + len(build.REPORTS))

    def test_experiment_journal(self):
        pages = build.render(self.root)
        path = "experiments/exp-003/"
        link = f'href="{build.PREFIX}/{path}"'
        for page in ("index.html", "experiments/index.html"):
            self.assertIn(link, pages[page].decode())
        body = pages[path + "index.html"].decode()
        self.assertIn('<html lang="en">', body)
        self.assertIn('I’m Lasthxpe', body)
        self.assertIn('<h1>How leadership changed in two markets</h1>', body)
        self.assertIn('href="#how-the-stopping-time-changes-the-result"', body)
        self.assertIn('id="how-the-stopping-time-changes-the-result"', body)
        self.assertIn('Stopping tick', body)
        self.assertIn('A05 · 67.128%', body)
        self.assertIn('A06 · 55.436%', body)
        self.assertIn('EXP-004 is planned.', body)
        self.assertIn('$34.445', body)
        self.assertNotIn(r'\$', body)
        self.assertNotIn('<script', body)

    def test_optional_analysis_never_becomes_input(self):
        before = build.render(self.root)
        for filename in build.ANALYSIS:
            (self.root / "research" / filename).write_bytes(b"not a site input")
        self.assertEqual(build.render(self.root), before)
        (self.root / "research/unknown.py").touch()
        with self.assertRaisesRegex(ValueError, "Unapproved file"):
            build.render(self.root)

    def test_article_formatting(self):
        toc, page = build.article("## Findings\n\n| Tick | Price |\n|---|---:|\n| 1 | **−$1,234.56** |")
        self.assertIn('href="#findings"', toc)
        self.assertIn('<td class="number"><strong>−$1,234.56</strong></td>', page)
        self.assertEqual(build.inline(r"\$1"), "$1")
        self.assertEqual(build.inline(f"[Index]({build.HOST}{build.PREFIX}/experiments/)"),
                         f'<a href="{build.PREFIX}/experiments/">Index</a>')
        for target in ("https://example.org/", build.REPO + ".example/", build.REPO + "/../escape"):
            with self.assertRaisesRegex(ValueError, "Unexpected journal link"):
                build.inline(f"[text]({target})")

    def test_disclosure_even_after_updating_hashes(self):
        file = self.root / "research/EXP-001.md"
        file.write_text(file.read_text(encoding="utf-8").replace("Lasthxpe", "someone", 1), encoding="utf-8")
        hashes = build.fingerprint(build.read_inputs(self.root))
        (self.root / build.LOCK).write_text(json.dumps(hashes), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disclosure"):
            build.render(self.root)

    def test_unlisted_draft(self):
        (self.root / "research/draft.md").touch()
        with self.assertRaises(ValueError):
            build.render(self.root)

    def test_unreviewed_text(self):
        (self.root / "site/templates/home.html").write_text("Unexpected")
        with self.assertRaisesRegex(ValueError, "approved list"):
            build.render(self.root)

    def test_secret_in_source(self):
        (self.root / "site/templates/home.html").write_text("token" + "=" + "x" * 26)
        with self.assertRaisesRegex(ValueError, "restricted"):
            build.render(self.root)

    def test_unexpected_artifact(self):
        pages = build.render(self.root)
        build.output(pages, root=self.root)
        for name in ("history.sqlite", "data.zip", ".private", "notes.md", "export.bin"):
            file = self.root / "_site" / name
            file.touch()
            with self.assertRaises(ValueError):
                build.output(pages, True, self.root)
            file.unlink()

    def test_changed_artifact(self):
        pages = build.render(self.root)
        build.output(pages, root=self.root)
        (self.root / "_site/index.html").write_text("Altered")
        with self.assertRaises(ValueError):
            build.output(pages, True, self.root)

    def test_hardlink(self):
        (self.root / "alias").hardlink_to(self.root / "research/README.md")
        with self.assertRaises(ValueError):
            build.render(self.root)

    def test_symlink(self):
        file = self.root / "site/assets/paths.svg"
        file.unlink()
        try:
            file.symlink_to(self.root / "README.md")
        except OSError:
            self.skipTest("OS did not grant symlink creation")
        with self.assertRaises(ValueError):
            build.render(self.root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
