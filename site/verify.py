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
