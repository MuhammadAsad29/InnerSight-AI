import unittest
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


class SuiteEditorPlacementParser(HTMLParser):
    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    def __init__(self):
        super().__init__()
        self.stack = []
        self.ancestors = None

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if attributes.get("id") == "suite-editor":
            self.ancestors = list(self.stack)
        if tag not in self.VOID_TAGS:
            self.stack.append((tag, attributes.get("id"), "hidden" in attributes))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break


class UiTests(unittest.TestCase):
    def test_create_suite_form_is_not_inside_hidden_workspace(self):
        parser = SuiteEditorPlacementParser()
        parser.feed((ROOT / "static" / "index.html").read_text(encoding="utf-8"))
        self.assertIsNotNone(parser.ancestors)
        self.assertNotIn("suite-workspace", [element_id for _, element_id, _ in parser.ancestors])
        self.assertFalse(any(is_hidden for _, _, is_hidden in parser.ancestors))


if __name__ == "__main__":
    unittest.main()
