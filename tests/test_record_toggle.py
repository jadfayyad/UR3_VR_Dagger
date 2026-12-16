import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from record_toggle import EventGate, reserve_episode


def event(sequence, session="a" * 32):
    return json.dumps({"schema": 1, "session": session, "sequence": sequence, "stamp_ns": 1700000000000000000})


class ToggleTests(unittest.TestCase):
    def test_duplicate_or_reordered_events_do_not_toggle_again(self):
        gate = EventGate()
        self.assertIsNotNone(gate.accept(event(1)))
        self.assertIsNone(gate.accept(event(1)))
        self.assertIsNotNone(gate.accept(event(3)))
        self.assertIsNone(gate.accept(event(2)))
        self.assertIsNotNone(gate.accept(event(1, "b" * 32)))

    def test_invalid_events_do_not_change_state(self):
        gate = EventGate()
        for text in ("not json", "[]", "{}", event(0), event(True)):
            with self.subTest(text=text), self.assertRaises(ValueError):
                gate.accept(text)
        self.assertIsNotNone(gate.accept(event(1)))

    def test_numbers_continue_after_legacy_folders_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(reserve_episode(root).name, "demo1")
            self.assertEqual(reserve_episode(root).name, "demo2")
            (root / "demo06").mkdir()
            (root / "demo06" / "keep").write_text("original")
            self.assertEqual(reserve_episode(root).name, "demo7")
            self.assertEqual((root / "demo06" / "keep").read_text(), "original")


if __name__ == "__main__":
    unittest.main(verbosity=2)
