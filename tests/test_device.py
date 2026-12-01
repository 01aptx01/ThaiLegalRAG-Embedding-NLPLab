import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from thai_legal_rag.device import resolve_device


def fake_torch(cuda=False, xpu=False, mps=False):
    backend = lambda value: SimpleNamespace(is_available=lambda: value)
    return SimpleNamespace(cuda=backend(cuda), xpu=backend(xpu),
                           backends=SimpleNamespace(mps=backend(mps)))


class DeviceSelectionTests(unittest.TestCase):
    def test_auto_selects_available_accelerator_in_priority_order(self):
        for flags, expected in [
            ({}, "cpu"), ({"mps": True}, "mps"),
            ({"xpu": True, "mps": True}, "xpu"),
            ({"cuda": True, "xpu": True, "mps": True}, "cuda"),
        ]:
            with self.subTest(expected=expected), patch.dict(sys.modules, {"torch": fake_torch(**flags)}):
                self.assertEqual(resolve_device(), expected)

    def test_explicit_selection_and_unavailable_backend(self):
        with patch.dict(sys.modules, {"torch": fake_torch(mps=True)}):
            self.assertEqual(resolve_device("mps"), "mps")
            self.assertEqual(resolve_device("cpu"), "cpu")
            with self.assertRaisesRegex(RuntimeError, "CUDA.*not available"):
                resolve_device("cuda")

    def test_older_torch_without_optional_backends(self):
        old = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), backends=SimpleNamespace())
        with patch.dict(sys.modules, {"torch": old}):
            self.assertEqual(resolve_device(), "cpu")


if __name__ == "__main__":
    unittest.main()
