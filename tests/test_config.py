from __future__ import annotations

import unittest
from pathlib import Path

from src.config import ChunkConfig, Paths, RetrievalConfig, load_config


class ConfigTest(unittest.TestCase):
    def test_chunk_defaults_are_consistent(self) -> None:
        config = ChunkConfig()
        self.assertLess(config.overlap_tokens, config.size_tokens)
        self.assertGreaterEqual(config.min_chars, 0)

    def test_chunk_rejects_bad_overlap(self) -> None:
        with self.assertRaises(ValueError):
            ChunkConfig(size_tokens=100, overlap_tokens=100)

    def test_retrieval_requires_sources(self) -> None:
        with self.assertRaises(ValueError):
            RetrievalConfig(min_official_sources=0)

    def test_paths_layout(self) -> None:
        paths = Paths.under(Path("example-root"))
        self.assertEqual(paths.data.name, "data")
        self.assertEqual(paths.raw.parent.name, "data")
        self.assertEqual(paths.raw.name, "raw")

    def test_out_dir_override(self) -> None:
        config = load_config(out_dir="custom_outputs", dry_run=True)
        self.assertEqual(config.paths.outputs, Path("custom_outputs").resolve())

    def test_dry_run_flag(self) -> None:
        config = load_config(dry_run=True)
        self.assertTrue(config.dry_run)


if __name__ == "__main__":
    unittest.main()
