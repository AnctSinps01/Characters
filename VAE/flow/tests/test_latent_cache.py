import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from VAE.data import GlyphStore
from VAE.flow import train_e2e as tr
from VAE.flow.latent_cache import cache_key, load_cache, save_cache
from VAE.flow.train_f9_small import parse_args


class LatentCacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        writers = []
        for i in range(7):
            pixels = np.random.default_rng(i).integers(0, 256, (35, 64, 64), dtype=np.uint8)
            np.save(root / f"{i}.npy", pixels)
            writers.append(dict(id=i, split="train", file=f"{i}.npy", labels=list(range(35))))
        chars = tr.REFSWAP_CHARS + list("abcdefghijklmnopqrstuvwxyzABC")
        (root / "manifest.json").write_text(json.dumps(dict(
            version=1, image_size=64, writers=writers, characters=chars)))
        self.store = GlyphStore(root, cache_size=2)
        self.addCleanup(self.store.close)
        self.vae = root / "p0.pt"
        self.vae.write_bytes(b"p0")
        self.path = root / "means.npz"
        self.key = cache_key(self.store, self.vae, True)
        self.means = torch.randn(self.key["count"], 4, 8, 8).half()

    def test_disk_round_trip_and_fail_closed(self):
        save_cache(self.path, self.key, self.means)
        self.assertTrue(torch.equal(self.means, load_cache(self.path, self.key, "cpu")))
        with self.assertRaises(FileExistsError):
            save_cache(self.path, self.key, self.means)
        for key in [dict(self.key, manifest="new order"), cache_key(self.store, self.vae, False)]:
            with self.assertRaises(ValueError):
                load_cache(self.path, key, "cpu")
        self.vae.write_bytes(b"updated p0")
        with self.assertRaises(ValueError):
            load_cache(self.path, cache_key(self.store, self.vae, True), "cpu")
        self.means[0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            save_cache(self.path, self.key, self.means)

    def test_labels_only_stats_sampling_and_previews(self):
        device = torch.device("cpu")
        full = tr.SplitTensorStore(self.store, "train", device, False)
        with patch.object(self.store, "writer_images", side_effect=AssertionError("read training pixels")):
            lazy = tr.SplitTensorStore(self.store, "train", device, False, load_images=False)
            self.assertIsNone(lazy.images_np)
            self.assertIsNone(lazy.images)
            stats = tr.compute_latent_stats(None, lazy, device, True, cached_latents=self.means)
            torch.testing.assert_close(stats.mean, self.means.float().mean((0, 2, 3)))
            for field in ("starts", "lengths", "labels", "col_index"):
                self.assertTrue(torch.equal(getattr(lazy, field), getattr(full, field)))
        writers = tr.pick_diverse_train_writers(lazy, self.store.characters)
        a, b = [tr.prepare_refswap_suite(x, self.store.characters, writers) for x in (full, lazy)]
        self.store.close()
        for x, y in zip(a, b):
            for left, right in zip(x["writers"], y["writers"]):
                for k in left:
                    np.testing.assert_array_equal(left[k], right[k])

    def test_default_only_for_noaug_f9(self):
        args = parse_args(["--noaug-precompute", "--local-only"])
        cfg = tr.TrainE2EConfig(f9_scratch=True, p_aug=0.)
        self.assertEqual(tr.train_cache_path(args, cfg, True), tr.DEFAULT_LATENT_CACHE)
        self.assertIsNone(tr.train_cache_path(args, cfg, False))
        args.data = "different"
        self.assertIsNone(tr.train_cache_path(args, cfg, True))
        args.latent_cache = str(self.path)
        self.assertEqual(tr.train_cache_path(args, cfg, True), self.path)
        with self.assertRaises(ValueError):
            tr.train_cache_path(args, cfg, False)
        self.assertIsNone(tr.train_cache_path(parse_args(["--latent-cache", "off"]), cfg, True))
