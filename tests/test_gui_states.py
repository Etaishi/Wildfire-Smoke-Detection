"""State checks for the Streamlit GUI."""

import pathlib
import shutil
import tempfile
import time
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from streamlit.testing.v1 import AppTest

import GUI

ROOT = pathlib.Path(__file__).resolve().parents[1]
GUI_FILE = ROOT / "GUI.py"
CHECKPOINT = ROOT / "model_retinanet.pt"


class ColdLaunchTest(unittest.TestCase):
    def test_cold_launch_renders_rail_and_upload_card(self):
        at = AppTest.from_file(str(GUI_FILE), default_timeout=300).run()
        self.assertEqual([str(e.value) for e in at.exception], [])
        self.assertEqual(
            [list(r.options) for r in at.radio],
            [["RetinaNet", "Baseline Model", "Compare both"]],
        )
        self.assertEqual([r.value for r in at.radio], ["RetinaNet"])
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("No file selected", text)
        self.assertIn(
            "Upload an image or a video to run the detector.", text
        )
        self.assertIn("NaN", text)
        if CHECKPOINT.exists():
            self.assertNotIn("Local file", text)

    def test_missing_checkpoint_reports_readme_and_disables_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            copied = pathlib.Path(tmp) / "GUI.py"
            shutil.copyfile(GUI_FILE, copied)
            at = AppTest.from_file(str(copied), default_timeout=300).run()

        self.assertEqual([str(e.value) for e in at.exception], [])
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("File not found", text)
        self.assertIn("Checkpoint file not found.", text)
        self.assertIn("README", text)
        self.assertIn("pre-trained models", text)
        self.assertIn('role="alert"', text)
        self.assertIn('role="status"', text)
        self.assertTrue(at.file_uploader[0].disabled)

    def test_uploader_accepts_images_and_videos(self):
        at = AppTest.from_file(str(GUI_FILE), default_timeout=300).run()
        allowed = at.file_uploader[0].allowed_type

        self.assertIn(".jpg", allowed)
        self.assertIn(".mp4", allowed)

    def test_compare_reports_both_missing_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            copied = pathlib.Path(tmp) / "GUI.py"
            shutil.copyfile(GUI_FILE, copied)
            at = AppTest.from_file(str(copied), default_timeout=300).run()
            at.radio[0].set_value("Compare both").run()

        self.assertEqual([str(e.value) for e in at.exception], [])
        text = " ".join(m.value for m in at.markdown)
        self.assertIn("Checkpoint file not found.", text)
        self.assertIn("model_retinanet.pt", text)
        self.assertIn("model_baseline.pt", text)
        self.assertEqual(
            [list(r.options) for r in at.radio],
            [["RetinaNet", "Baseline Model", "Compare both"]],
        )
        self.assertTrue(at.file_uploader[0].disabled)

    def test_no_network_download_path(self):
        source = GUI_FILE.read_text(encoding="utf-8").lower()
        for needle in ("huggingface", "hf_repo_id", "hf_hub_download"):
            self.assertNotIn(needle, source)


class SourceKindTest(unittest.TestCase):
    def test_extension_decides_photo_or_video(self):
        self.assertEqual(
            GUI._source_kind(SimpleNamespace(name="clip.MP4")), "video"
        )
        self.assertEqual(
            GUI._source_kind(SimpleNamespace(name="frame.JPG")), "image"
        )
        self.assertIsNone(GUI._source_kind(None))


class DetectArchTest(unittest.TestCase):
    def test_fpn_probe_256_is_four_level(self):
        info = GUI._detect_arch(
            {"backbone.fpn.inner_blocks.0.0.weight": np.zeros((256, 256, 1, 1))}
        )
        self.assertTrue(info["extra_fpn_layer"])
        self.assertEqual(info["arch"], "retinanet")

    def test_fpn_probe_512_is_three_level(self):
        info = GUI._detect_arch(
            {"backbone.fpn.inner_blocks.0.0.weight": np.zeros((256, 512, 1, 1))}
        )
        self.assertFalse(info["extra_fpn_layer"])

    def test_rpn_and_roi_heads_mean_faster_rcnn(self):
        self.assertEqual(
            GUI._detect_arch({"rpn.head.conv.weight": np.zeros(1)})["arch"],
            "fasterrcnn",
        )
        self.assertEqual(
            GUI._detect_arch({"roi_heads.box_head.fc.weight": np.zeros(1)})["arch"],
            "fasterrcnn",
        )

    def test_retinanet_head_batch_norm(self):
        info = GUI._detect_arch(
            {"head.classification_head.conv.0.running_mean": np.zeros(1)}
        )
        self.assertTrue(info["has_bn"])


class CompareTest(unittest.TestCase):
    def _results(self):
        return {
            "RetinaNet": {
                "dt": 0.30,
                "detections": [(np.array([10, 10, 40, 40], dtype=float), 0.90)],
            },
            "Baseline Model": {
                "dt": 0.45,
                "detections": [],
            },
        }

    def test_summary_picks_faster_model(self):
        stats = GUI.comparison_stats(self._results())

        self.assertEqual(stats["fastest"], "RetinaNet")
        self.assertAlmostEqual(stats["gap_ms"], 150.0, places=3)
        self.assertAlmostEqual(stats["gap_pct"], 33.333, places=2)
        self.assertEqual(
            stats["counts"], {"RetinaNet": 1, "Baseline Model": 0}
        )

    def test_summary_html_names_faster_model_and_gap(self):
        html = GUI.compare_summary_html(self._results())

        self.assertIn("Faster", html)
        self.assertIn("RetinaNet", html)
        self.assertIn("150 ms", html)
        self.assertIn("+1 (1 / 0)", html)

    def test_compare_frame_html_renders_two_cells(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)

        html = GUI.compare_frame_html(frame, self._results(), 0.5)

        self.assertIn('class="compare-grid"', html)
        self.assertEqual(html.count('class="compare-cell"'), 2)
        self.assertEqual(html.count('class="metric-card'), 2)
        self.assertIn("RetinaNet", html)
        self.assertIn("Baseline Model", html)
        self.assertIn("No smoke above 0.50", html)

    def test_crop_keeps_right_edge_detection_visible(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        results = {
            "RetinaNet": {
                "dt": 0.30,
                "detections": [
                    (np.array([140, 50, 155, 70], dtype=float), 0.90)
                ],
            },
            "Baseline Model": {"dt": 0.45, "detections": []},
        }

        x0, y0, crop_w, crop_h = GUI._compare_crop_window(frame, results)

        self.assertEqual((crop_w, crop_h), (120, 120))
        self.assertEqual(x0, 40)
        shifted = GUI._shift_detections(
            results["RetinaNet"]["detections"], x0, y0, crop_w, crop_h
        )
        self.assertEqual(len(shifted), 1)
        self.assertEqual(tuple(shifted[0][0]), (100.0, 50.0, 115.0, 70.0))

    def test_crop_is_centred_without_detections(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        results = {
            "RetinaNet": {"dt": 0.30, "detections": []},
            "Baseline Model": {"dt": 0.45, "detections": []},
        }

        x0, _, _, _ = GUI._compare_crop_window(frame, results)

        self.assertEqual(x0, 20)

    def test_compare_empty_html_renders_two_snapshots(self):
        html = GUI.compare_empty_html()

        self.assertEqual(html.count("No snapshot yet"), 2)
        self.assertIn("RetinaNet", html)
        self.assertIn("Baseline Model", html)


class DrawTest(unittest.TestCase):
    def test_draw_halo_stroke_and_count(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        detections = [(np.array([40, 40, 100, 90], dtype=float), 0.90)]

        drawn, count = GUI.draw(frame, detections, "RetinaNet")

        self.assertEqual(count, 1)
        self.assertEqual(
            tuple(drawn[92, 70]), GUI.TOKEN_BACKGROUND_BGR
        )
        self.assertEqual(
            tuple(drawn[40, 70]),
            GUI._hex_to_bgr(GUI.MODEL_CONFIGS["RetinaNet"]["color"]),
        )


class BenchmarkFairnessTest(unittest.TestCase):
    def test_timing_repeats_interleaves_and_reports_median(self):
        calls = []

        class StubDetector:
            def __init__(self, name, delay):
                self.name = name
                self.delay = delay

            def __call__(self, images):
                calls.append(self.name)
                time.sleep(self.delay)
                return [
                    {
                        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                        "scores": torch.tensor([0.9]),
                        "labels": torch.tensor([1]),
                    }
                ]

        models = {
            "fast": StubDetector("fast", 0.001),
            "slow": StubDetector("slow", 0.02),
        }
        frame = np.zeros((60, 80, 3), dtype=np.uint8)

        results = GUI._time_models(models, frame, 0.5)

        self.assertEqual(results["fast"]["runs"], GUI.BENCHMARK_TIMED_RUNS)
        self.assertEqual(results["slow"]["runs"], GUI.BENCHMARK_TIMED_RUNS)
        for name in models:
            self.assertLessEqual(
                results[name]["dt_min"], results[name]["dt"]
            )
            self.assertLessEqual(
                results[name]["dt"], results[name]["dt_max"]
            )
            self.assertEqual(len(results[name]["detections"]), 1)
        self.assertGreater(results["slow"]["dt"], results["fast"]["dt"])

        timed = calls[2 * GUI.BENCHMARK_WARMUP_RUNS:]
        rounds = [timed[i:i + 2] for i in range(0, len(timed), 2)]
        self.assertEqual(rounds[0], ["fast", "slow"])
        self.assertEqual(rounds[1], ["slow", "fast"])


if __name__ == "__main__":
    unittest.main()
