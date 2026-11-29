import importlib.util
import json
import pathlib
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "summarize-gpu-profile.py"
SPEC = importlib.util.spec_from_file_location("summarize_gpu_profile", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


VULKAN_WINDOW = (
    '[2026-11-29 12:00:00.000] [info] [gpu] [t1] FH1 native executor (Vulkan) frame=1800 '
    'draws=2450 resolves=12 surfaces=34 skips={a 1} stats={draws 2450}\n'
    '[2026-11-29 12:00:00.000] [info] [gpu] [t1] FH1 occlusion culling: tested=1000 culled=250\n'
    '[2026-11-29 12:00:00.000] [info] [gpu] [t1] FH1 native executor (Vulkan) gpu ms/frame '
    'over 600 frames (2 dropped): frame 18.912 transfers 0.941 resolves 0.612 clears 0.041 '
    'texture_reloads 0.204 texture_loads 0.031\n'
    '[2026-11-29 12:00:00.000] [info] [gpu] [t1] FH1 native executor (Vulkan) gpu ms/frame by '
    'draw rendering: R 3021 1280x720 12.400ms x190.0; P 0123456789ABCDEF 2.100ms x12.0\n'
    '[2026-11-29 12:00:00.000] [info] [gpu] [t1] FH1 native executor (Vulkan) heaviest '
    'rendering ended by, per frame: 180.0 end_command; 10.0 resolve\n'
)

D3D12_WINDOW = (
    '[2026-11-29 12:00:00.000] [info] [gpu] [t1] FH1 native executor gpu ms/frame over 600 '
    'frames: transfers 0.941 resolves 0.612 clears 0.041 texture_reloads 0.204 '
    'texture_loads 0.031\n'
)


class SummarizeGpuProfileTest(unittest.TestCase):
    def write(self, directory, name, text):
        path = pathlib.Path(directory) / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_vulkan_window(self):
        with tempfile.TemporaryDirectory() as directory:
            log = self.write(directory, "runtime.log", VULKAN_WINDOW)
            windows = MODULE.parse_log(log)
        self.assertEqual(len(windows), 1)
        window = windows[0]
        self.assertEqual(window["frames"], 600)
        self.assertEqual(window["dropped"], 2)
        self.assertEqual(window["draws"], 2450)
        self.assertEqual(window["surfaces"], 34)
        self.assertAlmostEqual(window["phases_ms"]["frame"], 18.912)
        self.assertAlmostEqual(window["phases_ms"]["transfers"], 0.941)
        self.assertEqual(len(window["renderings"]), 2)
        self.assertEqual(window["renderings"][0]["label"], "R 3021 1280x720")
        self.assertAlmostEqual(window["renderings"][0]["ms_per_frame"], 12.400)
        self.assertAlmostEqual(window["renderings"][0]["count_per_frame"], 190.0)
        self.assertEqual(window["renderings"][1]["label"], "P 0123456789ABCDEF")
        self.assertEqual(window["enders"][0]["ender"], "end_command")
        self.assertEqual(window["occlusion"], {"tested": 1000, "culled": 250})
        ranked = MODULE.rank_phases(window)
        self.assertEqual(ranked[0][0], "frame")

    def test_d3d12_window_has_no_frame_span(self):
        with tempfile.TemporaryDirectory() as directory:
            log = self.write(directory, "runtime.log", D3D12_WINDOW)
            windows = MODULE.parse_log(log)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["frames"], 600)
        self.assertNotIn("frame", windows[0]["phases_ms"])
        self.assertAlmostEqual(windows[0]["phases_ms"]["transfers"], 0.941)

    def test_render_orders_phases_descending(self):
        with tempfile.TemporaryDirectory() as directory:
            log = self.write(directory, "runtime.log", VULKAN_WINDOW)
            windows = MODULE.parse_log(log)
        text = MODULE.render(windows[0], 16)
        self.assertIn("18.912 ms/frame", text)
        self.assertIn("heaviest draw renderings", text)
        self.assertIn("R 3021 1280x720", text)
        self.assertIn("occlusion culling: tested 1000, culled 250 (25.0 %)", text)
        frame_pos = text.index("frame")
        transfers_pos = text.index("transfers")
        self.assertLess(frame_pos, transfers_pos)

    def test_missing_profile_reports_error(self):
        with tempfile.TemporaryDirectory() as directory:
            log = self.write(directory, "runtime.log", "nothing here\n")
            self.assertEqual(MODULE.parse_log(log), [])

    def test_json_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            log = self.write(directory, "runtime.log", VULKAN_WINDOW)
            windows = MODULE.parse_log(log)
        # The JSON output must serialize (floats, strings only).
        json.dumps(windows)


if __name__ == "__main__":
    unittest.main()
