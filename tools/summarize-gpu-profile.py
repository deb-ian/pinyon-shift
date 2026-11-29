#!/usr/bin/env python3
"""Summarize the FH1 native executor's periodic GPU profile from a runtime log.

A run with `--fh1_native_gpu_profile=true` (and optionally
`--fh1_native_gpu_profile_draws=true`) logs a profile window every
`fh1_native_stats_frames` frames (default 600):

    FH1 native executor (Vulkan) gpu ms/frame over 600 frames (2 dropped):
        frame 18.912 transfers 0.941 resolves 0.612 clears 0.041
        texture_reloads 0.204 texture_loads 0.031
    FH1 native executor (Vulkan) gpu ms/frame by draw rendering:
        <label> <ms> x<count>; ...
    FH1 native executor (Vulkan) heaviest rendering ended by, per frame:
        <count> <ender>; ...

This tool parses those lines and ranks them. Read the numbers as:

- `frame` is the elapsed GPU span from the frame's first timed phase to its
  swap, idle gaps included: it is an upper bound, not active GPU execution.
- `transfers`, `resolves`, `clears`, `texture_reloads` and `texture_loads`
  are active GPU times of the executor's non-draw phases. They are part of
  the frame span, not additional to it.
- `by draw rendering` entries are the timed spans of whole draw renderings
  (a state + targets + draws group); they overlap nothing else and together
  cover the scene-draw part of the frame. Labels starting with `P ` (Vulkan,
  with `fh1_native_gpu_profile_draws`) are timed by pixel shader instead.
- Windows are independent snapshots; never sum them, and never sum a
  window's phases and renderings as if they were disjoint events.

Usage:
    python tools/summarize-gpu-profile.py LOG [LOG ...] [--top N] [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


# Vulkan: "gpu ms/frame over 600 frames (2 dropped): frame 18.9 transfers ..."
VULKAN_FRAME = re.compile(
    r"FH1 native executor \(Vulkan\) gpu ms/frame over (?P<frames>\d+) frames "
    r"(?:\((?P<dropped>\d+) dropped\): )?(?P<phases>.*)$"
)
# D3D12: "gpu ms/frame over 600 frames: transfers ..." (no frame/scene span)
D3D12_FRAME = re.compile(
    r"FH1 native executor gpu ms/frame over (?P<frames>\d+) frames: (?P<phases>.*)$"
)
PHASE_PAIR = re.compile(r"(frame|transfers|resolves|clears|texture_reloads|texture_loads) "
                        r"([0-9.]+)")
CENSUS = re.compile(
    r"FH1 native executor(?: \(Vulkan\))? frame=(?P<frame>\d+) draws=(?P<draws>\d+) "
    r"resolves=(?P<resolves>\d+) surfaces=(?P<surfaces>\d+)"
)
RENDERINGS = re.compile(r"gpu ms/frame by draw rendering: (.*)$")
RENDERING_ITEM = re.compile(r"(?P<label>.*?) (?P<ms>[0-9.]+)ms x(?P<count>[0-9.]+)")
ENDERS = re.compile(r"heaviest rendering ended by, per frame: (.*)$")
ENDER_ITEM = re.compile(r"(?P<count>[0-9.]+) (?P<name>[^;]+)")
OCCLUSION = re.compile(r"FH1 occlusion culling: tested=(?P<tested>\d+) culled=(?P<culled>\d+)")


def parse_log(path: Path) -> list:
    windows = []
    current = None
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            census = CENSUS.search(line)
            if census:
                current = {
                    "log": str(path), "line": line_number, "census_frame": int(census["frame"]),
                    "draws": int(census["draws"]), "resolves": int(census["resolves"]),
                    "surfaces": int(census["surfaces"]),
                    "phases_ms": {}, "renderings": [], "enders": [], "occlusion": None,
                }
                continue
            match = VULKAN_FRAME.search(line) or D3D12_FRAME.search(line)
            if match:
                phases = dict(PHASE_PAIR.findall(match.group("phases")))
                window = current or {"log": str(path), "line": line_number}
                window.update({
                    "frames": int(match.group("frames")),
                    "dropped": int(match.groupdict().get("dropped") or 0),
                    "phases_ms": {k: float(v) for k, v in phases.items()},
                    "renderings": [], "enders": [], "occlusion": window.get("occlusion"),
                })
                windows.append(window)
                current = None
                continue
            match = RENDERINGS.search(line)
            if match and windows:
                for item in match.group(1).split("; "):
                    fields = RENDERING_ITEM.match(item)
                    if fields:
                        windows[-1]["renderings"].append({
                            "label": fields.group("label"),
                            "ms_per_frame": float(fields.group("ms")),
                            "count_per_frame": float(fields.group("count")),
                        })
                continue
            match = ENDERS.search(line)
            if match and windows:
                for item in ENDER_ITEM.finditer(match.group(1)):
                    windows[-1]["enders"].append({
                        "count_per_frame": float(item.group("count")),
                        "ender": item.group("name").strip(),
                    })
                continue
            match = OCCLUSION.search(line)
            if match:
                counted = {"tested": int(match["tested"]), "culled": int(match["culled"])}
                if current is not None:
                    current["occlusion"] = counted
                if windows:
                    windows[-1]["occlusion"] = counted
                continue
    return windows


def rank_phases(window: dict) -> list:
    phases = list(window["phases_ms"].items())
    return sorted(phases, key=lambda item: item[1], reverse=True)


def render(window: dict, top: int) -> str:
    lines = []
    where = "{}:{}".format(window["log"], window["line"])
    head = "{}: {} frames/window ({} dropped)".format(
        where, window.get("frames", "?"), window.get("dropped", 0))
    if "draws" in window:
        head += (", census frame {}: draws {}, resolves {}, surfaces {}".format(
            window["census_frame"], window["draws"], window["resolves"], window["surfaces"]))
    lines.append(head)
    frame_span = window["phases_ms"].get("frame")
    for name, ms in rank_phases(window):
        share = " ({:4.1f}% of frame)".format(100.0 * ms / frame_span) \
            if frame_span and name != "frame" else ""
        lines.append("  {:<16} {:8.3f} ms/frame{}".format(name, ms, share))
    if window["renderings"]:
        lines.append("  heaviest draw renderings (scene-draw spans, not additive with phases):")
        for entry in window["renderings"][:top]:
            lines.append("    {:8.3f} ms/frame x{:7.1f}  {}".format(
                entry["ms_per_frame"], entry["count_per_frame"], entry["label"]))
    if window["enders"]:
        ended = "; ".join("{:.1f} {}".format(entry["count_per_frame"], entry["ender"])
                          for entry in window["enders"][:8])
        lines.append("  heaviest rendering ended by, per frame: {}".format(ended))
    if window.get("occlusion"):
        occ = window["occlusion"]
        share = 100.0 * occ["culled"] / occ["tested"] if occ["tested"] else 0.0
        lines.append("  occlusion culling: tested {}, culled {} ({:.1f} %)".format(
            occ["tested"], occ["culled"], share))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", type=Path, nargs="+", help="runtime.log files to parse")
    parser.add_argument("--top", type=int, default=16, help="renderings to list per window")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    args = parser.parse_args()
    windows = []
    for path in args.logs:
        windows.extend(parse_log(path))
    if not windows:
        print("no executor GPU profile windows found; was --fh1_native_gpu_profile=true set "
              "at launch? (profile lines appear every fh1_native_stats_frames frames)",
              file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(windows, indent=2))
    else:
        for window in windows:
            print(render(window, args.top))
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
