"""Finding cameras by NAME, and what USB link each one sits on. Nothing here opens a camera except
`list_modes`, which asks one named camera for its modes.

Rules (binding, see memory "no-iphone-camera"):
- a camera is opened by its AVFoundation name, never by index; indices reorder on this Mac and one is the iPhone;
- names that look like the iPhone's Continuity Camera are refused outright;
- two cameras with the same name cannot be told apart by ffmpeg's name lookup, so that is refused too.

The parsers take text / dicts, so tests feed them canned output.
"""

from __future__ import annotations

import json
import re
import subprocess

FORBIDDEN = ("iphone", "continuity", "desk view")
BYTES_PER_PX = {"nv12": 1.5, "yuv420p": 1.5, "uyvy422": 2.0, "yuyv422": 2.0, "0rgb": 4.0, "bgr0": 4.0}

# USB periodic (isochronous) bandwidth a camera can actually get, MB/s. USB 2.0: one high-bandwidth
# isochronous endpoint moves at most 3 x 1024 B per 125 us microframe = 24.6 MB/s, and all periodic traffic
# is capped at 80 % of the bus (~48 MB/s). USB 3.x Gen 1: one isochronous endpoint at most 48 KiB per
# 125 us = 393 MB/s; the 5 Gb/s link after 8b/10b coding and the 90 % periodic cap leaves ~360 MB/s to share.
LINK = {
    "high_speed": {"label": "USB 2.0 (480 Mb/s)", "per_camera_MBps": 24.6, "shared_MBps": 48.0},
    "super_speed": {"label": "USB 3 Gen 1 (5 Gb/s)", "per_camera_MBps": 393.0, "shared_MBps": 360.0},
    "super_speed_plus": {"label": "USB 3 Gen 2 (10 Gb/s)", "per_camera_MBps": 393.0, "shared_MBps": 720.0},
}


def check_name(name: str) -> str:
    """The name, if it is one we may open. Raises on anything that could be the iPhone or an index."""
    n = (name or "").strip()
    if not n:
        raise ValueError("empty camera name")
    if n.isdigit() or re.fullmatch(r"\[?\d+\]?", n):
        raise ValueError(f"{name!r} looks like a device index; cameras are opened by name only")
    if any(f in n.lower() for f in FORBIDDEN):
        raise ValueError(f"refusing {name!r}: it looks like the iPhone's Continuity Camera")
    return n


# -- listing names: ffmpeg -f avfoundation -list_devices true -i "" ------------------------------------------


def list_cmd() -> list[str]:
    return ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""]


def parse_list(text: str) -> list[str]:
    """Video device names, in the order ffmpeg printed them. Indices are thrown away on purpose."""
    names, video = [], False
    for line in text.splitlines():
        if "AVFoundation video devices" in line:
            video = True
            continue
        if "AVFoundation audio devices" in line:
            break
        m = re.search(r"\]\s*\[(\d+)\]\s*(.+?)\s*$", line)
        if video and m:
            names.append(m.group(2))
    return names


def list_names(run=subprocess.run) -> list[str]:
    """Every video device's name. Lists only; opens nothing."""
    r = run(list_cmd(), capture_output=True, text=True, timeout=20)
    return parse_list((r.stderr or "") + (r.stdout or ""))


def resolve(wanted: list[str], present: list[str]) -> dict:
    """Are the wanted cameras there, exactly once each?"""
    out = {"present": present, "cams": {}, "ok": True}
    for w in wanted:
        check_name(w)
        n = present.count(w)
        # ffmpeg's avfoundation picks the FIRST device whose name starts with what it is given (strncmp over
        # strlen(name)), so "USB Camera" would also open "USB Camera 2", or whichever is listed first.
        longer = [p for p in present if p != w and p.startswith(w)]
        why = ("not found" if n == 0 else
               f"{n} devices share this name; ffmpeg opens the first, so they cannot be told apart" if n > 1 else
               f"ffmpeg matches names by prefix and {longer} also start with it" if longer else "")
        ok = n == 1 and not longer
        out["cams"][w] = {"found": n, "ok": ok, "why": why}
        out["ok"] &= ok
    if len(set(wanted)) != len(wanted):
        out["ok"], out["why"] = False, "the same name was given twice"
    out["forbidden_present"] = [p for p in present if any(f in p.lower() for f in FORBIDDEN)]
    return out


# -- modes of one named camera ---------------------------------------------------------------------------


def modes_cmd(name: str, pixel_format: str = "nv12") -> list[str]:
    """Ask for an impossible size: AVFoundation refuses and prints the camera's real modes."""
    return ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-pixel_format", pixel_format, "-video_size", "1x1",
            "-i", f"{check_name(name)}:none", "-frames:v", "1", "-f", "null", "-"]


def parse_modes(text: str) -> list[dict]:
    """[{"w", "h", "fps_lo", "fps_hi", "rate"}], rate being the exact string AVFoundation wants."""
    out = []
    for m in re.finditer(r"(\d+)x(\d+)@\[([\d.]+)\s+([\d.]+)\]fps", text):
        w, h, lo, hi = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
        out.append({"w": w, "h": h, "fps_lo": float(lo), "fps_hi": float(hi), "rate": hi})
    return out


def list_modes(name: str, run=subprocess.run) -> list[dict]:
    r = run(modes_cmd(name), capture_output=True, text=True, timeout=20)
    return parse_modes((r.stderr or "") + (r.stdout or ""))


def pick_rate(modes: list[dict], w: int, h: int, fps: float) -> str | None:
    """The exact rate string for this size and frame rate, or None if the camera has no such mode."""
    for m in modes:
        if (m["w"], m["h"]) == (w, h) and m["fps_lo"] - 0.01 <= fps <= m["fps_hi"] + 0.01:
            return m["rate"] if m["fps_lo"] == m["fps_hi"] else f"{fps:.6f}"
    return None


# -- which USB link and controller (system_profiler, read only, opens no camera) -------------------------


def usb_cmd() -> list[str]:
    return ["system_profiler", "-json", "SPUSBHostDataType", "SPUSBDataType", "SPCameraDataType"]


def _walk(node, bus=None):
    if isinstance(node, dict):
        if any(k in node for k in ("host_controller", "USBKeyHostController")) or str(node.get("_name", "")).lower().endswith("bus"):
            bus = node.get("_name") or bus
        yield node, bus
        for v in node.get("_items", []) or []:
            yield from _walk(v, bus)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v, bus)


def _speed(d: dict) -> str | None:
    for k, v in d.items():
        if "speed" in k.lower() and isinstance(v, str):
            s = v.lower().replace(" ", "_")
            if "plus" in s or "10_gb" in s or "20_gb" in s:
                return "super_speed_plus"
            if "super" in s or "5_gb" in s:
                return "super_speed"
            if "high" in s or "480" in s:
                return "high_speed"
            if "full" in s or "12_mb" in s:
                return "full_speed"
    return None


def _location(d: dict) -> int | None:
    for k, v in d.items():
        if "location" in k.lower():
            m = re.search(r"0x([0-9a-fA-F]+)", str(v))
            if m:
                return int(m.group(1), 16)
    return None


def usb_links(profile: dict, names: list[str]) -> dict:
    """For each camera name: USB speed, location id and bus, matched through SPCameraDataType's unique id
    (on UVC cameras it starts with the USB location id) or else by product name. Format is not guaranteed
    across macOS versions: anything not found is None, never guessed."""
    cams = profile.get("SPCameraDataType", []) or []
    usb = [(d, bus) for key in ("SPUSBHostDataType", "SPUSBDataType") for d, bus in _walk(profile.get(key, []))]
    out = {}
    for name in names:
        loc = None
        for c in cams:
            if (c.get("spcamera_unique-id") == name[3:]) if name.startswith("id:") else (c.get("_name") == name):
                uid = str(c.get("spcamera_unique-id", ""))
                m = re.match(r"0x([0-9a-fA-F]{8})", uid)
                loc = int(m.group(1), 16) if m else None
        hit = None
        for d, bus in usb:
            if loc is not None and _location(d) == loc:
                hit = (d, bus)
                break
        if hit is None:
            same = [(d, bus) for d, bus in usb if d.get("_name") == name]
            hit = same[0] if len(same) == 1 else None
        d, bus = hit if hit else ({}, None)
        out[name] = {"speed": _speed(d) if hit else None, "location": loc if loc is not None else _location(d) if hit else None,
                     "bus": bus, "matched": hit is not None}
    return out


def usb_profile(run=subprocess.run) -> dict:
    r = run(usb_cmd(), capture_output=True, text=True, timeout=60)
    try:
        return json.loads(r.stdout or "{}")
    except ValueError:
        return {}


def bandwidth(w: int, h: int, fps: float, pixel_format: str = "nv12") -> float:
    """MB/s on the wire for an uncompressed mode."""
    return w * h * BYTES_PER_PX.get(pixel_format, 2.0) * fps / 1e6


def bandwidth_verdict(streams: list[dict], links: dict) -> dict:
    """streams: [{"name", "w", "h", "fps", "pixel_format"}]. Do they fit their links, alone and together?"""
    rows, by_bus = [], {}
    for s in streams:
        mbps = bandwidth(s["w"], s["h"], s["fps"], s.get("pixel_format", "nv12"))
        ln = links.get(s["name"], {})
        lim = LINK.get(ln.get("speed") or "", None)
        rows.append({"name": s["name"], "MBps": round(mbps, 1), "link": lim["label"] if lim else "unknown",
                     "fits_alone": None if lim is None else mbps <= lim["per_camera_MBps"],
                     "max_fps_on_link": None if lim is None else round(lim["per_camera_MBps"] / (mbps / s["fps"]), 1)})
        if ln.get("bus"):
            by_bus.setdefault(ln["bus"], []).append((mbps, lim))
    shared = {b: {"MBps": round(sum(m for m, _ in v), 1), "cameras": len(v),
                  "fits": None if any(l is None for _, l in v) else sum(m for m, _ in v) <= min(l["shared_MBps"] for _, l in v)}
              for b, v in by_bus.items()}
    return {"streams": rows, "buses": shared}
