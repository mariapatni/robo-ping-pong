"""Manual exposure for the Global Shutter Camera over UVC (macOS's camera
APIs can't set it). Control requests go to endpoint 0 through libusb without
claiming the interface macOS's UVC driver holds.

    .venv/bin/python -m hw.uvc_exposure                 # print mode, range and current exposure
    .venv/bin/python -m hw.uvc_exposure --us 400        # manual, 400 microseconds
    .venv/bin/python -m hw.uvc_exposure --auto          # back to auto-exposure

Needs pyusb and Homebrew's libusb.

The units: UVC says exposure_time_absolute counts 100 us, and this camera
reports its range that way (1-10000, auto running near 156). But in manual
mode it behaves as roughly 10 us a step: at 30 fps brightness stops rising
between raw 1000 and 3000 (the 33 ms frame), at 120 fps by raw 1000 (8.3 ms).
So values here are the camera's raw ones; "~us" is that estimate, x10.
Gain (the processing unit's) runs 0-190, 128 by default; auto-exposure adds
gain of its own beyond it, so manual frames look darker at the same exposure.
"""

from __future__ import annotations

import argparse
import array
import struct

VENDOR, PRODUCT = 0x32E4, 0x5234
LIBUSB = "/opt/homebrew/lib/libusb-1.0.dylib"
SET_CUR, GET_CUR, GET_MIN, GET_MAX, GET_RES, GET_DEF = 0x01, 0x81, 0x82, 0x83, 0x84, 0x87
AE_MODE, EXPOSURE_ABS = 0x02, 0x04  # camera terminal control selectors
PU_GAIN = 0x04  # processing unit control selector
AE_MANUAL, AE_APERTURE_PRIORITY = 0x01, 0x08


class UVCCamera:
    def __init__(self, vendor: int = VENDOR, product: int = PRODUCT):
        import usb.backend.libusb1 as lb
        import usb.core

        self.be = lb.get_backend(find_library=lambda _: LIBUSB)
        self.dev = usb.core.find(idVendor=vendor, idProduct=product, backend=self.be)
        if self.dev is None:
            raise RuntimeError("Global Shutter Camera not found on USB")
        cfg = self.dev.get_active_configuration()
        vc = [i for i in cfg if i.bInterfaceClass == 14 and i.bInterfaceSubClass == 1][0]
        self.intf = vc.bInterfaceNumber
        ex, k, self.terminal, self.processing = bytes(vc.extra_descriptors), 0, None, None
        while k < len(ex):
            if ex[k + 1] == 0x24 and ex[k + 2] == 2 and (ex[k + 4] | ex[k + 5] << 8) == 0x0201:
                self.terminal = ex[k + 3]
            if ex[k + 1] == 0x24 and ex[k + 2] == 5:
                self.processing = ex[k + 3]
            k += ex[k]
        self.dev._ctx.managed_open()
        self.handle = self.dev._ctx.handle

    def _xfer(self, req, sel, data_or_size, unit=None):
        index = (self.terminal if unit is None else unit) << 8 | self.intf
        if isinstance(data_or_size, int):  # a GET
            buf = array.array("B", bytes(data_or_size))
            n = self.be.ctrl_transfer(self.handle, 0xA1, req, sel << 8, index, buf, 1000)
            return bytes(buf[:n])
        buf = array.array("B", data_or_size)
        return self.be.ctrl_transfer(self.handle, 0x21, req, sel << 8, index, buf, 1000)

    def exposure(self, req=GET_CUR) -> int:
        """exposure_time_absolute, in 100 us units."""
        return struct.unpack("<I", self._xfer(req, EXPOSURE_ABS, 4))[0]

    def ae_mode(self) -> int:
        return self._xfer(GET_CUR, AE_MODE, 1)[0]

    def set_manual(self, units: int) -> int:
        """Manual exposure, `units` x 100 us; returns what the camera reports back."""
        self._xfer(SET_CUR, AE_MODE, bytes([AE_MANUAL]))
        self._xfer(SET_CUR, EXPOSURE_ABS, struct.pack("<I", int(units)))
        return self.exposure()

    def set_auto(self) -> None:
        self._xfer(SET_CUR, AE_MODE, bytes([AE_APERTURE_PRIORITY]))

    def gain(self, req=GET_CUR) -> int:
        return struct.unpack("<h", self._xfer(req, PU_GAIN, 2, self.processing))[0]

    def set_gain(self, value: int) -> int:
        self._xfer(SET_CUR, PU_GAIN, struct.pack("<h", int(value)), self.processing)
        return self.gain()

    def ranges(self) -> dict:
        return {"exposure": [self.exposure(GET_MIN), self.exposure(GET_MAX)],
                "gain": [self.gain(GET_MIN), self.gain(GET_MAX)], "gain_default": self.gain(GET_DEF)}

    def describe(self) -> str:
        r = {n: self.exposure(q) for n, q in (("min", GET_MIN), ("max", GET_MAX), ("res", GET_RES),
                                                ("default", GET_DEF), ("current", GET_CUR))}
        modes = self._xfer(GET_RES, AE_MODE, 1)[0]
        return (f"AE mode {self.ae_mode():#04x} (allowed bitmap {modes:#04x}); exposure x100 us: "
                + ", ".join(f"{k} {v} ({v * 100} us)" for k, v in r.items()))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--us", type=float, help="manual exposure, microseconds (rounded to 100 us)")
    g.add_argument("--auto", action="store_true")
    a = p.parse_args(argv)
    cam = UVCCamera()
    if a.us is not None:
        got = cam.set_manual(max(1, round(a.us / 100)))
        print(f"manual exposure: camera reports {got} x 100 us = {got * 100} us")
    elif a.auto:
        cam.set_auto()
        print("auto-exposure on")
    print(cam.describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
