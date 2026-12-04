"""FAIRINO wire formats, standard library only.

Checked against vendor source at these commits (controller software V4.0.2):
  fairino-python-sdk ac543e9  linux/fairino/Robot.py
  fairino-cpp-sdk    24cb86b  libfairino/src/src/{Robot,ComClient,CNDE}
and the "Controller Communication Instruction Protocol V4.0.1" PDF.

Units on the wire are the vendor's: degrees, mm, seconds.
"""

from __future__ import annotations

import struct

PORT_XMLRPC, PORT_CNDE, PORT_UDP, PORT_TCP = 20003, 20005, 20007, 8080

# Command numbers: PDF sections 2.5, 2.32-2.35, 2.43-2.46, 5.1.37; SDK for 689/690.
CMD_STOP, CMD_SERVOJ, CMD_SERVO_START, CMD_SERVO_END = 102, 376, 689, 690
CMD_SERVOJ_REPLY = 1220


# ---- text command frames: TCP 8080 and UDP 20007 ---------------------------------

def pack(count: int, cmd: int, content: str) -> bytes:
    return f"/f/bIII{count & 0xFFFF}III{cmd}III{len(content)}III{content}III/b/f".encode()


def split(buf: bytes) -> tuple[list[bytes], bytes]:
    """Whole frames in `buf`, and the unfinished tail to keep."""
    out = []
    while True:
        a = buf.find(b"/f/b")
        if a < 0:
            return out, buf[-3:]
        b = buf.find(b"/b/f", a)
        if b < 0:
            return out, buf[a:]
        out.append(buf[a:b + 4])
        buf = buf[b + 4:]


def unpack(frame: bytes) -> tuple[int, int, str]:
    """-> count, command, content. Raises ValueError on anything malformed."""
    s = frame.decode()
    if not (s.startswith("/f/bIII") and s.endswith("III/b/f")):
        raise ValueError("bad frame")
    count, cmd, n, content = s[7:-7].split("III", 3)
    if int(n) != len(content):
        raise ValueError(f"length says {n}, got {len(content)}")
    return int(count), int(cmd), content


def servoj(q_deg, cmd_t: float, ident: int = 0, flat: bool = False) -> str:
    """One ServoJ point. acc, vel, filterT and gain are 'not yet open': sent as 0.

    The SDKs disagree on the shape. C++ and C# wrap joints and axes in braces; the
    Python SDK's single-point call and the PDF send a flat list. Both are offered;
    which ones a given firmware takes is untested here. Four decimals as in the
    Python SDK (C++ sends three; 0.001 deg at 8 ms is 0.125 deg/s of noise).
    """
    q = ",".join(f"{v:.4f}" for v in q_deg)
    ax = "0.0000,0.0000,0.0000,0.0000"
    if not flat:
        q, ax = "{" + q + "}", "{" + ax + "}"
    return f"ServoJ({q},{ax},0.0000,0.0000,{cmd_t:.4f},0.0000,0.0000,{ident})"


def parse_servoj(content: str) -> tuple[list[list[float]], float, int]:
    """-> points, cmdT, id. Takes either shape, and the 1-10 point braced form."""
    if not (content.startswith("ServoJ(") and content.endswith(")")):
        raise ValueError("not ServoJ")
    body = content[7:-1]
    v = [float(x) for x in body.replace("{", "").replace("}", "").split(",")]
    groups = body.count("{") - 1 if "{" in body else 1
    if len(v) != 6 * groups + 10:          # 4 axes + acc, vel, cmdT, filterT, gain, id
        raise ValueError(f"{len(v)} numbers for {groups} point(s)")
    return [v[6 * i:6 * i + 6] for i in range(groups)], v[-4], int(v[-1])


# ---- CNDE state frames: TCP 20005, little-endian ----------------------------------

OUT_CONFIG, OUT_START, OUT_STOP, OUT_DATA, MESSAGE = 1, 2, 3, 4, 6
HEAD, TAIL = b"\x5a\x5a", b"\xa5\xa5"

_FMT = {"UINT8": "B", "INT8": "b", "UINT16": "H", "INT16": "h", "UINT32": "I",
        "INT32": "i", "UINT64": "Q", "INT64": "q", "FLOAT": "f", "DOUBLE": "d"}

# Types from CNDE Table 1-1 (RobotCommunication/cnde_introduction). timestamp_us and
# servoj_time are in that table but absent from the Python and C++ SDKs.
FIELDS = {
    "timestamp_us": "UINT64", "servoj_time": "UINT64_5",
    "actual_joint_pos": "DOUBLE_6", "actual_joint_vel": "DOUBLE_6",
    "actual_joint_torque": "DOUBLE_6", "actual_joint_current": "DOUBLE_6",
    "joint_driver_torque": "DOUBLE_6", "actual_joint_temp": "DOUBLE_6",
    "target_joint_pos": "DOUBLE_6", "target_joint_vel": "DOUBLE_6",
    "last_servoJ_target": "DOUBLE_6", "servoJ_cmd_num": "INT32",
    "motion_queue_len": "INT32", "robot_mode": "UINT8", "robot_state": "UINT8",
    "rbt_enable_state": "INT32", "main_code": "INT32", "sub_code": "INT32",
    "emergency_stop": "UINT8", "collision_state": "UINT8",
    "safety_stop0_state": "UINT8", "safety_stop1_state": "UINT8",
    "speed_scaling_auto": "DOUBLE", "collision_level": "UINT8_6",
}


def field_struct(t: str) -> struct.Struct:
    base, _, n = t.partition("_")
    return struct.Struct(f"<{n or 1}{_FMT[base]}")


def cnde(kind: int, data: bytes = b"", count: int = 0) -> bytes:
    return HEAD + struct.pack("<BBH", count & 0xFF, kind, len(data)) + data + TAIL


def cnde_config(names, period_ms: int, count: int = 0) -> bytes:
    return cnde(OUT_CONFIG, struct.pack("<H", period_ms) + ",".join(names).encode(), count)


def cnde_split(buf: bytearray) -> list[tuple[int, int, bytes]]:
    """Take whole frames off the front of `buf` -> (kind, count, data).

    TCP is a byte stream: one recv may hold half a frame, or three. The vendor
    Python client assumes exactly one frame per recv and silently drops the rest.
    """
    out = []
    while True:
        i = buf.find(HEAD)
        if i < 0:
            del buf[:-1]
            return out
        del buf[:i]
        if len(buf) < 8:
            return out
        count, kind, n = struct.unpack_from("<BBH", buf, 2)
        if n > 4096 or kind > 8:
            del buf[:2]
            continue
        if len(buf) < n + 8:
            return out
        if bytes(buf[n + 6:n + 8]) != TAIL:
            del buf[:2]                     # false header inside data: resync
            continue
        out.append((kind, count, bytes(buf[6:n + 6])))
        del buf[:n + 8]


def cnde_decode(layout, data: bytes) -> dict:
    """layout: [(name, Struct)]. Scalars come back bare, arrays as tuples."""
    out, off = {}, 0
    for name, st in layout:
        v = st.unpack_from(data, off)
        out[name] = v[0] if len(v) == 1 else v
        off += st.size
    return out
