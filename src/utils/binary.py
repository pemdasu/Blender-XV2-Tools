from __future__ import annotations

import struct


def is_valid_offset(data: bytes, offset: int, size: int = 1) -> bool:
    return 0 <= offset <= len(data) - size


def u16(data: bytes, offset: int) -> int:
    return struct.unpack_from("<H", data, offset)[0]


def i16(data: bytes, offset: int) -> int:
    return struct.unpack_from("<h", data, offset)[0]


def u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def u64(data: bytes, offset: int) -> int:
    return struct.unpack_from("<Q", data, offset)[0]


def i32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<i", data, offset)[0]


def f32(data: bytes, offset: int) -> float:
    return struct.unpack_from("<f", data, offset)[0]


def read_fixed_cstring(data: bytes, offset: int, size: int, encoding: str) -> str:
    raw = data[offset : offset + size]
    return raw.split(b"\x00", 1)[0].decode(encoding, "ignore")


def pad_to(buffer: bytearray, alignment: int) -> None:
    buffer.extend(b"\x00" * (-len(buffer) % alignment))
