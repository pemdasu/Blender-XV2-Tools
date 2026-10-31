from __future__ import annotations

import os
import struct
from dataclasses import dataclass

from ...utils.binary import f32, i16, i32, u32
from ..consts import EMM_SIGNATURE


@dataclass
class EMMParameter:
    name: str
    type: int
    value: str


@dataclass
class EMMMaterial:
    name: str
    shader: str
    params: list[EMMParameter]
    i_66: int = 0xFFFF


@dataclass
class EMMFile:
    version: int
    header_size: int
    materials: list[EMMMaterial]
    extra_data: tuple[int, ...] | None = None


EMM_DEFAULT_VERSION = 0x92C0
EMM_DEFAULT_HEADER_SIZE = 32
EMM_EXTRA_DATA_COUNT = 17
EMM_PARAM_SIZE = 40
EMM_TYPE_FLOAT = 0
EMM_TYPE_BOOL = 1
EMM_TYPE_FLOAT2 = 65536


def _read_cstr(data: bytes, offset: int, length: int) -> str:
    raw = data[offset : offset + length]
    return raw.split(b"\x00", 1)[0].decode("ascii", "ignore")


def _parse_parameters(data: bytes, offset: int, count: int) -> list[EMMParameter]:
    params: list[EMMParameter] = []
    for _ in range(count):
        name = _read_cstr(data, offset + 0, 32)
        ptype = i32(data, offset + 32)
        if ptype in (EMM_TYPE_FLOAT, EMM_TYPE_FLOAT2):
            value = str(f32(data, offset + 36))
        elif ptype == EMM_TYPE_BOOL:
            ival = i32(data, offset + 36)
            value = "true" if ival == 1 else "false" if ival == 0 else str(ival)
        else:
            value = str(i32(data, offset + 36))
        params.append(EMMParameter(name=name, type=ptype, value=value))
        offset += EMM_PARAM_SIZE
    return params


def parse_emm(path: str) -> EMMFile:
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 16 or u32(data, 0) != EMM_SIGNATURE:
        raise ValueError("Invalid EMM signature")

    header_size = i16(data, 12)
    table_offset = u32(data, 12)
    count = u32(data, table_offset)

    materials: list[EMMMaterial] = []
    offset = table_offset + 4
    for _ in range(count):
        entry_rel = u32(data, offset)
        offset += 4
        if entry_rel == 0:
            raise ValueError(f"{os.path.basename(path)} has an empty material slot.")
        mat_off = entry_rel + header_size
        name = _read_cstr(data, mat_off + 0, 32)
        shader = _read_cstr(data, mat_off + 32, 32)
        param_count = i16(data, mat_off + 64)
        i_66 = int.from_bytes(data[mat_off + 66 : mat_off + 68], "little")
        params = _parse_parameters(data, mat_off + 68, param_count)
        materials.append(EMMMaterial(name=name, shader=shader, params=params, i_66=i_66))

    extra_offset = u32(data, 16) if header_size >= 32 else 0
    extra_data = None
    if extra_offset:
        extra_data = struct.unpack_from(f"<{EMM_EXTRA_DATA_COUNT}i", data, extra_offset)
    return EMMFile(
        version=i32(data, 8),
        header_size=header_size,
        materials=materials,
        extra_data=extra_data,
    )


def _pack_param_value(param: EMMParameter) -> bytes:
    if param.type in (EMM_TYPE_FLOAT, EMM_TYPE_FLOAT2):
        return struct.pack("<f", float(param.value))
    if param.type == EMM_TYPE_BOOL and param.value in ("true", "false"):
        return struct.pack("<i", 1 if param.value == "true" else 0)
    return struct.pack("<i", int(param.value))


def _pack_name(text: str, field: str) -> bytes:
    try:
        raw = text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"EMM {field} '{text}' must use only ASCII characters.") from exc
    if len(raw) > 31:
        raise ValueError(f"EMM {field} '{text}' is longer than 31 characters.")
    return raw.ljust(32, b"\x00")


def build_emm_bytes(emm: EMMFile) -> bytes:
    out = bytearray(b"#EMM\xfe\xff")
    out += struct.pack("<hiI", emm.header_size, emm.version, emm.header_size)
    out += bytes(emm.header_size - len(out))
    out += struct.pack("<I", len(emm.materials))
    table_start = len(out)
    out += bytes(4 * len(emm.materials))
    for index, material in enumerate(emm.materials):
        struct.pack_into("<I", out, table_start + 4 * index, len(out) - emm.header_size)
        out += _pack_name(material.name, "material name")
        out += _pack_name(material.shader, "shader name")
        out += struct.pack("<hH", len(material.params), material.i_66)
        if not material.params:
            # Game files keep one unused parameter slot after a material with no parameters.
            out += bytes(EMM_PARAM_SIZE)
        for param in material.params:
            out += _pack_name(param.name, "parameter name")
            out += struct.pack("<i", param.type)
            try:
                out += _pack_param_value(param)
            except ValueError as exc:
                raise ValueError(
                    f"EMM parameter {material.name}.{param.name} has value '{param.value}', "
                    f"which does not fit type {param.type}."
                ) from exc
    if emm.extra_data is not None:
        struct.pack_into("<I", out, 16, len(out))
        out += struct.pack(f"<{EMM_EXTRA_DATA_COUNT}i", *emm.extra_data)
    return bytes(out)


def locate_emm(path: str) -> str | None:
    base_dir = os.path.dirname(path)
    stem, _ext = os.path.splitext(os.path.basename(path))
    for cand in (os.path.join(base_dir, f"{stem}.emm"),):
        if os.path.isfile(cand):
            return cand
    return None


__all__ = [
    "EMM_DEFAULT_HEADER_SIZE",
    "EMM_DEFAULT_VERSION",
    "EMMFile",
    "EMMMaterial",
    "EMMParameter",
    "build_emm_bytes",
    "locate_emm",
    "parse_emm",
]
