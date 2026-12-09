from __future__ import annotations

import struct
import tempfile
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

# The game searches these archives in this order and uses the first match.
CPK_ORDER = (
    "data_d4_5_xv1.cpk",
    "data_d6_dlc.cpk",
    "data_d0_stv.cpk",
    "data2.cpk",
    "data1.cpk",
    "data0.cpk",
    "data.cpk",
)

_STORAGE_MASK = 0xF0
_STORAGE_ZERO = 0x10
_STORAGE_CONSTANT = 0x30
_STORAGE_PER_ROW = 0x50
_TYPE_MASK = 0x0F
_NUMBER_FORMATS = {0: ">B", 1: ">b", 2: ">H", 3: ">h", 4: ">I", 5: ">i", 6: ">Q", 7: ">q", 8: ">f"}
_STRING = 0xA
_DATA = 0xB
_NO_OFFSET = 0xFFFFFFFFFFFFFFFF
_CRILAYLA_PREFIX_SIZE = 0x100
_LENGTH_BITS = (2, 3, 5, 8)


class CpkArchive:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            header = _read_utf(_read_packet(f, b"CPK "))[0]
            toc_offset = header.get("TocOffset", _NO_OFFSET)
            if toc_offset == _NO_OFFSET:
                raise ValueError(f"{self.path.name} has no TOC table")
            content_offset = header.get("ContentOffset", toc_offset)
            # File offsets in the TOC count from the TOC or the content, whichever comes first.
            base = min(toc_offset, content_offset)
            f.seek(toc_offset)
            rows = _read_utf(_read_packet(f, b"TOC "))

        # File offset, stored size, size after decompression and path with its original case, by
        # lower case path.
        self.entries: dict[str, tuple[int, int, int, str]] = {}
        for row in rows:
            name = "/".join(part for part in (row.get("DirName"), row["FileName"]) if part)
            size = row["FileSize"]
            entry = (row["FileOffset"] + base, size, row.get("ExtractSize", size), name)
            self.entries[game_key(name)] = entry

    def read(self, name: str) -> bytes:
        offset, size, _extract_size, _name = self.entries[game_key(name)]
        with open(self.path, "rb") as f:
            f.seek(offset)
            data = f.read(size)
        if data[:8] == b"CRILAYLA":
            return decompress_crilayla(data)
        return data


_temp_dir = Path(tempfile.gettempdir())


# The add-on preference sets this. "" means the system temp folder.
def set_temp_dir(path: str):
    global _temp_dir
    _temp_dir = Path(path) if path else Path(tempfile.gettempdir())


def temp_dir() -> Path:
    return _temp_dir


# Loose files are copied too, because the EMB importer writes textures next to the EMB.
# "" means not found.
def extract_game_file(cpk_dir: str | Path, name: str, cpk_only: bool) -> str:
    path = (cpk_copies_dir() if cpk_only else game_copies_dir()) / name
    try:
        source, archive = _find_source(cpk_dir, name, cpk_only)
    except FileNotFoundError:
        return ""
    # A copy newer than its source is still good, so skip the slow CPK read.
    if not path.is_file() or path.stat().st_mtime_ns <= source.stat().st_mtime_ns:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive.read(name) if archive else source.read_bytes())
    return str(path)


# Like the game, a loose file in the game folder wins over the CPK files.
def _find_source(cpk_dir: str | Path, name: str, cpk_only: bool) -> tuple[Path, CpkArchive | None]:
    loose = Path(cpk_dir).parent / name
    if not cpk_only and loose.is_file():
        return loose, None
    key = game_key(name)
    for path, archive in _archives(cpk_dir):
        if key in archive.entries:
            return path, archive
    raise FileNotFoundError(f"{name} is not in the CPK files in {cpk_dir}")


# "" means the game has no such file.
def extract_with_siblings(cpk_dir: str | Path, name: str, cpk_only: bool) -> str:
    try:
        names = list_game_files(cpk_dir)
    except FileNotFoundError:
        return ""
    key = game_key(name)
    folder, _, file_name = key.rpartition("/")
    prefix = f"{folder}/{file_name.split('.')[0]}."
    for sibling in names[bisect_left(names, prefix) :]:
        if not sibling.startswith(prefix):
            break
        if sibling != key:
            extract_game_file(cpk_dir, sibling, cpk_only)
    return extract_game_file(cpk_dir, key, cpk_only)


def list_game_files(cpk_dir: str | Path) -> list[str]:
    return _sorted_names(tuple(archive for _path, archive in _archives(cpk_dir)))


# The archive objects stay the same until a CPK file changes, so the list is kept until then.
@lru_cache(maxsize=1)
def _sorted_names(archives: tuple[CpkArchive, ...]) -> list[str]:
    return sorted({name for archive in archives for name in archive.entries})


def game_copies_dir() -> Path:
    return _temp_dir / "xv2_game_files"


# Files imported from the CPK browser, and the files they need, skip loose game files.
def cpk_copies_dir() -> Path:
    return _temp_dir / "xv2_cpk_files"


def is_cpk_copy(path: str | Path) -> bool:
    return Path(path).resolve().is_relative_to(cpk_copies_dir().resolve())


def game_files(cpk_dir: str | Path) -> dict[str, tuple[str, int]]:
    files = {}
    # Later updates win, so go from the last CPK in game order to the first.
    for _path, archive in reversed(_archives(cpk_dir)):
        files.update(
            (key, (name, extract_size))
            for key, (_offset, _size, extract_size, name) in archive.entries.items()
        )
    return files


def cpk_paths(cpk_dir: str | Path) -> list[Path]:
    paths = [path for cpk_name in CPK_ORDER if (path := Path(cpk_dir) / cpk_name).is_file()]
    if not paths:
        raise FileNotFoundError(f"No XV2 CPK files in '{cpk_dir}'. Set the game CPK folder.")
    return paths


def _archives(cpk_dir: str | Path) -> list[tuple[Path, CpkArchive]]:
    return [(path, _open_archive(path, path.stat().st_mtime_ns)) for path in cpk_paths(cpk_dir)]


# A TOC takes up to a second to read, so keep each one until its file changes.
@lru_cache(maxsize=len(CPK_ORDER))
def _open_archive(path: Path, _mtime: int) -> CpkArchive:
    return CpkArchive(path)


def game_key(name: str) -> str:
    return name.replace("\\", "/").lower()


def _read_packet(f, magic: bytes) -> bytes:
    if f.read(4) != magic:
        raise ValueError(f"Expected {magic!r} table at offset {f.tell() - 4}")
    _unknown, size = struct.unpack("<iq", f.read(12))
    packet = f.read(size)
    if packet[:4] != b"@UTF":
        packet = _decrypt_utf(packet)
    return packet


# The key low byte only depends on the one before it, so the key repeats every 64 bytes and one
# big integer XOR decrypts the whole table.
def _decrypt_utf(packet: bytes) -> bytes:
    size = len(packet)
    keys = (_UTF_KEY_CYCLE * (size // len(_UTF_KEY_CYCLE) + 1))[:size]
    data = int.from_bytes(packet, "little") ^ int.from_bytes(keys, "little")
    return data.to_bytes(size, "little")


def _utf_key_cycle() -> bytes:
    keys = bytearray([0x5F])
    while (next_key := keys[-1] * 0x15 & 0xFF) != keys[0]:
        keys.append(next_key)
    return bytes(keys)


_UTF_KEY_CYCLE = _utf_key_cycle()


def _read_utf(packet: bytes) -> list[dict]:
    if packet[:4] != b"@UTF":
        raise ValueError("Bad @UTF table")
    rows_offset, strings_offset, data_offset = (
        value + 8 for value in struct.unpack_from(">III", packet, 8)
    )
    column_count, row_length, row_count = struct.unpack_from(">HHI", packet, 24)

    def string(offset: int) -> str:
        start = strings_offset + offset
        return packet[start : packet.index(b"\0", start)].decode("utf-8")

    def value(flags: int, offset: int) -> tuple[object, int]:
        kind = flags & _TYPE_MASK
        if kind in _NUMBER_FORMATS:
            fmt = _NUMBER_FORMATS[kind]
            return struct.unpack_from(fmt, packet, offset)[0], struct.calcsize(fmt)
        if kind == _STRING:
            return string(struct.unpack_from(">I", packet, offset)[0]), 4
        if kind == _DATA:
            start, size = struct.unpack_from(">II", packet, offset)
            return packet[data_offset + start : data_offset + start + size], 8
        raise ValueError(f"Unknown @UTF column type {kind:#x}")

    columns = []
    offset = 32
    for _ in range(column_count):
        flags = packet[offset]
        name = string(struct.unpack_from(">I", packet, offset + 1)[0])
        offset += 5
        constant = None
        if flags & _STORAGE_MASK == _STORAGE_CONSTANT:
            constant, size = value(flags, offset)
            offset += size
        columns.append((name, flags, constant))

    rows = []
    for row_index in range(row_count):
        offset = rows_offset + row_index * row_length
        row = {}
        for name, flags, constant in columns:
            storage = flags & _STORAGE_MASK
            if storage == _STORAGE_PER_ROW:
                row[name], size = value(flags, offset)
                offset += size
            elif storage == _STORAGE_CONSTANT:
                row[name] = constant
            elif storage == _STORAGE_ZERO:
                row[name] = 0
        rows.append(row)
    return rows


def decompress_crilayla(data: bytes) -> bytes:
    size, prefix_offset = struct.unpack_from("<II", data, 8)
    result = bytearray(size + _CRILAYLA_PREFIX_SIZE)
    prefix_start = prefix_offset + 0x10
    result[:_CRILAYLA_PREFIX_SIZE] = data[prefix_start : prefix_start + _CRILAYLA_PREFIX_SIZE]

    # The packed stream and the output both run from the end toward the start.
    read_offset = len(data) - _CRILAYLA_PREFIX_SIZE - 1
    bit_pool = 0
    bits_left = 0

    def bits(count: int) -> int:
        nonlocal read_offset, bit_pool, bits_left
        out = 0
        while count:
            if bits_left == 0:
                bit_pool = data[read_offset]
                bits_left = 8
                read_offset -= 1
            take = min(bits_left, count)
            out = (out << take) | ((bit_pool >> (bits_left - take)) & ((1 << take) - 1))
            bits_left -= take
            count -= take
        return out

    write = _CRILAYLA_PREFIX_SIZE + size - 1
    end = _CRILAYLA_PREFIX_SIZE - 1
    while write > end:
        if not bits(1):
            result[write] = bits(8)
            write -= 1
            continue
        source = write + bits(13) + 3
        length = 3
        for width in _LENGTH_BITS:
            level = bits(width)
            length += level
            if level != (1 << width) - 1:
                break
        else:
            level = 255
            while level == 255:
                level = bits(8)
                length += level
        for _ in range(length):
            result[write] = result[source]
            write -= 1
            source -= 1
    return bytes(result)
