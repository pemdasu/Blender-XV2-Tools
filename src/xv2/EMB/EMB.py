import contextlib
import hashlib
import os
import struct
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field

import bpy

from ...utils import read_cstring
from ...utils.binary import u32
from ...utils.blender_warnings import warn_on_error
from ..consts import (
    DDSD_CAPS,
    DDSD_HEIGHT,
    DDSD_LINEARSIZE,
    DDSD_PIXELFORMAT,
    DDSD_WIDTH,
    EMB_SIGNATURE,
)


def _set_colorspace(image: bpy.types.Image, name: str) -> None:
    with warn_on_error(
        f"Could not set image colorspace to {name}",
        AttributeError,
        RuntimeError,
        ValueError,
        TypeError,
    ):
        cs = image.colorspace_settings
        is_data = name in ("Non-Color", "Raw")
        cs.is_data = is_data
        for _ in range(3):
            cs.name = name
            if cs.name == name:
                break
            for alt in ("Linear", "Raw", "sRGB", "Non-Color"):
                cs.name = alt
        cs.is_data = is_data
        image.update()
        image.update_tag()


def _force_image_colorspace(image: bpy.types.Image, name: str) -> bpy.types.Image:
    _set_colorspace(image, name)
    try:
        if image.colorspace_settings.name == name:
            return image
    except (AttributeError, RuntimeError):
        pass
    # If that fails, copy the image datablock and set the colorspace on the copy.
    with warn_on_error(
        f"Could not copy image before setting colorspace to {name}",
        AttributeError,
        RuntimeError,
        ValueError,
    ):
        dup = image.copy()
        dup.name = f"{image.name}_cs"
        _set_colorspace(dup, name)
        return dup
    return image


@dataclass
class EMBEntry:
    index: int = 0
    name: str = ""
    data: bytes = b""


@dataclass
class EMBFile:
    entries: list[EMBEntry] = field(default_factory=list)
    path: str = ""


def default_entry_name(index: int) -> str:
    return f"DATA{index:03d}.dds"


def stem_and_chara_code(path: str) -> tuple[str, str]:
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem, stem.split("_")[0]


def dyt_emb_paths(base_path: str) -> list[str]:
    # base_path is the EMB path without its extension.
    return [f"{base_path}_dyt.emb", f"{base_path}.dyt.emb"]


def _source_token(path: str) -> str:
    if not path:
        return "nosrc"
    normalized = os.path.normcase(os.path.normpath(os.path.abspath(path)))
    digest = hashlib.sha1(normalized.encode("utf-8", "replace")).hexdigest()
    return digest[:10]


def emb_stem_from_path(emb_path: str) -> str:
    base = os.path.basename(emb_path or "")
    stem = os.path.splitext(base)[0]
    if stem.lower().endswith(".dyt"):
        stem = stem[:-4]
    if stem.lower().endswith("_dyt"):
        stem = stem[:-4]
    if stem.lower().endswith("_000"):
        stem = stem[:-4]
    return stem


def _image_matches_emb_entry(image: bpy.types.Image, source_token: str, entry_index: int) -> bool:
    props = image.xv2_image
    return props.source_token == source_token and props.entry_index == int(entry_index)


def _build_image_name(
    emb_path: str,
    image_base: str,
) -> str:
    source_name = emb_stem_from_path(emb_path)
    tex_name = os.path.splitext(os.path.basename(image_base))[0]
    source_prefix = f"{source_name}_"
    if source_name and tex_name.lower().startswith(source_prefix.lower()):
        return tex_name
    if source_name:
        return f"{source_name}_{tex_name}"
    return tex_name


def _free_image_name(base_name: str, source_token: str, entry_index: int | None = None) -> str:
    # With entry_index, an image already loaded from that EMB entry keeps its name.
    image_name = base_name
    suffix = 0
    token_short = (source_token or "dup")[:6]
    while (existing := bpy.data.images.get(image_name)) and not (
        entry_index is not None and _image_matches_emb_entry(existing, source_token, entry_index)
    ):
        suffix += 1
        if suffix == 1:
            image_name = f"{base_name}_{token_short}"
        else:
            image_name = f"{base_name}_{token_short}_{suffix}"
    return image_name


def read_emb(path: str) -> EMBFile | None:
    if not os.path.exists(path):
        return None

    with open(path, "rb") as f:
        raw = f.read()

    if len(raw) < 32:
        return None

    sig_pos = raw.find(struct.pack("<I", EMB_SIGNATURE))
    if sig_pos == -1 or sig_pos + 32 > len(raw):
        return None

    base = sig_pos
    view = memoryview(raw)[base:]

    emb = EMBFile()
    emb.path = path

    total_entries = u32(view, 12)
    contents_offset = u32(view, 24)
    file_name_table_offset = u32(view, 28)

    for i in range(total_entries):
        entry_offset = contents_offset + i * 8
        if entry_offset + 8 > len(view):
            break
        entry = EMBEntry()
        entry.index = i
        name_ptr = file_name_table_offset + 4 * i
        if file_name_table_offset != 0 and name_ptr + 4 <= len(view):
            entry.name = read_cstring(raw, base + u32(view, name_ptr))
        else:
            entry.name = default_entry_name(i)
        data_offset = u32(view, entry_offset) + entry_offset
        entry.data = view[data_offset : data_offset + u32(view, entry_offset + 4)].tobytes()
        emb.entries.append(entry)

    return emb


def load_emb_image(
    entry: EMBEntry,
    emb_path: str,
    base_override: str | None = None,
    warn: Callable[[str], None] | None = None,
) -> bpy.types.Image | None:
    def _warn(message: str) -> None:
        if warn:
            with contextlib.suppress(RuntimeError):
                warn(message)

    if not entry.data:
        return None

    emb_file = os.path.basename(emb_path)
    entry_label = entry.name or default_entry_name(entry.index)

    sig_index = entry.data.find(b"DDS ")
    if sig_index == -1:
        _warn(f"Texture '{entry_label}' in '{emb_file}' is not a DDS texture.")
        return None

    dds_data = entry.data[sig_index:]

    try:
        header_size = u32(dds_data, 4)
        if header_size != 124:
            _warn(
                f"Texture '{entry_label}' in '{emb_file}' has an invalid DDS header "
                "and was skipped."
            )
            return None
        fourcc = dds_data[84:88]
        # A zero FourCC is an uncompressed RGB(A) texture, like some modded eye textures.
        uncompressed = fourcc == b"\0\0\0\0"
        allowed = {b"DXT1", b"DXT3", b"DXT5", b"BC1 ", b"BC2 ", b"BC3 ", b"BC4 ", b"BC5 ", b"ATI2"}
        if not uncompressed and fourcc not in allowed:
            fourcc_text = fourcc.decode("ascii", errors="replace").strip() or repr(fourcc)
            _warn(
                f"Texture '{entry_label}' in '{emb_file}' uses unsupported DDS format "
                f"'{fourcc_text}'. "
                "Supported: DXT1, DXT3, DXT5, BC1-BC5, ATI2."
            )
            return None
        flags = u32(dds_data, 8)
        height = u32(dds_data, 12)
        width = u32(dds_data, 16)
        is_bc1 = fourcc.strip() in (b"DXT1", b"BC1")
        block_size = 8 if is_bc1 else 16
        linearsize = u32(dds_data, 20)
        need_patch = False
        new_flags = flags
        new_linearsize = linearsize
        if width and height and not uncompressed:
            calc_size = max(1, width // 4) * max(1, height // 4) * block_size
            if not (flags & DDSD_LINEARSIZE) or linearsize == 0:
                new_flags |= DDSD_LINEARSIZE
                new_linearsize = calc_size
                need_patch = True
            for req in (DDSD_CAPS, DDSD_HEIGHT, DDSD_WIDTH, DDSD_PIXELFORMAT):
                if not (new_flags & req):
                    new_flags |= req
                    need_patch = True
        if need_patch:
            mutable = bytearray(dds_data)
            struct.pack_into("<I", mutable, 8, new_flags)
            struct.pack_into("<I", mutable, 20, new_linearsize)
            dds_data = bytes(mutable)
    except (struct.error, TypeError, ValueError, IndexError):
        _warn(
            f"Texture '{entry_label}' in '{emb_file}' could not be parsed as DDS and was skipped."
        )
        return None

    image_base = base_override or (entry.name or f"EMB_{entry.index:03d}.dds")
    image_colorspace = "sRGB" if ".dyt" in image_base.lower() else "Non-Color"
    source_token = _source_token(emb_path)
    clean_name = _build_image_name(
        emb_path=emb_path,
        image_base=image_base,
    )

    for existing_img in bpy.data.images:
        if _image_matches_emb_entry(existing_img, source_token, entry.index):
            target_name = _free_image_name(clean_name, source_token, entry.index)
            if existing_img.name != target_name:
                with contextlib.suppress(RuntimeError, ValueError):
                    existing_img.name = target_name
            return _force_image_colorspace(existing_img, image_colorspace)

    image_name = _free_image_name(clean_name, source_token, entry.index)

    temp_path = None
    try:
        base_name = os.path.basename(base_override or entry_label)
        base_stem, base_ext = os.path.splitext(base_name)
        if not base_ext:
            base_ext = ".dds"
        # Use a unique temp file name. Otherwise Blender can reuse an old image datablock when two
        # EMBs have entries with the same name, like DATA000.
        temp_name = f"{source_token}_{entry.index:03d}_{base_stem}{base_ext}"
        temp_path = os.path.join(os.path.dirname(emb_path) or tempfile.gettempdir(), temp_name)
        with open(temp_path, "wb") as tmp:
            tmp.write(dds_data)

        image = bpy.data.images.load(temp_path, check_existing=False)

        image.name = image_name
        image.filepath = temp_path
        props = image.xv2_image
        props.emb_path = emb_path
        props.source_token = source_token
        props.entry_index = entry.index
        props.entry_name = entry.name
        image = _force_image_colorspace(image, image_colorspace)
        with contextlib.suppress(RuntimeError):
            image.pack()
    except (RuntimeError, OSError, ValueError, TypeError) as error:
        print("Failed to load EMB image:", entry.name, error)
        _warn(f"Texture '{entry_label}' in '{emb_file}' failed to load in Blender and was skipped.")
        image = None
    finally:
        with contextlib.suppress(OSError):
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    return image


def extract_dyt_lines(
    image: bpy.types.Image,
    base_name: str,
    block_index: int = 0,
    source_token: str = "",
    entry_index: int = 0,
) -> dict[str, bpy.types.Image]:
    results: dict[str, bpy.types.Image] = {}
    width, height = image.size
    if height <= 0 or width <= 0:
        return results

    line_height = max(1, height // 32)
    total_needed = line_height * 4
    if total_needed > height:
        line_height = height // 4

    src_pixels = list(image.pixels)
    row_stride = width * 4

    def slice_rows(src_start_row: int, rows: int) -> list[float]:
        buf: list[float] = [0.0] * (width * rows * 4)
        for r in range(rows):
            # Blender stores pixel rows from the bottom up, so flip the rows to read from the top.
            src_row = max(0, min(height - 1, height - 1 - (src_start_row + r)))
            src_off = src_row * row_stride
            dst_off = r * row_stride
            buf[dst_off : dst_off + row_stride] = src_pixels[src_off : src_off + row_stride]
        return buf

    labels = ["p", "r", "s", "d"]
    start_line = max(0, block_index) * 4
    # The DYT entry is part of the key, so another DYT Entry Index gets new lines.
    line_token = f"{source_token}:{entry_index}"

    for idx, label in enumerate(labels):
        start_row = (start_line + idx) * line_height
        if start_row >= height:
            break
        buf = slice_rows(start_row, line_height)
        new_name = f"{base_name}_{block_index}_{label}"
        existing = bpy.data.images.get(new_name)
        if existing:
            valid_size = existing.size[0] == width and existing.size[1] == line_height
            has_pixels = bool(existing.has_data) and len(existing.pixels) >= width * line_height * 4
            same_source = existing.xv2_image.source_token == line_token
            if valid_size and has_pixels and same_source:
                results[label] = existing
                continue
        new_img = bpy.data.images.new(
            _free_image_name(new_name, source_token),
            width=width,
            height=line_height,
            alpha=True,
            float_buffer=True,
        )
        new_img.pixels = buf
        new_img.xv2_image.source_token = line_token
        new_img.pack()
        new_img = _force_image_colorspace(new_img, "sRGB")
        results[label] = new_img

    return results


def locate_emb_files(path: str) -> tuple[EMBFile | None, EMBFile | None]:
    folder = os.path.dirname(path)
    stem, char_code = stem_and_chara_code(path)

    base_paths = [os.path.join(folder, name) for name in (stem, char_code, f"{char_code}_000")]
    main_paths = [f"{base_path}.emb" for base_path in base_paths]
    dyt_paths = [path for base_path in base_paths for path in dyt_emb_paths(base_path)]
    main_emb = next(filter(None, map(read_emb, main_paths)), None)
    dyt_emb = next(filter(None, map(read_emb, dyt_paths)), None)
    return main_emb, dyt_emb
