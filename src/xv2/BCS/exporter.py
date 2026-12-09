import struct
from types import SimpleNamespace

from .BCS import (
    BODY_TABLE_FIELD,
    PART_FIELDS,
    PART_SET_TABLE_FIELD,
    PART_SIZES,
    PHYSICS_FIELDS,
    SKELETON_BONE_FIELDS,
    SKELETON_TABLE_FIELDS,
    XV1_SKELETON1,
    ColliderShape,
    PartType,
    Version,
    read_bcs_bytes,
)


def patch_bcs(data: bytes, props) -> bytes:
    bcs = read_bcs_bytes(data)
    patch = _Patch(data)
    _write_part_sets(patch, bcs, props)
    _write_bodies(patch, bcs, props)
    _write_skeletons(patch, bcs, props)
    return bytes(patch.data)


def _write_part_sets(patch, bcs, props) -> None:
    file_sets = {part_set.id: part_set for part_set in bcs.part_sets}
    pointers = {}
    for item in props.part_sets:
        file_set = file_sets.get(item.set_id)
        if file_set is None:
            pointer = patch.append(struct.pack("<20xii4x", 10, 32) + bytes(40))
            file_parts = {}
        else:
            pointer = file_set.record
            file_parts = file_set.parts
        table = pointer + patch.i32(pointer + 24)
        slots = {PartType(slot.part_type): slot for slot in item.parts}
        for part_type in PartType:
            slot, part = slots.get(part_type), file_parts.get(part_type)
            entry = table + part_type * 4
            if slot is None:
                patch.put("<i", entry, 0)
            elif part is None:
                if slot.physics_parts:
                    raise ValueError("A new part cannot have physics parts")
                record = patch.append(bytes(PART_SIZES[bcs.version]))
                empty = {
                    name: "" if kind in ("string", "code") else 0
                    for name, (kind, _) in PART_FIELDS.items()
                }
                patch.fields(SimpleNamespace(record=record, **empty), slot, PART_FIELDS)
                patch.put("<i", entry, record - pointer)
            else:
                patch.fields(part, slot, PART_FIELDS)
                count, edited_count = len(part.physics_parts), len(slot.physics_parts)
                if count != edited_count:
                    raise ValueError(
                        f"The BCS file has {count} physics parts, the scene has {edited_count}. "
                        "Reload the BCS"
                    )
                for physics, physics_slot in zip(
                    part.physics_parts, slot.physics_parts, strict=True
                ):
                    patch.fields(physics, physics_slot, PHYSICS_FIELDS)
        pointers[item.set_id] = pointer
    patch.table(12, PART_SET_TABLE_FIELD[bcs.version], pointers)


def _write_bodies(patch, bcs, props) -> None:
    file_bodies = {body.id: body for body in bcs.bodies}
    pointers = {}
    for item in props.bodies:
        body = file_bodies.get(item.body_id)
        pointer = body.record if body else patch.append(bytes(8))
        old_scales = body.bone_scales if body else []
        entries = item.bone_scales
        if len(old_scales) == len(entries):
            for bone_scale, entry in zip(old_scales, entries, strict=True):
                _write_bone_scale(patch, bone_scale.record, entry, bone_scale.bone_name)
        else:
            start = patch.append(bytes(16 * len(entries))) if entries else pointer
            for index, entry in enumerate(entries):
                _write_bone_scale(patch, start + index * 16, entry, "")
            patch.put("<hi", pointer + 2, len(entries), start - pointer)
        pointers[item.body_id] = pointer
    patch.table(16, BODY_TABLE_FIELD[bcs.version], pointers)


def _write_bone_scale(patch, record: int, entry, old_name: str) -> None:
    patch.put("<3f", record, *entry.scale)
    patch.string(record, 12, entry.bone_name, old_name)


def _write_skeletons(patch, bcs, props) -> None:
    for name, table_field in SKELETON_TABLE_FIELDS.items():
        old, items = getattr(bcs, name), getattr(props, name)
        if len(old) == len(items):
            for collider, item in zip(old, items, strict=True):
                _write_collider(patch, bcs.version, collider.record, item, collider.bone_name)
            continue
        if bcs.version == Version.XV1:
            if name != "skeleton1":
                raise ValueError("XV1 BCS files have no SkeletonData2")
            pointer, relative_to = XV1_SKELETON1, 32
        else:
            table = patch.i32(table_field)
            pointer = patch.i32(table) if table else 0
            if not pointer:
                pointer = patch.append(bytes(8))
                patch.put("<i", table_field, patch.append(struct.pack("<i", pointer)))
            relative_to = pointer
        start = patch.append(bytes(52 * len(items))) if items else relative_to
        for index, item in enumerate(items):
            _write_collider(patch, bcs.version, start + index * 52, item, "")
        patch.put("<hi", pointer + 2, len(items), start - relative_to)


def _write_collider(patch, version, record: int, item, old_name: str) -> None:
    name_field, floats = SKELETON_BONE_FIELDS[version]
    patch.put("<i", record, item.collision_filter)
    patch.put("<h", record + 4, ColliderShape[item.shape.title()])
    patch.put("<9f", record + floats, *item.offset, *item.rotation, *item.size)
    patch.string(record, name_field, item.bone_name, old_name)


class _Patch:
    def __init__(self, data: bytes):
        self.data = bytearray(data)
        self.strings: dict[str, int] = {}

    def i32(self, offset: int) -> int:
        return struct.unpack_from("<i", self.data, offset)[0]

    def put(self, fmt: str, offset: int, *values) -> None:
        struct.pack_into(fmt, self.data, offset, *values)

    def append(self, record: bytes) -> int:
        self.data += bytes(-len(self.data) % 4)
        offset = len(self.data)
        self.data += record
        return offset

    def table(self, count_field: int, table_field: int, pointers: dict[int, int]) -> None:
        count = struct.unpack_from("<H", self.data, count_field)[0]
        table = self.i32(table_field)
        new_count = max(count, max(pointers, default=-1) + 1)
        if new_count > count:
            table = self.append(bytes(4 * new_count))
            self.put("<H", count_field, new_count)
            self.put("<i", table_field, table)
        for index in range(new_count):
            self.put("<i", table + index * 4, pointers.get(index, 0))

    def fields(self, record, item, fields: dict[str, tuple[str, int]]) -> None:
        for name, (kind, field_offset) in fields.items():
            value, old = getattr(item, name), getattr(record, name)
            if kind == "string":
                self.string(record.record, field_offset, value, old)
            elif kind == "code":
                self.code(record.record + field_offset, value, old)
            else:
                self.put(
                    kind,
                    record.record + field_offset,
                    value & 0xFFFFFFFF if kind == "<I" else value,
                )

    def code(self, offset: int, text: str, old: str) -> None:
        if text == old:
            return
        encoded = text.encode("ascii")
        if len(encoded) > 4:
            raise ValueError(f"Character code {text!r} is longer than 4 letters")
        self.data[offset : offset + 4] = encoded.ljust(4, b"\0")

    def string(self, base: int, field: int, text: str, old: str) -> None:
        if text == old:
            return
        if not text:
            self.put("<i", base + field, 0)
            return
        if text not in self.strings:
            self.strings[text] = len(self.data)
            self.data += text.encode("ascii") + b"\0"
        self.put("<i", base + field, self.strings[text] - base)
