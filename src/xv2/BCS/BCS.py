from __future__ import annotations

import enum
import posixpath
import struct
from dataclasses import dataclass, field
from pathlib import Path

from ...utils import read_cstring
from ...utils.binary import f32, i16, i32, u16


class Version(enum.IntEnum):
    XV1 = 1
    XV2 = 0


class PartType(enum.IntEnum):
    FaceBase = 0
    FaceForehead = 1
    FaceEye = 2
    FaceNose = 3
    FaceEar = 4
    Hair = 5
    Bust = 6
    Pants = 7
    Rist = 8
    Boots = 9


class PartFlags(enum.IntFlag):
    DytFromParent = 0x1
    DytFromTextureEmb = 0x2
    DytRampsFromTextureEmb = 0x4
    GreenScouterOverlay = 0x8
    RedScouterOverlay = 0x10
    BlueScouterOverlay = 0x20
    PurpleScouterOverlay = 0x40
    Unk8 = 0x80
    Unk9 = 0x100
    OrangeScouterOverlay = 0x200


@dataclass
class PhysicsPart:
    record: int
    texture: int
    flags: int
    chara_code: str
    emd_path: str
    emm_path: str
    emb_path: str
    ean_path: str
    bone_to_attach: str
    scd_path: str


@dataclass
class Part:
    record: int
    part_type: PartType
    model: int
    model2: int
    texture: int
    flags: int
    hide_flags: int
    eye_move_x: float
    eye_move_y: float
    chara_code: str
    emd_path: str
    emm_path: str
    emb_path: str
    physics_parts: list[PhysicsPart] = field(default_factory=list)


@dataclass
class PartSet:
    id: int
    record: int
    parts: dict[PartType, Part] = field(default_factory=dict)


class ColliderShape(enum.IntEnum):
    Box = 0
    Sphere = 1
    Cylinder = 2
    Capsule = 3


@dataclass
class BoneScale:
    record: int
    bone_name: str
    scale: tuple[float, float, float]


@dataclass
class Body:
    id: int
    record: int
    bone_scales: list[BoneScale] = field(default_factory=list)


@dataclass
class Collider:
    record: int
    bone_name: str
    collision_filter: int
    shape: int
    offset: tuple[float, float, float]
    rotation: tuple[float, float, float]
    size: tuple[float, float, float]


@dataclass
class BCSFile:
    version: Version = Version.XV2
    part_sets: list[PartSet] = field(default_factory=list)
    bodies: list[Body] = field(default_factory=list)
    skeleton1: list[Collider] = field(default_factory=list)
    skeleton2: list[Collider] = field(default_factory=list)


PART_FIELDS = {
    "model": ("<h", 0),
    "model2": ("<h", 2),
    "texture": ("<h", 4),
    "flags": ("<I", 24),
    "hide_flags": ("<i", 28),
    "eye_move_x": ("<f", 36),
    "eye_move_y": ("<f", 40),
    "chara_code": ("code", 52),
    "emd_path": ("string", 56),
    "emm_path": ("string", 60),
    "emb_path": ("string", 64),
}
PHYSICS_FIELDS = {
    "texture": ("<h", 4),
    "flags": ("<I", 24),
    "chara_code": ("code", 36),
    "emd_path": ("string", 40),
    "emm_path": ("string", 44),
    "emb_path": ("string", 48),
    "ean_path": ("string", 52),
    "bone_to_attach": ("string", 56),
    "scd_path": ("string", 60),
}

SKELETONS = (1, 2)
PART_SET_TABLE_FIELD = {Version.XV1: 20, Version.XV2: 24}
BODY_TABLE_FIELD = {Version.XV1: 28, Version.XV2: 32}
SKELETON_TABLE_FIELDS = {"skeleton1": 40, "skeleton2": 36}
# XV1 files hold the SkeletonData1 record in the header, and no SkeletonData2.
XV1_SKELETON1 = 64
PART_SIZES = {Version.XV1: 80, Version.XV2: 88}
SKELETON_BONE_FIELDS = {Version.XV1: (12, 16), Version.XV2: (48, 12)}


def eye_move_scale(part: Part) -> tuple[float, float]:
    x = part.eye_move_x * 1.25 if part.eye_move_x > 0 else 1.0
    y = part.eye_move_y / 0.7 if part.eye_move_y > 0 else 1.0
    return x, y


PART_FILE_NAMES = {
    PartType.FaceBase: "Face_base",
    PartType.FaceForehead: "Face_forehead",
    PartType.FaceEye: "Face_eye",
    PartType.FaceNose: "Face_nose",
    PartType.FaceEar: "Face_ear",
    PartType.Hair: "Hair",
    PartType.Bust: "Bust",
    PartType.Pants: "Pants",
    PartType.Rist: "Rist",
    PartType.Boots: "Boots",
}


def part_files(part: Part) -> dict[str, str]:
    if not part.emd_path and part.model < 0:
        return {}
    name = f"{part.chara_code}_{{:03d}}_{PART_FILE_NAMES[part.part_type]}"
    emd = part.emd_path or name.format(part.model)
    emb = part.emb_path or name.format(part.model2)
    use_emb_dyt = part.flags & PartFlags.DytFromTextureEmb or not part.emd_path
    names = {
        ".emd": emd,
        ".emm": part.emm_path or name.format(part.model),
        ".emb": emb,
        ".dyt.emb": emb if use_emb_dyt else emd,
    }
    return {ext: chara_file(part.chara_code, name, ext) for ext, name in names.items()}


def physics_files(physics: PhysicsPart, parent: Part) -> dict[str, str]:
    emd = physics.emd_path
    use_emb_dyt = physics.flags & PartFlags.DytFromTextureEmb and physics.emb_path
    names = {
        ".emd": emd,
        ".esk": emd,
        ".emm": physics.emm_path or emd,
        ".emb": physics.emb_path or emd,
        ".dyt.emb": physics.emb_path if use_emb_dyt else emd,
        ".scd": physics.scd_path,
        ".ean": physics.ean_path,
    }
    files = {ext: chara_file(physics.chara_code, name, ext) for ext, name in names.items() if name}
    if physics.flags & PartFlags.DytFromParent and (parent_files := part_files(parent)):
        files[".dyt.emb"] = parent_files[".dyt.emb"]
    return files


def main_esk(chara_code: str) -> str:
    return chara_file(chara_code, f"{chara_code}_000", ".esk")


def chara_file(chara_code: str, name: str, ext: str) -> str:
    return posixpath.normpath(f"data/chara/{chara_code}/{name}{ext}")


def read_bcs(path: str | Path) -> BCSFile:
    return read_bcs_bytes(Path(path).read_bytes())


def read_bcs_bytes(data: bytes) -> BCSFile:
    return _BCSParser(data).parse()


class _BCSParser:
    def __init__(self, data: bytes):
        self.data = data

    def _read_version(self) -> Version:
        version_flag = i16(self.data, 6)
        if version_flag == 72:
            return Version.XV1
        if version_flag in (0, 76):
            return Version.XV2
        raise ValueError(f"Unknown BCS version flag: {version_flag}")

    def parse(self) -> BCSFile:
        version = self._read_version()
        bcs = BCSFile(
            version=version,
            part_sets=self._parse_part_sets(i32(self.data, PART_SET_TABLE_FIELD[version])),
        )
        body_table = i32(self.data, BODY_TABLE_FIELD[version])
        bcs.bodies = [
            self._parse_body(pointer, index)
            for index in range(u16(self.data, 16))
            if (pointer := i32(self.data, body_table + index * 4))
        ]
        if version == Version.XV1:
            bcs.skeleton1 = self._parse_skeleton(XV1_SKELETON1, version)
        else:
            for name, table in SKELETON_TABLE_FIELDS.items():
                table_offset = i32(self.data, table)
                if table_offset and (pointer := i32(self.data, table_offset)):
                    setattr(bcs, name, self._parse_skeleton(pointer, version))
        return bcs

    def _parse_body(self, offset: int, index: int) -> Body:
        start = offset + i32(self.data, offset + 4)
        entries = range(start, start + i16(self.data, offset + 2) * 16, 16)
        return Body(
            id=index,
            record=offset,
            bone_scales=[
                BoneScale(
                    record=entry,
                    bone_name=self._string_rel(entry, 12),
                    scale=self._floats(entry, 3),
                )
                for entry in entries
            ],
        )

    def _parse_skeleton(self, offset: int, version: Version) -> list[Collider]:
        relative_to = 32 if version == Version.XV1 else offset
        name_field, floats = SKELETON_BONE_FIELDS[version]
        start = relative_to + i32(self.data, offset + 4)
        colliders = []
        for bone in range(start, start + i16(self.data, offset + 2) * 52, 52):
            values = self._floats(bone + floats, 9)
            colliders.append(
                Collider(
                    record=bone,
                    bone_name=self._string_rel(bone, name_field),
                    collision_filter=i32(self.data, bone),
                    shape=i16(self.data, bone + 4),
                    offset=values[0:3],
                    rotation=values[3:6],
                    size=values[6:9],
                )
            )
        return colliders

    def _floats(self, offset: int, count: int) -> tuple[float, ...]:
        return tuple(f32(self.data, offset + index * 4) for index in range(count))

    def _parse_part_sets(self, table_offset: int) -> list[PartSet]:
        count = u16(self.data, 12)
        part_sets = []
        for index in range(count):
            pointer = i32(self.data, table_offset + index * 4)
            if not pointer:
                continue
            part_count = i32(self.data, pointer + 20)
            if part_count != 10:
                raise ValueError(
                    f"Part count mismatch on PartSet {index}: expected 10, found {part_count}"
                )
            part_set = PartSet(id=index, record=pointer)
            table = pointer + i32(self.data, pointer + 24)
            for part_index, part_type in enumerate(PartType):
                part_offset = i32(self.data, table + part_index * 4)
                if part_offset:
                    part_set.parts[part_type] = self._parse_part(pointer + part_offset, part_type)
            part_sets.append(part_set)
        return part_sets

    def _parse_part(self, offset: int, part_type: PartType) -> Part:
        data = self.data
        physics_offset = offset + i32(data, offset + 76)
        return Part(
            record=offset,
            part_type=part_type,
            **self._fields(offset, PART_FIELDS),
            physics_parts=[
                PhysicsPart(record=physics, **self._fields(physics, PHYSICS_FIELDS))
                for physics in range(
                    physics_offset, physics_offset + u16(data, offset + 74) * 72, 72
                )
            ],
        )

    def _fields(self, base: int, fields: dict[str, tuple[str, int]]) -> dict:
        values = {}
        for name, (kind, field_offset) in fields.items():
            if kind == "string":
                values[name] = self._string_rel(base, field_offset)
            elif kind == "code":
                values[name] = self._chara_code(base + field_offset)
            else:
                values[name] = struct.unpack_from(kind, self.data, base + field_offset)[0]
        return values

    def _chara_code(self, offset: int) -> str:
        return self.data[offset : offset + 4].split(b"\0")[0].decode("ascii", errors="ignore")

    def _string_rel(self, base: int, field: int) -> str:
        relative_offset = i32(self.data, base + field)
        if not relative_offset:
            return ""
        offset = base + relative_offset
        if offset <= 0 or offset >= len(self.data):
            return ""
        return read_cstring(self.data, offset)
