import json
import struct
from pathlib import Path

import mathutils

from .ESK import ESK_Bone, ESK_File

RACE_DATA = json.loads(Path(__file__).with_name("race_skeletons.json").read_text(encoding="utf-8"))
RACES = tuple(RACE_DATA["races"])
IK_ENTRY = struct.Struct("<HHHHHHIff")
RACE_BONE_NAMES = {
    tuple(bone["name"] for bone in bones[1:]) for bones in RACE_DATA["races"].values()
}


def race_esk(race: str) -> ESK_File:
    esk = ESK_File()
    esk.skeleton_flag = 1
    esk.skeleton_id = RACE_DATA["skeleton_ids"][race]
    for index, bone in enumerate(RACE_DATA["races"][race]):
        rot_x, rot_y, rot_z, rot_w = bone["rotation_xyzw"]
        matrix = mathutils.Matrix.LocRotScale(
            mathutils.Vector(bone["position"]),
            mathutils.Quaternion((rot_w, rot_x, rot_y, rot_z)),
            mathutils.Vector(bone.get("scale", (1.0, 1.0, 1.0))),
        )
        esk.bones.append(
            ESK_Bone(bone["name"], index, matrix, bone["parent"], bone["child"], bone["sibling"])
        )
    return esk


def race_ik_bytes(esk: ESK_File) -> bytes:
    # Empty when the bones match no vanilla race. The root bone is the file name (like
    # EXP_HUM_000), so only the bones under it count.
    if tuple(bone.name for bone in esk.bones[1:]) not in RACE_BONE_NAMES:
        return b""
    index_by_name = esk.index_by_name()
    chains = RACE_DATA["ik_chains"]
    out = bytearray(struct.pack("<I", len(chains)))
    for chain in chains:
        joint, start, end = (index_by_name[chain[key]] for key in ("joint", "start", "end"))
        out.extend(IK_ENTRY.pack(1, IK_ENTRY.size, 0x200, joint, start, end, 0, 0.5, 0.0))
    return bytes(out)
