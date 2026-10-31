import bpy

from ..xv2.consts import SCD_LINK_CONSTRAINT_NAME


def _remove_scd_constraints(pose_bone: bpy.types.PoseBone) -> None:
    for constraint in list(pose_bone.constraints):
        if constraint.name == SCD_LINK_CONSTRAINT_NAME or constraint.name.startswith(
            f"{SCD_LINK_CONSTRAINT_NAME}_"
        ):
            pose_bone.constraints.remove(constraint)


def link_scd_armatures(
    source: bpy.types.Object,
    target: bpy.types.Object,
) -> tuple[int, int]:
    if source is None or target is None or source.data is None or target.data is None:
        return 0, 0

    mapped: dict[str, str] = {}
    for bone in source.data.bones:
        name_lower = bone.name.lower()
        if name_lower.startswith("scd_"):
            continue
        if bone.name in target.data.bones:
            mapped[bone.name] = bone.name

    source.xv2_armature.scd_target = target
    source_world = source.matrix_world.copy()
    source.parent = target
    source.matrix_parent_inverse = target.matrix_world.inverted()
    source.matrix_world = source_world

    added = 0
    skipped = 0
    for pose_bone in source.pose.bones:
        _remove_scd_constraints(pose_bone)

    for bone in source.data.bones:
        dest_name = mapped.get(bone.name, "")
        if not dest_name:
            skipped += 1
            continue

        pose_bone = source.pose.bones.get(bone.name)
        if pose_bone is not None:
            constraint = pose_bone.constraints.new(type="COPY_TRANSFORMS")
            constraint.name = SCD_LINK_CONSTRAINT_NAME
            constraint.target = target
            constraint.subtarget = dest_name
        added += 1

    return added, skipped


class XV2_OT_scd_link_to_armature(bpy.types.Operator):
    bl_idname = "xv2.scd_link_to_armature"
    bl_label = "Link SCD"
    bl_description = (
        "Parent the active SCD armature to its target and copy the transforms of bones "
        "with the same names"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = context.object
        return (
            obj is not None and obj.type == "ARMATURE" and obj.xv2_armature.scd_target is not None
        )

    def execute(self, context):
        source = context.object
        added, skipped = link_scd_armatures(source, source.xv2_armature.scd_target)
        self.report({"INFO"}, f"Linked {added} bone(s), skipped {skipped}.")
        return {"FINISHED"}


__all__ = [
    "XV2_OT_scd_link_to_armature",
    "link_scd_armatures",
]
