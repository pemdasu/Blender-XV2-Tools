import bpy

from ..utils import is_armature
from ..xv2.ESK import link_scd_armatures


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
        return is_armature(obj) and obj.xv2_armature.scd_target is not None

    def execute(self, context):
        source = context.object
        added, skipped = link_scd_armatures(source, source.xv2_armature.scd_target)
        self.report({"INFO"}, f"Linked {added} bone(s), skipped {skipped}.")
        return {"FINISHED"}


CLASSES = [XV2_OT_scd_link_to_armature]
