import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty

from ..xv2.EMD.material_sync import SAMPLER_FIELDS, update_samplers
from .panels import XV2PanelBase, active_material

ADDRESS_MODE_ITEMS = (("0", "Wrap", ""), ("1", "Mirror", ""), ("2", "Clamp", ""))
FILTER_ITEMS = (("0", "None", ""), ("1", "Point", ""), ("2", "Linear", ""))


def _sampler_enum(name: str, items, default: str):
    return EnumProperty(name=name, items=items, default=default, update=update_samplers)


class EMDTextureSamplerPropertyGroup(bpy.types.PropertyGroup):
    flag0: IntProperty(name="Flag0", default=0, min=0, max=255)  # type: ignore
    texture_index: IntProperty(  # type: ignore
        name="Texture Index", default=0, min=0, max=255, update=update_samplers
    )
    address_mode_u: _sampler_enum("Address U", ADDRESS_MODE_ITEMS, "0")  # type: ignore
    address_mode_v: _sampler_enum("Address V", ADDRESS_MODE_ITEMS, "0")  # type: ignore
    filtering_min: _sampler_enum("Filter Min", FILTER_ITEMS, "2")  # type: ignore
    filtering_mag: _sampler_enum("Filter Mag", FILTER_ITEMS, "2")  # type: ignore
    scale_u: FloatProperty(name="Scale U", default=1.0, update=update_samplers)  # type: ignore
    scale_v: FloatProperty(name="Scale V", default=1.0, update=update_samplers)  # type: ignore


class EMD_UL_texture_samplers(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type in {"DEFAULT", "COMPACT"}:
            layout.label(
                text=f"{index}: Tex {item.texture_index}, "
                f"Scale U {item.scale_u}, Scale V {item.scale_v}"
            )
        elif self.layout_type == "GRID":
            layout.alignment = "CENTER"
            layout.label(text=str(index))


class EMD_OT_texture_sampler_add(bpy.types.Operator):
    bl_idname = "emd_texture_sampler.add"
    bl_label = "Add Texture Sampler"
    bl_description = "Add a texture sampler to the active material"

    @classmethod
    def poll(cls, context):
        return active_material(context) is not None

    def execute(self, context):
        material = active_material(context)
        material.emd_texture_samplers.add()
        material.emd_texture_samplers_index = len(material.emd_texture_samplers) - 1
        return {"FINISHED"}


class EMD_OT_texture_sampler_remove(bpy.types.Operator):
    bl_idname = "emd_texture_sampler.remove"
    bl_label = "Remove Texture Sampler"
    bl_description = "Remove the selected texture sampler from the active material"

    @classmethod
    def poll(cls, context):
        material = active_material(context)
        return material is not None and len(material.emd_texture_samplers) > 0

    def execute(self, context):
        material = active_material(context)
        index = material.emd_texture_samplers_index
        if not 0 <= index < len(material.emd_texture_samplers):
            return {"CANCELLED"}
        material.emd_texture_samplers.remove(index)
        material.emd_texture_samplers_index = max(0, index - 1)
        return {"FINISHED"}


class PROPERTIES_PT_emd_texture_samplers(XV2PanelBase, bpy.types.Panel):
    bl_label = "Xenoverse 2 EMD"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return active_material(context) is not None

    def draw(self, context):
        layout = self.layout
        material = active_material(context)

        box = layout.box()
        box.label(text="Texture Samplers", icon="TEXTURE")
        row = box.row()
        row.template_list(
            "EMD_UL_texture_samplers",
            "",
            material,
            "emd_texture_samplers",
            material,
            "emd_texture_samplers_index",
            rows=4,
        )
        col = row.column(align=True)
        col.operator(EMD_OT_texture_sampler_add.bl_idname, icon="ADD", text="")
        col.operator(EMD_OT_texture_sampler_remove.bl_idname, icon="REMOVE", text="")

        index = material.emd_texture_samplers_index
        if 0 <= index < len(material.emd_texture_samplers):
            sampler = material.emd_texture_samplers[index]
            inner = box.box()
            for name in SAMPLER_FIELDS:
                inner.prop(sampler, name)

        emm_box = layout.box()
        emm_box.label(text="EMM Material", icon="SHADING_RENDERED")
        props = material.xv2_material
        emm_box.prop(props, "emm_name", text="Name")
        emm_box.prop(props, "emm_shader", text="Shader")
        if not props.emm_params:
            emm_box.label(text="No EMM parameters.", icon="INFO")
        for param in props.emm_params:
            emm_box.prop(param, "value", text=param.name)


CLASSES = [
    EMDTextureSamplerPropertyGroup,
    EMD_UL_texture_samplers,
    EMD_OT_texture_sampler_add,
    EMD_OT_texture_sampler_remove,
    PROPERTIES_PT_emd_texture_samplers,
]
