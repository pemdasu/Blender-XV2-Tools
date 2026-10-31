import bpy
from bpy.props import (
    EnumProperty,
    FloatProperty,
    IntProperty,
)

from ..xv2.EMD import EMD_TextureSamplerDef
from ..xv2.EMD.material_sync import update_samplers


class EMDTextureSamplerPropertyGroup(bpy.types.PropertyGroup):
    flag0: IntProperty(name="Flag0", default=0, min=0, max=255)  # type: ignore
    texture_index: IntProperty(  # type: ignore
        name="Texture Index", default=0, min=0, max=255, update=update_samplers
    )
    address_mode_u: EnumProperty(  # type: ignore
        name="Address U",
        items=(
            ("0", "Wrap", ""),
            ("1", "Mirror", ""),
            ("2", "Clamp", ""),
        ),
        default="0",
        update=update_samplers,
    )
    address_mode_v: EnumProperty(  # type: ignore
        name="Address V",
        items=(
            ("0", "Wrap", ""),
            ("1", "Mirror", ""),
            ("2", "Clamp", ""),
        ),
        default="0",
        update=update_samplers,
    )
    filtering_min: EnumProperty(  # type: ignore
        name="Filter Min",
        items=(
            ("0", "None", ""),
            ("1", "Point", ""),
            ("2", "Linear", ""),
        ),
        default="2",
        update=update_samplers,
    )
    filtering_mag: EnumProperty(  # type: ignore
        name="Filter Mag",
        items=(
            ("0", "None", ""),
            ("1", "Point", ""),
            ("2", "Linear", ""),
        ),
        default="2",
        update=update_samplers,
    )
    scale_u: FloatProperty(name="Scale U", default=1.0, update=update_samplers)  # type: ignore
    scale_v: FloatProperty(name="Scale V", default=1.0, update=update_samplers)  # type: ignore


def sampler_defs_to_collection(material, samplers: list[EMD_TextureSamplerDef]):
    material.emd_texture_samplers.clear()
    for sampler in samplers:
        item = material.emd_texture_samplers.add()
        item.flag0 = int(sampler.flag0)
        item.texture_index = int(sampler.texture_index)
        item.address_mode_u = str(int(sampler.address_mode_u))
        item.address_mode_v = str(int(sampler.address_mode_v))
        item.filtering_min = str(int(sampler.filtering_min))
        item.filtering_mag = str(int(sampler.filtering_mag))
        item.scale_u = float(sampler.scale_u)
        item.scale_v = float(sampler.scale_v)


def collection_to_sampler_defs(material) -> list[EMD_TextureSamplerDef]:
    samplers: list[EMD_TextureSamplerDef] = []
    for item in material.emd_texture_samplers:
        sampler = EMD_TextureSamplerDef()
        sampler.flag0 = int(item.flag0)
        sampler.texture_index = int(item.texture_index)
        sampler.address_mode_u = int(item.address_mode_u)
        sampler.address_mode_v = int(item.address_mode_v)
        sampler.filtering_min = int(item.filtering_min)
        sampler.filtering_mag = int(item.filtering_mag)
        sampler.scale_u = float(item.scale_u)
        sampler.scale_v = float(item.scale_v)
        samplers.append(sampler)
    return samplers


def active_material(context):
    return context.material or (context.object.active_material if context.object else None)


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


class PROPERTIES_PT_emd_texture_samplers(bpy.types.Panel):
    bl_label = "Xenoverse 2 EMD"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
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
            for name in (
                "texture_index",
                "flag0",
                "address_mode_u",
                "address_mode_v",
                "filtering_min",
                "filtering_mag",
                "scale_u",
                "scale_v",
            ):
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
