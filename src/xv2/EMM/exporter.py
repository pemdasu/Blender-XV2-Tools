from pathlib import Path

import bpy

from ..consts import XV2_VERSION
from .EMM import (
    EMM_DEFAULT_HEADER_SIZE,
    EMMFile,
    EMMMaterial,
    EMMParameter,
    build_emm_bytes,
)

NEW_MATERIAL_ORDER = 1_000_000


def collect_object_materials(objects) -> list[bpy.types.Material]:
    materials = dict.fromkeys(
        material
        for obj in objects
        if obj.type == "MESH"
        for material in obj.data.materials
        if material is not None
    )
    return list(materials)


def emm_material_order(materials: list[bpy.types.Material]) -> list[bpy.types.Material]:
    # A mat.ema refers to materials by this order.
    return sorted(
        materials,
        key=lambda material: (
            material.xv2_material.emm_index
            if material.xv2_material.emm_index >= 0
            else NEW_MATERIAL_ORDER,
            material.name,
        ),
    )


def build_emm_file(materials: list[bpy.types.Material]) -> EMMFile:
    if not materials:
        raise ValueError("No materials to export.")
    ordered = emm_material_order(materials)
    emm_materials: list[EMMMaterial] = []
    for material in ordered:
        props = material.xv2_material
        if not props.emm_shader:
            raise ValueError(
                f"Material '{material.name}' has no EMM shader. "
                "Set it in Material > Xenoverse 2 EMD."
            )
        emm_materials.append(
            EMMMaterial(
                name=props.emm_name or material.name,
                shader=props.emm_shader,
                params=[
                    EMMParameter(name=param.name, type=param.type, value=param.value)
                    for param in props.emm_params
                ],
                i_66=props.emm_i66,
            )
        )

    # The file header values come from the first material that came from an EMM file.
    source = next((m.xv2_material for m in ordered if m.xv2_material.emm_index >= 0), None)
    if source is None:
        return EMMFile(XV2_VERSION, EMM_DEFAULT_HEADER_SIZE, emm_materials)
    return EMMFile(
        version=source.emm_version,
        header_size=source.emm_header_size,
        materials=emm_materials,
        extra_data=tuple(source.emm_extra_data) if source.has_emm_extra_data else None,
    )


def export_emm(filepath: str, materials: list[bpy.types.Material]) -> tuple[bool, str | None]:
    try:
        data = build_emm_bytes(build_emm_file(materials))
    except ValueError as exc:
        return False, str(exc)
    Path(filepath).write_bytes(data)
    return True, None


__all__ = ["build_emm_file", "collect_object_materials", "export_emm"]
