from collections.abc import Callable

from .NSK import parse_nsk


def import_nsk(
    path: str,
    import_normals: bool = False,
    merge_by_distance: bool = False,
    merge_distance: float = 0.0001,
    tris_to_quads: bool = False,
    split_submeshes: bool = True,
    return_armature: bool = False,
    reuse_materials: bool = True,
    warn: Callable[[str], None] | None = None,
    emb_override: str = "",
    emm_override: str = "",
):
    from ..EMD.importer import import_emd

    nsk = parse_nsk(path)
    return import_emd(
        path,
        esk_override="",
        import_normals=import_normals,
        merge_by_distance=merge_by_distance,
        merge_distance=merge_distance,
        tris_to_quads=tris_to_quads,
        split_submeshes=split_submeshes,
        shared_armature=None,
        return_armature=return_armature,
        preserve_structure=True,
        dyt_entry_index=0,
        warn=warn,
        preloaded_emd=nsk.emd_file,
        preloaded_esk=nsk.esk_file,
        source_format="NSK",
        force_shader_template="shader",
        reuse_materials=reuse_materials,
        emb_override=emb_override,
        emm_override=emm_override,
    )


__all__ = ["import_nsk"]
