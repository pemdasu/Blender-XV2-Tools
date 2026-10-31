# Blender XV2 Tools

Blender add-on for importing and exporting Dragon Ball Xenoverse 2 assets. Supports **Blender 4.0.0 through 5.2.1**.

Huge thanks to [Lazybone](https://github.com/LazyBone152) for their [Xv2CoreLib](https://github.com/LazyBone152/XV2-Tools) without their efforts, this project wouldn't have been possible

More thanks to ChaosBeat for creating the basic shader used in this tool

## Features & Status

| Format | Import | Export | Notes |
| --- | --- | --- | --- |
| EMD | ✅ | ✅ ||
| DYT.EMB | ✅ | ❌ ||
| EMB | ✅ | ❌ ||
| ESK | ✅ | ✅ ||
| EAN | ✅ | ✅ ||
| CAM.EAN | ✅ | ✅ ||
| EMM | ✅ | ✅ ||
| NSK | ✅ | ✅ ||
| MAP | ✅ | ✅ ||
| EMO | ✅ | ✅ ||
| EMA | ✅ | ✅ | .obj.ema and .mat.ema files |
| BCS | ⏳ | ❌ ||

✅ supported • ❌ not supported/not planned yet • ⏳ planned

## Installation

1. Download the latest zip from the GitHub **Releases** tab (or from `build/` if you built locally).
2. In Blender: `Edit > Preferences > Add-ons > Install…` and select the zip.
3. Enable the add-on named **DRAGON BALL XENOVERSE 2 Tools**.

## Editing EMD texture samplers

- After importing, sampler data is written to the active material as an editable `emd_texture_samplers` collection.
- In the Properties editor, open **Material > Xenoverse 2 EMD** to add or remove samplers and edit fields (texture index, address modes, filters, scales). The same panel shows the EMM material and its parameters.
- Use the `+/-` buttons to manage rows, then tweak values; the active row shows editable details in the panel.
- Export prefers material samplers when present; if none are set, default samplers for texture slots 0 and 1 are written.
- Changing a sampler or an EMM parameter updates the material nodes at once: texture index, wrap mode, filtering, UV scale, colors, alpha blend and UV scroll. `MatScale1X` picks the DYT line at import. If you change it, import the model again.

## Editing XV2 data

Imported files keep their XV2 header values in typed properties. You can edit them in the Properties editor:

- **Object Data > XV2 Skeleton** (armatures): root bone, skeleton ID and flag, ESK, EAN, EMA and EMO versions, the EAN index of the active action, and the SCD target. The button next to the SCD target links the SCD armature to it. Fields with unknown meaning are in the **Unknown** subpanel.
- **Bone > XV2 Bone**: the rest scale that EMO export writes back.
- **Object Data > XV2 Mesh** (meshes): EMD version and the bones with a tiny source scale.
- **Material > Xenoverse 2 EMD > Vertex Format**: EMD vertex data as checkboxes. Leave all off to pick the format from the mesh on export.
- **Object > XV2 Map** (empties and meshes): the map role (Map, Object, Entity, Collider or Collision Mesh) and the fields for that role, with LOD and Havok lists.
- **Image Editor sidebar > Image > XV2 EMB**: the source EMB file and entry of an imported texture.

Files saved with version 1.2.1 or older stored this data as custom properties. When you open such a file, the add-on copies the values into the new properties and removes the old custom properties.

## Creating assets from scratch

Use **Add > Dragon Ball XV2** in the 3D View:

- **XV2 Character Model**: an armature with the model and mesh empties that EMD, NSK and EMO export expect. It uses the active mesh, or adds a cube. The armature has one base bone. For a full stock skeleton, import the race ESK from the game files.
- **XV2 Animation**: an EAN animation on the active armature, keyed at its rest pose.
- **XV2 Camera**: a camera rig with Node and Target actions for Camera EAN export.
- **Map > Stage Map**: a map root with one object and entity. An active armature becomes the entity's NSK model.
- **Map > Map Object, Entity, Collider, Collision Mesh**: add one map part under the selected map root, map object or collider.

New armatures get a random skeleton ID. Use the button next to **Skeleton ID** in **Object Data > XV2 Skeleton** to make a new one.

New and duplicated animations on an XV2 armature get the next free EAN index. A copy such as `GOK|5|IDLE.001` becomes `GOK|12|IDLE`.

## Skeleton data on export

ESK and EAN files hold skeleton data that the add-on does not edit, such as IK data. An imported armature takes this data from the file it came from. New armatures export without it.

## Exporting EMM materials

**File > Export > Dragon Ball XV2 Assets > Dragon Ball XV2 EMM (.emm)** writes the materials of the selected meshes. If an armature is active, it writes the materials of every mesh under it. Imported materials keep their EMM order and header values. Each new material needs an EMM shader in **Material > Xenoverse 2 EMD** before export.

## Building

Local build:
```bash
python build_addon.py
```
- Outputs a versioned zip to `build/`.
- Pass `--version X.Y.Z` to override the version stamped in the filename.

## Known Issues / Notes

- Blender 4.0.0 through 5.2.1 is supported; older/newer builds may work but aren't guaranteed
- If hard edges look off after export, re-verify split normals/sharp edges before exporting
- Export EMD sometimes doesn't detect you have the meshes selected
- Export EMD asks you for a filename despite always taking whatever the mesh name is
- Some shaders that the game uses aren't supported and don't display properly in Blender
- EMO shader support is limited.
- For all file types, it is recommended to import the existing asset first, then edit and export from that import to help avoid file inaccuracies or corruption
- If an exported file causes a crash, it is recommended to use the XML Serializer and paste the changed data from the exported file into the original file

## Contributing

- Open issues/PRs are welcome. Please keep changes Blender 4.0.0 through 5.2.1 compatible unless otherwise discussed.
- Include a brief note in `CHANGELOG.md` for user-visible changes.
