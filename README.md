# Blender XV2 Tools

A Blender add-on that imports and exports Dragon Ball Xenoverse 2 files. It needs **Blender 4.0.0 or newer**.

Huge thanks to [Lazybone](https://github.com/LazyBone152) for [Xv2CoreLib](https://github.com/LazyBone152/XV2-Tools). This project is built on it.

More thanks to ChaosBeat for creating the basic shader used in this tool.

## Features and status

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
| BCS | ✅ | ✅ | Imports the whole BCS and loads the models of one partset at a time. Export saves the edits into a copy of the imported BCS |
| CPK | ✅ | ❌ | Reads files from the game archives |

✅ supported • ❌ not supported.

## Installation

1. Download the latest zip from the GitHub **Releases** tab. If you built the add-on yourself, use the zip in `build/`.
2. In Blender, open `Edit > Preferences > Add-ons > Install…` and select the zip.
3. Enable **DRAGON BALL XENOVERSE 2 Tools**.

## Editing EMD texture samplers

- Open **Material > Xenoverse 2 EMD** in the Properties editor. It shows the texture samplers, the EMM material and its parameters.
- Use the `+` and `-` buttons to add or remove samplers. Select a row to edit it.
- When you change a sampler or an EMM parameter, the material nodes update.
- `MatScale1X` picks the DYT line at import. If you change it, import the model again.
- If a material has no samplers, export writes default samplers for texture slots 0 and 1.

## Editing XV2 data

The add-on keeps the XV2 header values of imported files. You can edit them in the Properties editor:

- **Object Data > XV2 Skeleton** (armatures): the skeleton name, ID, flag and ESK version, and the SCD target. Fields with an unknown meaning are in the **Unknown** subpanel.
- **Object Data > XV2 Animation**: the EAN index of the active action, and the EAN and EMA versions.
- **Object Data > XV2 Model**: the EMO version and the NSK names.
- **Unmirror** in **XV2 Skeleton** mirrors the armature on X, so the model faces the same way as in game. The exported files do not change. The BCS, ESK, EMD and EAN import dialogs have the same checkbox. Physics (SCD) armatures mirror with the character. The camera EAN import dialog also has the checkbox. It mirrors the camera rig, and the camera export does not change.
- **Bone > XV2 Bone**: the rest scale that EMO export writes.
- **Object Data > XV2 Mesh** (meshes): the EMD version and the bones with a tiny source scale.
- **Material > Xenoverse 2 EMD > Vertex Format**: the EMD vertex data as checkboxes. Leave all of them off to pick the format from the mesh.
- **Object > XV2 Map** (empties and meshes): the map role and its fields. The map root has the map flags and the stage settings (size, center, near and far distance, and FOV). Map objects have their flags as checkboxes, for example **Enabled** and **Cast Shadow**. Fields with an unknown meaning are in the **Unknown** subpanel.
- **Image Editor sidebar > Image > XV2 EMB**: the EMB file and entry of an imported texture.

Version 1.2.1 and older stored this data as custom properties. When you open such a file, the add-on moves the values to the new properties.

## Creating assets from scratch

Use **Add > Dragon Ball XV2** in the 3D View:

- **XV2 Character Model**: an armature with the empties that EMD, NSK and EMO export need. It uses the active mesh, or adds a cube. Pick **Basic** for one base bone, or a race (HUM, HUF, MAM, MAF, NMC, FRI) for its vanilla skeleton.
- **XV2 Animation**: an EAN animation on the active armature, at its rest pose.
- **XV2 Camera**: a camera rig for Camera EAN export. Scale the camera to change the FOV (scale 1 is 40 degrees). Rotate the target on its Y axis to roll the view.
- **Map > Stage Map**: a map root with one object and one entity.
- **Map > Map Object, Entity, Collider, Collision Mesh**: one map part under the selected map root, map object or collider.

New armatures get a random skeleton ID. The button next to **Skeleton ID** makes a new one.

New and copied animations get the next free EAN index. For example, `GOK|5|IDLE.001` becomes `GOK|12|IDLE`.

## Editing map collision

MAP export writes into the MAP file that you imported, so keep that file in place.

- You can edit collision meshes with triangle mesh shapes. Export rebuilds their Havok data.
- If you edit a collider with convex shapes, export writes it as a triangle mesh shape. The map must have one other collider with a triangle mesh shape. Test moving and breakable objects in the game after this change.
- Each face of a collision mesh has a `havok_entry` attribute. Keep it on new faces.
- Each collider has a **Physics** box and a **Breakable State** box. They hold the Havok motion type, mass, physics material and other physics values. The breakable state is for objects that can break. **Breakable State Delay** is in seconds.

## Skeleton data on export

ESK and EAN files hold skeleton data that the add-on does not edit, like IK data. An imported armature keeps the data from its file. A new armature with a vanilla race skeleton gets the race IK data.

## Control rig

When you import a BCS, ESK, EMD or EAN file, turn on **Control Rig**. The armature then gets:

- IK controls for the arms and legs, with pole controls for the elbows and knees.
- A foot control for each leg, with heel, toe tip and ball pivots and a toe control. Rotate a pivot to roll the foot.
- A curl control for each finger.
- Aim controls for the eyes and the head. The eye aim turns the iris bones.
- Hand controls for accessories like `a_x_sword1`. Switch an accessory to the right or the left hand.
- Shapes on the controls and bones, and bone collections (Body, Arm, Leg, Fingers, Face, Accessories, Tail and more).

A board next to the head has one slider for each switch, with its name on the board. Drag a slider to the right to go from 0 to 1. For each arm and leg, 0 is FK and 1 is IK. The same switches are in **Object Data > XV2 Skeleton > Rig** and in the 3D View sidebar under **XV2**. Each switch is the location of its slider bone. To key a switch, key its slider.

- **Match IK to Pose** moves the IK controls to the current pose, then switches to IK with no jump. **Whole Action** does this on every frame and keys it.
- **Auto Helpers** moves the helper bones the way vanilla animations do. `LegHelper` turns half as far as `Leg1`. `ArmRoll` takes half of the twist of `Hand`. `ArmHelper` follows `Arm1` with half of its twist. It is on by default. EAN import keys it off, because the game file has its own helper keys. Export bakes the helper motion. `Elbow`, `Knee` and `ArmorParts` keep their own animation.
- **Eye Move Scale** sets how far the eyes turn with the eye aim. The import button next to it reads the value from a BCS file that you select.

EAN import and export still use the normal XV2 bones. Export skips the `CTRL_` bones. If you animate with the controls, keep **Bake with Visual Keying** on when you export.

## Importing a character from a BCS file

**File > Import > Dragon Ball XV2 Assets > BCS (.bcs)** imports the whole BCS file and the character skeleton. It loads the models of one partset at a time.

- Part files come from the folder of the BCS file first.
- When **Use Game CPK Files** is on, missing files come from the game. Set the folder that has `data.cpk` in the add-on preferences.
- Physics parts load with their own armatures, which follow the character. The add-on does not read `.scd` files yet.

Edit the character in the **XV2 BCS Parts** panel, in the Object Data tab or the 3D View sidebar under **XV2**:

- Change **Partset** to load another partset. The count and the arrows skip empty partset slots. The **+** button adds a new partset after the last one. The **-** button removes the shown partset, and export leaves its slot empty.
- Select a part to change its model numbers or file names. The add-on imports that part again. The **+** and **-** buttons next to the parts add a part of a missing type or remove the selected part.
- The checkbox hides or shows a part.
- **Reload Parts** reads the BCS file again.
- **Body Scale** scales the bones by the bone scales of the selected body, like the game does. You can edit each bone and scale, and add or remove bodies and bones.
- **Apply Body Scale** makes the body scale the rest pose. It moves the bones, the meshes, the physics armatures and the control rig, then turns **Body Scale** off. ESK and EMD export then write the scaled skeleton and meshes. Bones cannot hold scale in Blender, so the exported bones get new positions with scale 1. In game, animations that key bone positions still use the old bone lengths. Do not reload or change parts after you apply, because the add-on imports the unscaled game files again.
- **Skeleton Data** shows the physics colliders that the game builds on the bones. You can edit their bone, shape, offset, rotation and size, and add or remove colliders. A new collider uses the active bone.
- **File > Export > Dragon Ball XV2 Assets > BCS (.bcs)** saves your partset, body scale and skeleton data edits into a copy of the imported BCS file. Keep the imported file in place. Data that you did not change keeps its bytes. New and resized data goes to the end of the file.
- Errors, like a missing file, show in the system console.

**EMD import** has the same **Use Game CPK Files** option. It reads a missing ESK, EMM, EMB or DYT from the game.

**MAP import** has the same option too. It reads a missing NSK, EMB, EMM or DYT from the game folder `data/stage`. A modded map can then hold only the files that it changes.

## Importing from the game files

**File > Import > Dragon Ball XV2 Assets > From Game Files (CPK)** opens the Blender file browser on the game files. You do not need to extract the CPK files first.

- Set the game CPK folder in the add-on preferences. **Temp Folder** sets where the add-on puts its files. When it is empty, the add-on uses the system temp folder.
- Browse and search the folders as usual.
- Select one or more files and click **Import Game File**. The add-on uses the importer for each file type.
- The sidebar of the browser has the import settings for each file type.
- The EMD files that you select import onto one armature. If you also select an ESK, the EMD files use that ESK. If not, the add-on finds the ESK.
- Skeletons and models import first. Then EAN and EMA files import onto the new armature.
- The browser shows EMD, ESK, EAN, camera EAN, BCS, EMO, EMA, NSK and MAP files with their real sizes. LOD models are not in the list.
- The browser shows placeholder files that use almost no disk space. When you open a folder, the add-on makes its placeholders. When you import or cancel, it deletes them.
- On import, the add-on copies the game file to the temp folder. It also copies the files next to it with the same name, for example the EMM, EMB and DYT of an EMD.
- When you change parts or export, BCS characters and maps read these copies again, so the add-on keeps them. To delete them, click **Delete Copies** in the add-on preferences.
- The browser reads only the CPK files, for the selected files and for the files that they need, like the parts of a BCS. It skips loose files in the game `data` folder, such as mods. A normal import with **Use Game CPK Files** still reads loose files first, as the game does.

## Game-like preview

The viewport copies three effects of the game. Eye materials move the iris texture with the iris bones. Blended VFX meshes show all of their layers. Toon materials use the rim light of the game. None of these change the exported files.

**Game Outline** in the 3D View sidebar, under **XV2 > XV2 Display**, draws the black character outline of the game. It uses the compositor with EEVEE, and the toon materials write a facing value for it. Models imported with an older add-on version get no outline, so import them again. In Blender 4.3 and newer it shows in Material Preview and Rendered view. In Blender 4.2 it shows only in final renders (F12).

## Exporting EMM materials

**File > Export > Dragon Ball XV2 Assets > Dragon Ball XV2 EMM (.emm)** writes the materials of the selected meshes. If an armature is active, it writes the materials of all meshes under it. A new material needs an EMM shader in **Material > Xenoverse 2 EMD**.

## Building

```bash
python build_addon.py
```

- The zip goes to `build/`.
- Add `--version X.Y.Z` to set the version in the file name.

## Known issues

- If hard edges look wrong after export, make sure that the split normals and sharp edges are correct. Then export again.
- EMD export sometimes does not see the selected meshes.
- EMD export asks for a file name, but it names each file after its mesh.
- Some game shaders do not show correctly in Blender. EMO shader support is limited.
- Import the game file first, then edit it and export it. This helps prevent broken files.
- If an exported file crashes the game, open it with the XML Serializer and copy the changed data into the original file.

## Contributing

- Issues and PRs are welcome. Keep changes working on Blender 4.0.0 and newer.
- Add a short note to `CHANGELOG.md` for changes that users see.
