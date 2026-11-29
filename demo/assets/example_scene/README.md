# Demo Studio scene pack

ManiTaskGen scene pack (Habitat/ReplicaCAD-style layout, primitive geometry,
freely redistributable).

- Entry scene file: `configs/scenes/demo_studio.scene_instance.json`
- Stage/background mesh: `stages/demo_room.glb` (8m x 8m floor slab)
- Object meshes: `objects/<template>.glb`
- Per-template configs: `configs/objects/<template>.object_config.json`

## Coordinates

Positions in `scene_instance.json` follow the Habitat convention (Y-up,
rotation = quaternion [w, x, y, z]). Meshes are stored Y-up, matching
ReplicaCAD assets. The engine pipeline converts both to Z-up internally.

## Structure

| Template | Kind | Placed at (engine x, y) | Notes |
| --- | --- | --- | --- |
| desk | table | (-1.5, -1.0) | top surface 0.75 m |
| table | low table | (0.0, 0.9) | top surface 0.45 m |
| shelf | bookshelf (3 boards) | (1.6, -1.2) | multilayer: 0.30/0.75/1.20 m |
| counter | solid block | (2.0, 1.5) | top surface 0.90 m |

Small items (laptop, book_red x3, book_blue, book_green, mug x2, bowl,
remote, cereal_box, plant_pot, toaster) are placed on top of the furniture.

## How to modify and re-upload

1. Unzip this archive.
2. Move / remove / rename an object:
   - edit its `translation` (Habitat coords) or delete its entry in
     `configs/scenes/demo_studio.scene_instance.json`;
   - if you delete a template, also delete `objects/<template>.glb` and
     `configs/objects/<template>.object_config.json`.
3. Re-zip the folder (keep the layout above) and upload the ZIP to the demo.

Tasks referencing a removed object will disappear; the remaining results
always reflect the uploaded scene.
