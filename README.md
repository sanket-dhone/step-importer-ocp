# STEP Importer (OCP)

Import STEP CAD files with hierarchy, names, colors, CAD normals and UVs via Open CASCADE (OCP).

Imports STEP (.step / .stp) CAD files into Blender with the assembly hierarchy, part names,
colours, CAD normals and UVs, using Open CASCADE through the `cadquery-ocp` Python package.

- File > Import > STEP (.step/.stp)
- Keeps linked duplicates for repeated parts, so big machine assemblies stay light.
- Read cache: importing the same file again with other settings skips the slow STEP read.
- Heals only the parts that fail to mesh, and reports CAD faces that could not be meshed
  instead of silently dropping them.
- Optional triangle budget (Limit Triangles / Max Triangles, counted over all instances or
  unique parts) for VR and real-time exports.
- Fast UVs (one Smart UV Project for all parts, or a box projection).

The add-on preferences have an *Install CAD Kernel* button that installs `cadquery-ocp`
into Blender's Python (needs an internet connection once). Works with OCP 7.9 and 8.

**Where:** File > Import > STEP (.step/.stp)

## Requirements

Blender 4.1 or newer.

## Install

1. Open `io_import_step_V04.py` above and click **Download raw file**.
2. In Blender: **Edit > Preferences > Add-ons**, open the drop-down at the top right,
   choose **Install from Disk...**, pick `io_import_step_V04.py` and tick the add-on to enable it.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).

Made by Sanket Dhone, developed with Claude Code.
