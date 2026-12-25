#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Safely add a per-MESH double-sided override option to bin/nmf_to_gltf.py.

Run from the unpackWLD repository root:
    python bin/enable_gltf_mesh_culling_override.py

The script makes exact, one-time replacements and refuses to write the file if
the expected upstream source snippets are not found exactly once.
"""

from pathlib import Path
import sys


def replace_once(source: str, old: str, new: str, label: str) -> str:
	count = source.count(old)
	if count != 1:
		raise RuntimeError(
			f"Expected exactly one occurrence of {label!r}, found {count}. "
			"No file has been changed. Check whether this branch already differs."
		)
	return source.replace(old, new, 1)


def main() -> int:
	repo_root = Path(__file__).resolve().parent.parent
	target = repo_root / "bin" / "nmf_to_gltf.py"
	if not target.is_file():
		print(f"ERROR: Cannot find {target}", file=sys.stderr)
		return 2
	source = target.read_text(encoding="utf-8")
	try:
		source = replace_once(
			source,
			"    python nmf_to_gltf.py [--debug] input.nmf output.glb\n",
			"    python nmf_to_gltf.py [--debug] [--double-sided-mesh MESH_NAME ...] input.nmf output.glb\n",
			"usage example",
		)
		source = replace_once(
			source,
			'        double_sided = node.get("backface_culling", 1) == 1\n',
			'        # Override only explicitly selected MESH nodes; keep the empirical\n'
			'        # default mapping unchanged for all other meshes.\n'
			'        double_sided = node.get(\n'
			'            "force_double_sided", node.get("backface_culling", 1) == 1\n'
			'        )\n',
			"per-MESH side-mode selection",
		)
		source = replace_once(
			source,
			'    if len(args) < 2:\n'
			'        sys.stderr.write(f"Usage: python {sys.argv[0]} [--debug] input.nmf output.glb\\n")\n'
			'        return 1\n',
			'    double_sided_meshes = set()\n'
			'    while "--double-sided-mesh" in args:\n'
			'        option_index = args.index("--double-sided-mesh")\n'
			'        if option_index + 1 >= len(args):\n'
			'            sys.stderr.write("--double-sided-mesh requires a MESH node name\\n")\n'
			'            return 1\n'
			'        double_sided_meshes.add(args[option_index + 1])\n'
			'        del args[option_index:option_index + 2]\n'
			'\n'
			'    if len(args) != 2:\n'
			'        sys.stderr.write(\n'
			'            f"Usage: python {sys.argv[0]} [--debug] "\n'
			'            "[--double-sided-mesh MESH_NAME ...] input.nmf output.glb\\n"\n'
			'        )\n'
			'        return 1\n',
			"CLI option parsing",
		)
		source = replace_once(
			source,
			'    for sn in scene_nodes:\n'
			'        if sn.get("node_type") == "mesh":\n'
			'            sn["backface_culling"] = raw_backface_culling.get(sn["id"], 1)\n',
			'    for sn in scene_nodes:\n'
			'        if sn.get("node_type") == "mesh":\n'
			'            sn["backface_culling"] = raw_backface_culling.get(sn["id"], 1)\n'
			'            if sn.get("node_name") in double_sided_meshes:\n'
			'                sn["force_double_sided"] = True\n',
			"raw-to-processed MESH mapping",
		)
	except RuntimeError as exc:
		print(f"ERROR: {exc}", file=sys.stderr)
		return 2
	target.write_text(source, encoding="utf-8")
	print(f"Updated {target}")
	print("Use --double-sided-mesh <MESH node name> once per override during GLB export.")
	return 0


if __name__ == "__main__":
	sys.exit(main())
