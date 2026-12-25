#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""List the per-MESH backface-culling values used by nmf_to_gltf.py.

Usage:
    python bin/report_backface_culling.py path/to/model.nmf

The reported GLB result is the exporter's current default mapping. The optional
--only-single-sided filter shows meshes that currently become doubleSided=false.
"""

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from common import Nmf


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("nmf", type=Path)
	parser.add_argument("--only-single-sided", action="store_true")
	args = parser.parse_args()
	try:
		nodes = Nmf().unpack(str(args.nmf))
	except Exception as exc:
		print(f"ERROR: {exc}", file=sys.stderr)
		return 2
	print("MESH node\tbackface_culling\tGLB doubleSided (current default)")
	for node in nodes:
		if node["type"] != "MESH":
			continue
		value = int(node["payload"].get("backface_culling", 1))
		double_sided = value == 1
		if args.only_single_sided and double_sided:
			continue
		print(f"{node['name']}\t{value}\t{str(double_sided).lower()}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
