#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conservative skeletal-animation recovery for unpackWLD exports.

Run after bin/wld_unpacker.py:
    python bin/repair_character_animations.py Sting_unpack

Only character models with no JOIN animation are candidates. A donor must have
an identical JOIN hierarchy (node names + parent names), identical rest-pose
payloads within the configured tolerance, and a sufficiently similar WLD action
table. The script copies only JOIN ANIM blocks; it never replaces geometry,
materials, transforms, or FRAM/MESH data. Original NMF files remain untouched.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

CHARACTER_OBJECT_TYPES = {4, 5, 6}
JOIN_FIXED_SIZE = 188  # 16 matrix + TRS + joint orient + min/max limits, in bytes


def _aligned_string_end(data: bytes, start: int, limit: int) -> tuple[str, int]:
	end = data.find(b"\0", start, limit)
	if end < 0:
		raise ValueError("Unterminated NMF node name")
	name = data[start:end].decode("cp1252", errors="replace")
	return name, (end + 4) & ~3


def parse_nmf_chunks(data: bytes) -> list[dict[str, Any]]:
	if len(data) < 16 or data[:4] != b"NMF ":
		raise ValueError("Not an NMF file")
	nodes: list[dict[str, Any]] = []
	offset = 8
	index = 1
	while offset + 8 <= len(data):
		token = data[offset:offset + 4]
		size = struct.unpack_from(">I", data, offset + 4)[0]
		if token == b"END ":
			return nodes
		body_start = offset + 8
		body_end = body_start + size
		if body_end > len(data):
			raise ValueError(f"Chunk {token!r} exceeds file length")
			
		if body_start + 8 > body_end:
			raise ValueError("Truncated NMF node header")
		version, parent = struct.unpack_from("<ii", data, body_start)
		name, payload_start = _aligned_string_end(data, body_start + 8, body_end)
		fixed_size = JOIN_FIXED_SIZE if token == b"JOIN" else (
			160 if token in (b"ROOT", b"FRAM") else None
		)
		anim_offset = payload_start + fixed_size if fixed_size is not None else None
		anim = None
		if anim_offset is not None and data[anim_offset:anim_offset + 4] == b"ANIM":
			anim = data[anim_offset:body_end]
		nodes.append({
			"index": index,
			"type": token.decode("ascii", errors="replace"),
			"name": name,
			"parent": parent,
			"chunk_start": offset,
			"body_start": body_start,
			"body_end": body_end,
			"size": size,
			"payload_start": payload_start,
			"fixed_size": fixed_size,
			"anim_offset": anim_offset,
			"anim": anim,
		})
		offset = body_end
		index += 1
	raise ValueError("NMF has no END chunk")


def _parent_name(nodes: list[dict[str, Any]], node: dict[str, Any]) -> str | None:
	parent_id = node["parent"]
	if parent_id <= 0:
		return None
	if parent_id > len(nodes):
		raise ValueError(f"Invalid parent index {parent_id} in {node['name']}")
	return nodes[parent_id - 1]["name"]


def join_signature(data: bytes, nodes: list[dict[str, Any]], tolerance: float):
	"""Returns a name/parent keyed signature, or None for ambiguous JOIN names."""
	joins = [node for node in nodes if node["type"] == "JOIN"]
	result: dict[tuple[str, str | None], tuple[float, ...]] = {}
	for node in joins:
		key = (node["name"], _parent_name(nodes, node))
		if key in result:
			return None
		start = node["payload_start"]
		end = start + JOIN_FIXED_SIZE
		if end > node["body_end"]:
			return None
		values = struct.unpack("<47f", data[start:end])
		if not all(math.isfinite(value) for value in values):
			return None
		result[key] = tuple(values)
	return result


def same_rest_pose(a: dict, b: dict, tolerance: float) -> bool:
	if a["signature"] is None or b["signature"] is None:
		return False
	if a["signature"].keys() != b["signature"].keys():
		return False
	for key in a["signature"]:
		va = a["signature"][key]
		vb = b["signature"][key]
		if len(va) != len(vb) or any(abs(x - y) > tolerance for x, y in zip(va, vb)):
			return False
	return True


def action_table_score(target_actions: dict[str, tuple[float, float]], donor_actions: dict[str, tuple[float, float]]):
	if not target_actions or not donor_actions:
		return (0.0, 0, 0)
	shared = set(target_actions) & set(donor_actions)
	matching = sum(
		1 for name in shared
		if abs(target_actions[name][0] - donor_actions[name][0]) <= 0.02
		and abs(target_actions[name][1] - donor_actions[name][1]) <= 0.02
	)
	return (matching / max(1, len(target_actions)), matching, len(shared))


def _load_action_tables(objects: list[dict[str, Any]]) -> dict[int, dict[str, tuple[float, float]]]:
	tables: dict[int, dict[str, tuple[float, float]]] = defaultdict(dict)
	for obj in objects:
		if obj.get("type") not in CHARACTER_OBJECT_TYPES:
			continue
		for model in obj.get("models", []):
			model_id = model.get("model_3d_id")
			if model_id is None:
				continue
			name = model.get("name", "")
			tables[int(model_id)][str(name)] = (
				float(model.get("animation_start", 0.0)),
				float(model.get("animation_end", 0.0)),
			)
	return tables


def _replace_join_animations(target_data: bytes, target_nodes: list[dict[str, Any]], donor_data: bytes, donor_nodes: list[dict[str, Any]]) -> tuple[bytes, int]:
	"""Copy matching donor JOIN ANIM chunks, preserving target JOIN payloads."""
	donor_by_key: dict[tuple[str, str | None], dict[str, Any]] = {}
	for node in donor_nodes:
		if node["type"] == "JOIN":
			key = (node["name"], _parent_name(donor_nodes, node))
			donor_by_key[key] = node

	target_by_chunk = {node["chunk_start"]: node for node in target_nodes}
	out = bytearray(target_data[:8])
	patched = 0
	offset = 8
	while offset + 8 <= len(target_data):
		token = target_data[offset:offset + 4]
		size = struct.unpack_from(">I", target_data, offset + 4)[0]
		if token == b"END ":
			out.extend(target_data[offset:offset + 8])
			out.extend(target_data[offset + 8:])
			return bytes(out), patched
		body_start = offset + 8
		body_end = body_start + size
		body = target_data[body_start:body_end]
		node = target_by_chunk.get(offset)
		if node and node["type"] == "JOIN" and node["anim"] is None:
			key = (node["name"], _parent_name(target_nodes, node))
			donor = donor_by_key.get(key)
			if donor and donor["anim"] is not None:
				anim_offset_in_body = node["anim_offset"] - body_start
				suffix = body[anim_offset_in_body:]
				# Static JOINs in this format end with a four-byte zero sentinel.
				# Reject anything else instead of risking a malformed chunk.
				if suffix == b"\0\0\0\0":
					new_body = body[:anim_offset_in_body] + donor["anim"]
					out.extend(token)
					out.extend(struct.pack(">I", len(new_body)))
					out.extend(new_body)
					patched += 1
					offset = body_end
					continue
		out.extend(target_data[offset:offset + 8])
		out.extend(body)
		offset = body_end
	raise ValueError("NMF has no END chunk while writing repaired model")


def repair_folder(unpack_dir: Path, output_dir: Path, tolerance: float, min_action_match: float, dry_run: bool) -> dict[str, Any]:
	models_info_path = unpack_dir / "models_info.json"
	objects_path = unpack_dir / "object_list.json"
	if not models_info_path.is_file() or not objects_path.is_file():
		raise FileNotFoundError(
			f"{unpack_dir} must contain models_info.json and object_list.json. "
			"Run bin/wld_unpacker.py on the WLD file first."
		)
	models_info = json.loads(models_info_path.read_text(encoding="utf-8"))
	objects = json.loads(objects_path.read_text(encoding="utf-8"))
	actions = _load_action_tables(objects)
	model_info_by_id = {int(model["index"]): model for model in models_info}
	character_ids = sorted({
		int(model["model_3d_id"])
		for obj in objects if obj.get("type") in CHARACTER_OBJECT_TYPES
		for model in obj.get("models", []) if model.get("model_3d_id") is not None
	})

	loaded: dict[int, dict[str, Any]] = {}
	missing_files = []
	for model_id in character_ids:
		info = model_info_by_id.get(model_id)
		if not info or not info.get("system_filepath"):
			continue
		path = unpack_dir / info["system_filepath"]
		if not path.is_file():
			missing_files.append({"model_id": model_id, "path": str(path)})
			continue
		data = path.read_bytes()
		nodes = parse_nmf_chunks(data)
		joins = [n for n in nodes if n["type"] == "JOIN"]
		if not joins:
			continue
		loaded[model_id] = {
			"info": info,
			"path": path,
			"data": data,
			"nodes": nodes,
			"joins": joins,
			"join_anim_count": sum(n["anim"] is not None for n in joins),
			"signature": join_signature(data, nodes, tolerance),
			"actions": actions.get(model_id, {}),
		}

	donors = [item for item in loaded.values() if item["join_anim_count"] > 0]
	report_items = []
	patched_count = 0
	for model_id in character_ids:
		target = loaded.get(model_id)
		if not target or target["join_anim_count"] > 0:
			continue
		if target["signature"] is None:
			report_items.append({"model_id": model_id, "name": target["info"]["name"], "status": "skipped_ambiguous_skeleton"})
			continue
		candidates = []
		for donor in donors:
			if donor is target or not same_rest_pose(target, donor, tolerance):
				continue
			if not target["actions"] or not donor["actions"]:
				continue
			score = action_table_score(target["actions"], donor["actions"])
			if score[0] < min_action_match:
				continue
			candidates.append((score, donor))
		if not candidates:
			report_items.append({"model_id": model_id, "name": target["info"]["name"], "status": "skipped_no_exact_donor", "join_count": len(target["joins"])})
			continue
		candidates.sort(key=lambda item: (item[0][0], item[0][1], item[1]["join_anim_count"]), reverse=True)
		best_score, donor = candidates[0]
		patched_data, copied = _replace_join_animations(target["data"], target["nodes"], donor["data"], donor["nodes"])
		if copied == 0:
			report_items.append({"model_id": model_id, "name": target["info"]["name"], "status": "skipped_no_copyable_join_tracks", "donor_id": donor["info"]["index"]})
			continue
		if copied != len(target["joins"]):
			report_items.append({"model_id": model_id, "name": target["info"]["name"], "status": "skipped_partial_donor", "donor_id": donor["info"]["index"], "copied": copied, "join_count": len(target["joins"])})
			continue
		rel_path = target["path"].relative_to(unpack_dir)
		out_path = output_dir / rel_path
		report_items.append({
			"model_id": model_id,
			"name": target["info"]["name"],
			"status": "repaired" if not dry_run else "would_repair",
			"donor_id": donor["info"]["index"],
			"donor_name": donor["info"]["name"],
			"join_tracks_copied": copied,
			"action_timing_match_ratio": round(best_score[0], 4),
			"action_names_shared": best_score[2],
		})
		if not dry_run:
			out_path.parent.mkdir(parents=True, exist_ok=True)
			out_path.write_bytes(patched_data)
		patched_count += 1

	return {
		"source": str(unpack_dir),
		"output": str(output_dir),
		"dry_run": dry_run,
		"character_models_found": len(character_ids),
		"character_models_loaded_with_rig": len(loaded),
		"donor_models": len(donors),
		"repaired_or_planned": patched_count,
		"missing_model_files": missing_files,
		"models": report_items,
	}


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("unpack_dir", type=Path, help="Output folder created by bin/wld_unpacker.py")
	parser.add_argument("--output", type=Path, default=None, help="Output folder (default: <unpack_dir>/animfix)")
	parser.add_argument("--tolerance", type=float, default=1e-5, help="Maximum absolute difference allowed in JOIN rest-pose data (default: 1e-5)")
	parser.add_argument("--min-action-match", type=float, default=0.80, help="Minimum matching WLD action-timing ratio when both models have action tables (default: 0.80)")
	parser.add_argument("--dry-run", action="store_true", help="Only create the JSON report; do not write repaired NMFs")
	args = parser.parse_args()
	unpack_dir = args.unpack_dir.resolve()
	output_dir = (args.output or (unpack_dir / "animfix")).resolve()
	if args.tolerance < 0 or not 0.0 <= args.min_action_match <= 1.0:
		parser.error("Invalid tolerance or min-action-match value")
	try:
		report = repair_folder(unpack_dir, output_dir, args.tolerance, args.min_action_match, args.dry_run)
	except Exception as exc:
		print(f"ERROR: {exc}", file=sys.stderr)
		return 2
	if not args.dry_run:
		output_dir.mkdir(parents=True, exist_ok=True)
		report_path = output_dir / "animation_repair_report.json"
	else:
		report_path = unpack_dir / "animation_repair_dry_run.json"
	report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
	print(f"Character models: {report['character_models_found']}")
	print(f"Models with rigs parsed: {report['character_models_loaded_with_rig']}")
	print(f"Animated donor models: {report['donor_models']}")
	print(f"Repaired/planned: {report['repaired_or_planned']}")
	print(f"Report: {report_path}")
	for item in report["models"]:
		if item["status"] in ("repaired", "would_repair"):
			print(f"  {item['status']:12} {item['name']} <- {item.get('donor_name')} ({item.get('join_tracks_copied')} bones)")
		elif item["status"].startswith("skipped"):
			print(f"  {item['status']:30} {item['name']}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
