import os
import sys
import subprocess

if len(sys.argv) < 2:
    print(f"Usage: python {sys.argv[0]} <models_folder>")
    sys.exit(1)

models_dir = sys.argv[1]

converter = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "nmf_to_gltf.py"
)

if not os.path.isdir(models_dir):
    print(f"ERROR: Folder not found: {models_dir}")
    sys.exit(1)

converted = 0
failed = 0
total = 0

for root, dirs, files in os.walk(models_dir):
    for filename in files:
        if not filename.lower().endswith(".nmf"):
            continue

        total += 1

        input_path = os.path.join(root, filename)
        output_path = os.path.splitext(input_path)[0] + ".glb"

        print(f"\n[{total}] Converting:")
        print(f"  {input_path}")
        print(f"  -> {output_path}")

        result = subprocess.run([
            sys.executable,
            converter,
            input_path,
            output_path
        ])

        if result.returncode == 0:
            converted += 1
        else:
            print(f"ERROR converting {input_path}")
            failed += 1

print("\n============================")
print(f"Total:     {total}")
print(f"Converted: {converted}")
print(f"Failed:    {failed}")
print("============================")