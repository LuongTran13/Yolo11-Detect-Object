from pathlib import Path

# ====== CONFIG ======
LABEL_DIR = Path(r"D:\BTL20251\AI\data_kitti\labels")

# Mapping từ class cũ -> class mới
# Car, Van, Truck -> car (0)
# Pedestrian, Person_sitting -> pedestrian (1)
# Cyclist -> cyclist (2)
CLASS_MAPPING = {
    0: 0,  # Car -> car
    1: 0,  # Van -> car
    2: 0,  # Truck -> car
    3: 1,  # Pedestrian -> pedestrian
    4: 1,  # Person_sitting -> pedestrian
    5: 2,  # Cyclist -> cyclist
}

# ====================

label_files = list(LABEL_DIR.rglob("*.txt"))

count_fixed = 0
count_removed = 0

for label_file in label_files:
    new_lines = []
    with open(label_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue

            cls = int(parts[0])
            if cls not in CLASS_MAPPING:
                # bỏ Tram, Misc, DontCare...
                count_removed += 1
                continue

            new_cls = CLASS_MAPPING[cls]
            new_line = " ".join([str(new_cls)] + parts[1:])
            new_lines.append(new_line)

    with open(label_file, "w") as f:
        f.write("\n".join(new_lines))

    count_fixed += 1

print(f"✅ Remap xong {count_fixed} files")
print(f"🗑️  Removed {count_removed} objects (Tram/Misc/...)")
