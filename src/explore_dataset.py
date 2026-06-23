import os

dataset_path = "dataset"

classes = sorted(os.listdir(dataset_path))

print("=" * 50)
print("Jumlah kelas:", len(classes))
print("=" * 50)

total = 0

for cls in classes:
    path = os.path.join(dataset_path, cls)

    if os.path.isdir(path):
        count = len(os.listdir(path))
        total += count

        print(f"{cls:15} : {count} gambar")

print("=" * 50)
print("Total gambar:", total)
print("=" * 50)