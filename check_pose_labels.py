from preprocessing.temporal_dataset import TinyStreamTemporalDataset

dataset = TinyStreamTemporalDataset(".")

rotation_only = 0
translating = 0
invalid = 0
max_magnitude = 0.0

for i in range(len(dataset)):
    sample = dataset[i]

    magnitude = sample["translation_magnitude"].item()
    direction_mask = sample["direction_mask"].item()
    pose_mask = sample["pose_mask"].item()

    if pose_mask != 1:
        invalid += 1
        continue

    if direction_mask == 0:
        rotation_only += 1
    else:
        translating += 1

    max_magnitude = max(max_magnitude, magnitude)

print("Total windows:", len(dataset))
print("Rotation-only windows:", rotation_only)
print("Translating windows:", translating)
print("Invalid pose pairs:", invalid)
print("Maximum translation magnitude:", max_magnitude)