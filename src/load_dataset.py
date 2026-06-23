import tensorflow as tf

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42

dataset_path = "dataset"

train_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    dataset_path,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names

print("\nNama kelas:")
for cls in class_names:
    print("-", cls)

print("\nJumlah kelas:", len(class_names))