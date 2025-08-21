import os
import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import tensorflow as tf

os.environ["SM_FRAMEWORK"] = "tf.keras"
import segmentation_models as sm

sm.set_framework('tf.keras')
sm.framework()

PATCH_SIZE = 32
NUM_CLASSES = 17  # 16 clase + 1 index ignorat (0)
USE_PCA = False    # False -> selectează cele mai informative 3 benzi

# Load data
cube = loadmat('Indian_pines_corrected.mat')['indian_pines_corrected']
mask = loadmat('Indian_pines_gt.mat')['indian_pines_gt']
h, w, b = cube.shape

if USE_PCA:
    X = cube.reshape(-1, b)
    X_pca = PCA(n_components=3).fit_transform(X)
    X_pca = (X_pca - X_pca.min()) / (X_pca.max() - X_pca.min())
    X_pca = X_pca.reshape(h, w, 3)
else:
    band_means = cube.mean(axis=(0, 1))
    band_vars = cube.var(axis=(0, 1))
    informativeness = band_means * band_vars
    best_bands = np.argsort(informativeness)[-3:]
    X_pca = cube[:, :, best_bands]
    X_pca = (X_pca - X_pca.min()) / (X_pca.max() - X_pca.min())

# Extract patches with overlap
stride = PATCH_SIZE // 2
image_patches = []
mask_patches = []

for i in range(0, h - PATCH_SIZE + 1, stride):
    for j in range(0, w - PATCH_SIZE + 1, stride):
        img_patch = X_pca[i:i+PATCH_SIZE, j:j+PATCH_SIZE, :]
        mask_patch = mask[i:i+PATCH_SIZE, j:j+PATCH_SIZE]
        if np.any(mask_patch > 0):
            image_patches.append(img_patch)
            mask_patches.append(mask_patch)

X_patches = np.array(image_patches)
y_patches = np.array(mask_patches)[..., np.newaxis].astype(np.int32)

X_train, X_test, y_train, y_test = train_test_split(
    X_patches, y_patches, test_size=0.2, random_state=42)

print(f"Train set: {X_train.shape[0]} patches")
print(f"Test set:  {X_test.shape[0]} patches")

# Build U-Net with EfficientNetB7 backbone
model = sm.Unet(
    backbone_name='efficientnetb7',
    input_shape=(PATCH_SIZE, PATCH_SIZE, 3),
    classes=NUM_CLASSES,
    activation=None
)

def masked_loss(y_true, y_pred):
    y_true = tf.squeeze(y_true, axis=-1)
    mask = tf.cast(tf.not_equal(y_true, 0), tf.float32)
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred, from_logits=True)
    loss *= mask
    return tf.reduce_sum(loss) / tf.reduce_sum(mask)

def masked_accuracy(y_true, y_pred):
    y_true = tf.squeeze(y_true, axis=-1)
    y_pred_labels = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    mask = tf.not_equal(y_true, 0)
    matches = tf.equal(y_true, y_pred_labels)
    return tf.reduce_sum(tf.cast(matches & mask, tf.float32)) / tf.reduce_sum(tf.cast(mask, tf.float32))

model.compile(optimizer='adam', loss=masked_loss, metrics=[masked_accuracy])

history = model.fit(X_train, y_train, batch_size=16, epochs=100,
                    validation_data=(X_test, y_test))
