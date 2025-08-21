import numpy as np
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers

PATCH_SIZE = 7
NUM_CLASSES = 17
PADDING = PATCH_SIZE // 2

cube = loadmat('Indian_pines_corrected.mat')['indian_pines_corrected']
mask = loadmat('Indian_pines_gt.mat')['indian_pines_gt']
h, w, b = cube.shape
X = cube
y = mask.flatten()

X_padded = np.pad(X, ((PADDING, PADDING), (PADDING, PADDING), (0, 0)), mode='reflect')

X_patches = []
y_labels = []
for idx in np.argwhere(y > 0):
    i, j = divmod(idx[0], w)
    patch = X_padded[i:i+PATCH_SIZE, j:j+PATCH_SIZE, :]
    X_patches.append(patch)
    y_labels.append(mask[i, j])
X_patches = np.array(X_patches)
y_labels = np.array(y_labels)

X_reshaped = X_patches.reshape(-1, b)
X_pca = PCA(n_components=3).fit_transform(X_reshaped)
X_pca = (X_pca - X_pca.min()) / (X_pca.max() - X_pca.min())
X_pca = X_pca.reshape(-1, PATCH_SIZE, PATCH_SIZE, 3)

X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y_labels, test_size=0.2, stratify=y_labels, random_state=42)

def build_model(input_shape, num_classes):
    inputs = tf.keras.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(inputs)
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes)(x)
    return tf.keras.Model(inputs, outputs)

model = build_model((PATCH_SIZE, PATCH_SIZE, 3), NUM_CLASSES)

def masked_loss(y_true, y_pred):
    return tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred, from_logits=True)

def masked_accuracy(y_true, y_pred):
    y_true = tf.cast(y_true, tf.int32)
    preds = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    return tf.reduce_mean(tf.cast(tf.equal(y_true, preds), tf.float32))

model.compile(optimizer='adam', loss=masked_loss, metrics=[masked_accuracy])

model.fit(X_train, y_train, batch_size=64, epochs=500, validation_data=(X_test, y_test))

model.evaluate(X_test, y_test)

#Epoch 500 --> Accuracy 0.9635

