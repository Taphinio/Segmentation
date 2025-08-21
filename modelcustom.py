import tensorflow as tf
from tensorflow.keras import layers, models
from scipy.io import loadmat
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import numpy as np

# 1. Load and filter valid pixels
cube = loadmat('PaviaU.mat')['paviaU']
mask = loadmat('PaviaU_gt.mat')['paviaU_gt']
h, w, b = cube.shape
X = cube.reshape(-1, b)
y = mask.flatten()

valid_idx = y > 0
X_valid = X[valid_idx]
y_valid = y[valid_idx]

# 2. PCA + normalize
X_valid = PCA(n_components=3).fit_transform(X_valid)
X_valid = (X_valid - X_valid.min()) / (X_valid.max() - X_valid.min())

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_valid, y_valid, test_size=0.2, stratify=y_valid, random_state=42)

X_train = X_train.reshape(-1, 1, 1, 3)
X_test = X_test.reshape(-1, 1, 1, 3)
y_train = y_train.reshape(-1, 1, 1, 1)
y_test = y_test.reshape(-1, 1, 1, 1)

# 4. Model
def build_model(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 1, activation='relu')(inputs)
    x = layers.Conv2D(64, 1, activation='relu')(x)
    outputs = layers.Conv2D(num_classes, 1)(x)
    return models.Model(inputs, outputs)

model = build_model((1, 1, 3), num_classes=10)

# 5. Correct loss and accuracy
def masked_loss(y_true, y_pred):
    y_true = tf.squeeze(y_true, axis=[1, 2, 3])  # (batch,)
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred[:, 0, 0, :], from_logits=True)
    return tf.reduce_mean(loss)

def masked_accuracy(y_true, y_pred):
    y_true = tf.squeeze(y_true, axis=[1, 2, 3])  # (batch,)
    y_true = tf.cast(y_true, tf.int32)
    y_pred_labels = tf.argmax(y_pred[:, 0, 0, :], axis=-1, output_type=tf.int32)
    matches = tf.equal(y_true, y_pred_labels)
    return tf.reduce_mean(tf.cast(matches, tf.float32))

model.compile(optimizer='adam', loss=masked_loss, metrics=[masked_accuracy])

# 6. Train with real accuracy
for epoch in range(1, 1001):
    history = model.fit(X_train, y_train, batch_size=512, epochs=1, verbose=0)
    train_acc = history.history['masked_accuracy'][0]
    test_metrics = model.evaluate(X_test, y_test, batch_size=512, verbose=0)
    test_acc = test_metrics[1]
    print(f"Epoch {epoch:3d} - Train Acc: {train_acc:.4f} - Test Acc: {test_acc:.4f}")
