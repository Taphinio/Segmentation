import tensorflow as tf
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

def _apply_pca(cube, b, n_components=3):
    X = cube.reshape(-1, b)
    X = PCA(n_components=n_components).fit_transform(X)
    return (X - X.min()) / (X.max() - X.min())

def _select_top_bands(cube, b, top_k=3):
    band_variances = cube.reshape(-1, b).var(axis=0)
    top_indices = np.argsort(band_variances)[-top_k:]
    top_indices = top_indices[np.argsort(band_variances[top_indices])[::-1]]
    X_selected = cube[:, :, top_indices]
    return (X_selected - X_selected.min()) / (X_selected.max() - X_selected.min())

def _extract_patches(X, mask, patch_size, stride):
    h, w, _ = X.shape
    image_patches, mask_patches = [], []
    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            img_patch = X[i:i+patch_size, j:j+patch_size, :]
            mask_patch = mask[i:i+patch_size, j:j+patch_size]
            if np.any(mask_patch > 0):
                image_patches.append(img_patch)
                mask_patches.append(mask_patch)
    X_patches = np.array(image_patches)
    y_patches = np.array(mask_patches)[..., np.newaxis].astype(np.int32)
    return X_patches, y_patches

def prepare_data(cube, mask, patch_size, stride, use_pca=True):
    h, w, b = cube.shape
    X = _apply_pca(cube, b) if use_pca else _select_top_bands(cube, b)
    X = X.reshape(h, w, 3)
    X_patches, y_patches = _extract_patches(X, mask, patch_size, stride)
    return train_test_split(X_patches, y_patches, test_size=0.2, random_state=42)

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