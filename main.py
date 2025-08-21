import os
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)
from scipy.io import loadmat
from utils import *
os.environ["SM_FRAMEWORK"] = "tf.keras"
import segmentation_models as sm

import tensorflow as tf
from tensorflow import keras
import keras_cv_attention_models as kcvam

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("Memory growth set for GPU")
    except RuntimeError as e:
        print(e)

PATCH_SIZE = 32
STRIDE = 16
EPOCHS = 20
BATCH_SIZE = 16

DATASETS = {
    "Pavia University": (
        loadmat('PaviaU.mat')['paviaU'],
        loadmat('PaviaU_gt.mat')['paviaU_gt'],
        14
    ),
    "Indian Pines": (
        loadmat('Indian_pines_corrected.mat')['indian_pines_corrected'],
        loadmat('Indian_pines_gt.mat')['indian_pines_gt'],
        10
    ),
    "Kenedy": (
        loadmat('KSC.mat')['KSC'],
        loadmat('KSC_gt.mat')['KSC_gt'],
        17
    )
}

def build_mobilevit(input_shape, num_classes):
    base_model = kcvam.mobilevit(input_shape=input_shape, include_top=False, pretrained="imagenet")
    x = base_model.output
    x = keras.layers.Conv2D(num_classes, (1, 1), activation=None)(x)
    x = keras.layers.UpSampling2D(size=(input_shape[0] // x.shape[1], input_shape[1] // x.shape[2]), interpolation='bilinear')(x)
    model = keras.Model(inputs=base_model.input, outputs=x)
    return model

def train_one_dataset(name, use_pca, model_type):
    cube, mask, num_classes = DATASETS[name]

    print(f"\nDataset {name} with{'out' if not use_pca else ''} PCA")
    print(f"Using model: {model_type}\n")

    X_train, X_test, y_train, y_test = prepare_data(
        cube, mask, PATCH_SIZE, STRIDE, use_pca
    )

    print(1)
    if model_type == "unet":
        model = sm.Unet(
            backbone_name='efficientnetb7',
            input_shape=(PATCH_SIZE, PATCH_SIZE, 3),
            classes=num_classes,
            activation=None
        )
    elif model_type == "mobilevit":
        model = build_mobilevit(input_shape=(PATCH_SIZE, PATCH_SIZE, 3), num_classes=num_classes)
    else:
        raise ValueError("Unknown model type.")
    print(2)

    model.compile(
        optimizer='adam',
        loss=masked_loss,
        metrics=[masked_accuracy]
    )

    model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test)
    )

if __name__ == "__main__":
    models = [ "mobilevit"]
    for model_name in models:
        train_one_dataset("Pavia University", True, model_type=model_name)
