# filepath: /home/honey/ai-retinal-predictor/train_model.py
import os
import sys
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB3, ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout,
    BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping,
    ReduceLROnPlateau, TensorBoard
)
import warnings
warnings.filterwarnings('ignore')

# Robust ImageDataGenerator import (works across TF versions)
try:
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except Exception:
    try:
        from keras.preprocessing.image import ImageDataGenerator
    except Exception:
        from keras.src.legacy.preprocessing.image import ImageDataGenerator

print("=" * 60)
print("🚀 APTOS Diabetic Retinopathy Model Training")
print("=" * 60)

# ========================
# CONFIGURATION
# ========================

CONFIG = {
    'IMG_SIZE': 224,
    'BATCH_SIZE': 16,
    'EPOCHS': 30,
    'LEARNING_RATE': 1e-4,
    'TRAIN_SPLIT': 0.85,
    'BINARY_CLASSIFICATION': True,  # True => Healthy vs Diseased; False => 5-class
    'NUM_CLASSES': 5,  # For multi-class (0-4). Ignored when BINARY_CLASSIFICATION=True
    'BASE_MODEL': 'EfficientNetB3',  # or 'ResNet50'
}

PATHS = {
    'DATASET_DIR': 'dataset',
    'TRAIN_CSV': 'dataset/train.csv',
    'TRAIN_IMAGES': 'dataset/train_images',
    'MODEL_SAVE': 'models/aptos_retinal_model.h5',
    'BEST_MODEL': 'models/best_aptos_model.h5',
    'LOGS_DIR': 'logs',
}

# Auto-detect / fix TRAIN_IMAGES if the expected folder is missing
if not os.path.isdir(PATHS['TRAIN_IMAGES']):
    candidates = [
        os.path.join(PATHS['DATASET_DIR'], 'organized'),
        os.path.join(PATHS['DATASET_DIR'], 'train_images'),
        os.path.join(PATHS['DATASET_DIR'], 'train'),
        os.path.join(PATHS['DATASET_DIR'], 'images'),
        os.path.join(PATHS['DATASET_DIR'], 'train_images', 'organized'),
    ]
    found = None
    for cand in candidates:
        if os.path.isdir(cand):
            found = cand
            break
    if found:
        print(f"ℹ️  '{PATHS['TRAIN_IMAGES']}' not found — using '{found}'")
        PATHS['TRAIN_IMAGES'] = found
    else:
        print(f"❗ ERROR: No images directory found under '{PATHS['DATASET_DIR']}'.")
        print("Place your images in 'dataset/train_images' or 'dataset/organized', or create a symlink:")
        print("  ln -s $(pwd)/dataset/organized dataset/train_images")
        sys.exit(1)

# Ensure CSV exists
if not os.path.isfile(PATHS['TRAIN_CSV']):
    print(f"❗ ERROR: Training CSV not found at '{PATHS['TRAIN_CSV']}'")
    sys.exit(1)

# Create necessary directories
os.makedirs('models', exist_ok=True)
os.makedirs(PATHS['LOGS_DIR'], exist_ok=True)


# ========================
# DATA LOADING & PREPROCESSING
# ========================

def load_and_prepare_data():
    """Load APTOS dataset and prepare for training"""
    print("\n📂 Loading dataset...")

    # Load CSV
    df = pd.read_csv(PATHS['TRAIN_CSV'])
    print(f"✅ Loaded {len(df)} rows from CSV")
    print(f"\nClass Distribution (original):")
    print(df['diagnosis'].value_counts().sort_index())

    # Keep numeric label as 'diagnosis_num' for class weight calculations / logic
    df['diagnosis_num'] = df['diagnosis'].astype(int)

    # Convert to binary if needed
    if CONFIG['BINARY_CLASSIFICATION']:
        # 0 = Healthy, 1-4 = Diseased
        df['diagnosis_num'] = (df['diagnosis_num'] > 0).astype(int)
        print(f"\n📊 Binary Classification:")
        print(f"  Healthy (0): {(df['diagnosis_num'] == 0).sum()}")
        print(f"  Diseased (1): {(df['diagnosis_num'] == 1).sum()}")

    # Add filepaths (png confirmed)
    df['filepath'] = df['id_code'].apply(
        lambda x: os.path.join(PATHS['TRAIN_IMAGES'], f"{x}.png")
    )

    # Verify files exist
    df['exists'] = df['filepath'].apply(os.path.exists)
    missing = (~df['exists']).sum()
    if missing > 0:
        print(f"⚠️  Warning: {missing} images not found; they will be ignored")
        df = df[df['exists']].copy()

    print(f"✅ {len(df)} images ready for training\n")
    return df


def preprocess_image(image_path, img_size=224):
    """Load and preprocess a single image"""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found or unreadable: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = crop_to_circle(img)
    img = cv2.resize(img, (img_size, img_size))
    img = img.astype(np.float32) / 255.0
    return img


def crop_to_circle(img, sigmaX=10):
    """Crop retinal image to circular region"""
    if img is None or img.size == 0:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), sigmaX)
    _, thresh = cv2.threshold(blur, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w > 10 and h > 10:
            img = img[y:y + h, x:x + w]
    return img


# ========================
# DATA GENERATORS
# ========================

def create_data_generators(df):
    """
    Prepares dataframe for flow_from_dataframe and returns train/val generators.

    Important notes:
    - Keras' flow_from_dataframe expects y_col values to be strings (for binary
      class_mode='binary' and categorical class_mode='categorical').
    - We keep numeric labels in 'diagnosis_num' for class weights and other logic.
    """

    # Work on a copy to avoid side-effects
    df = df.copy()

    # Create string labels depending on binary vs multi-class
    if CONFIG['BINARY_CLASSIFICATION']:
        # Map 0 -> Healthy, 1 -> Diseased
        df['diagnosis_str'] = df['diagnosis_num'].map({0: 'Healthy', 1: 'Diseased'})
        y_col = 'diagnosis_str'
        class_mode = 'binary'
    else:
        # Multi-class mapping (0-4)
        diagnosis_map = {
            0: "Healthy",
            1: "Mild",
            2: "Moderate",
            3: "Severe",
            4: "Proliferative"
        }
        # If original CSV had the 0-4 numbers, make sure we map them
        # Use diagnosis_num if it still holds original numbers; assume original CSV used 0-4
        df['diagnosis_str'] = df['diagnosis'].map(diagnosis_map) if 'diagnosis' in df.columns else df['diagnosis_num'].map(diagnosis_map)
        y_col = 'diagnosis_str'
        class_mode = 'categorical'

    # Standardize path column used by generator
    if 'path' not in df.columns:
        if 'filepath' in df.columns:
            df['path'] = df['filepath']
        elif 'filepath' not in df.columns and 'id_code' in df.columns:
            df['path'] = df['id_code'].apply(lambda x: os.path.join(PATHS['TRAIN_IMAGES'], f"{x}.png"))
        else:
            raise ValueError("No valid image path column found (need 'filepath' or 'id_code').")

    # Create train/val split if missing, stratify using diagnosis_str to keep balance
    if 'split' not in df.columns:
        print("🔄 'split' column not found — creating train/val split automatically...")
        train_df, val_df = train_test_split(
            df,
            test_size=1 - CONFIG['TRAIN_SPLIT'],
            random_state=42,
            shuffle=True,
            stratify=df[y_col]
        )
        train_df['split'] = 'train'
        val_df['split'] = 'val'
        df = pd.concat([train_df, val_df], ignore_index=True)
    else:
        train_df = df[df['split'] == 'train']
        val_df = df[df['split'] == 'val']

    print(f"📊 Training samples: {len(train_df)}")
    print(f"📊 Validation samples: {len(val_df)}")

    # Data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    # Build generators; ensure target_size and batch_size come from CONFIG
    train_generator = train_datagen.flow_from_dataframe(
        train_df,
        x_col='path',
        y_col=y_col,
        target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
        batch_size=CONFIG['BATCH_SIZE'],
        class_mode=class_mode,
        shuffle=True
    )

    val_generator = val_datagen.flow_from_dataframe(
        val_df,
        x_col='path',
        y_col=y_col,
        target_size=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE']),
        batch_size=CONFIG['BATCH_SIZE'],
        class_mode=class_mode,
        shuffle=False
    )

    # Return generators and train_df (with numeric label column)
    return train_generator, val_generator, train_df


# ========================
# MODEL ARCHITECTURE
# ========================

def build_model():
    """Build transfer learning model"""

    print("\n🏗️  Building model...")
    print(f"  Base: {CONFIG['BASE_MODEL']}")
    print(f"  Input size: {CONFIG['IMG_SIZE']}x{CONFIG['IMG_SIZE']}")

    # Input
    input_layer = Input(shape=(CONFIG['IMG_SIZE'], CONFIG['IMG_SIZE'], 3))

    # Base model
    if CONFIG['BASE_MODEL'] == 'EfficientNetB3':
        base_model = EfficientNetB3(
            include_top=False,
            weights='imagenet',
            input_tensor=input_layer
        )
    else:  # ResNet50
        base_model = ResNet50(
            include_top=False,
            weights='imagenet',
            input_tensor=input_layer
        )

    # Freeze base model initially
    base_model.trainable = False

    # Add custom layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)

    # Output layer depending on binary vs multi-class
    if CONFIG['BINARY_CLASSIFICATION']:
        output = Dense(1, activation='sigmoid')(x)
        loss = "binary_crossentropy"
        metrics = ['accuracy', tf.keras.metrics.AUC(name='auc')]
    else:
        output = Dense(CONFIG['NUM_CLASSES'], activation='softmax')(x)
        loss = "categorical_crossentropy"
        metrics = ['accuracy']

    # Create model
    model = Model(inputs=input_layer, outputs=output)

    # Compile
    model.compile(
        optimizer=Adam(learning_rate=CONFIG['LEARNING_RATE']),
        loss=loss,
        metrics=metrics
    )

    print(f"✅ Model built successfully")
    print(f"  Total parameters: {model.count_params():,}")

    return model


# ========================
# CALLBACKS
# ========================

def get_callbacks():
    """Setup training callbacks"""
    callbacks = [
        ModelCheckpoint(
            PATHS['BEST_MODEL'],
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(
            log_dir=PATHS['LOGS_DIR'],
            histogram_freq=1
        )
    ]
    return callbacks


# ========================
# TRAINING
# ========================

def train_model(model, train_gen, val_gen, train_df):
    """Train the model"""
    print("\n🎓 Starting training...\n")

    # Calculate class weights for imbalanced data (use numeric labels)
    class_weights_map = None
    if CONFIG['BINARY_CLASSIFICATION']:
        # train_df should have 'diagnosis_num' numeric 0/1
        classes = np.unique(train_df['diagnosis_num'])
        weights = class_weight.compute_class_weight('balanced', classes=classes, y=train_df['diagnosis_num'])
        class_weights_map = {int(c): float(w) for c, w in zip(classes, weights)}
        print(f"Class weights: {class_weights_map}\n")
    else:
        # For categorical, compute weights using original numeric labels (0..4) if available
        if 'diagnosis_num' in train_df.columns:
            classes = np.unique(train_df['diagnosis_num'])
            weights = class_weight.compute_class_weight('balanced', classes=classes, y=train_df['diagnosis_num'])
            class_weights_map = {int(c): float(w) for c, w in zip(classes, weights)}
            print(f"Class weights: {class_weights_map}\n")

    # Fit
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=CONFIG['EPOCHS'],
        callbacks=get_callbacks(),
        class_weight=class_weights_map,
        verbose=1
    )

    return history


# ========================
# FINE-TUNING
# ========================

def fine_tune_model(model, train_gen, val_gen):
    """Unfreeze and fine-tune the model"""
    print("\n🔧 Fine-tuning model...")

    # Unfreeze backbone
    try:
        base = None
        for layer in model.layers:
            if 'efficientnet' in layer.name.lower() or 'resnet' in layer.name.lower():
                base = layer
                break
        # fallback: unfreeze whole model
        model.trainable = True
        print("✅ Unfrozen all layers for fine-tuning")
    except Exception:
        model.trainable = True
        print("⚠️ Could not selectively unfreeze; unfreezing entire model")

    # Recompile with lower learning rate
    model.compile(
        optimizer=Adam(learning_rate=CONFIG['LEARNING_RATE'] / 10),
        loss='binary_crossentropy' if CONFIG['BINARY_CLASSIFICATION'] else 'categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')] if CONFIG['BINARY_CLASSIFICATION'] else ['accuracy']
    )

    print(f"  Training with LR: {CONFIG['LEARNING_RATE'] / 10}")

    history_fine = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=10,
        callbacks=get_callbacks(),
        verbose=1
    )

    return history_fine


# ========================
# VISUALIZATION
# ========================

def plot_training_history(history, history_fine=None):
    """Plot training metrics"""
    print("\n📊 Plotting training history...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Loss
    axes[0].plot(history.history['loss'], label='Train Loss')
    axes[0].plot(history.history['val_loss'], label='Val Loss')
    if history_fine:
        offset = len(history.history['loss'])
        axes[0].plot(range(offset, offset + len(history_fine.history['loss'])),
                     history_fine.history['loss'], label='Train Loss (Fine-tune)', linestyle='--')
        axes[0].plot(range(offset, offset + len(history_fine.history['val_loss'])),
                     history_fine.history['val_loss'], label='Val Loss (Fine-tune)', linestyle='--')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    acc_key = 'accuracy' if 'accuracy' in history.history else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history.history else 'val_acc'
    axes[1].plot(history.history[acc_key], label='Train Acc')
    axes[1].plot(history.history[val_acc_key], label='Val Acc')
    if history_fine:
        axes[1].plot(range(offset, offset + len(history_fine.history[acc_key])),
                     history_fine.history[acc_key], label='Train Acc (Fine-tune)', linestyle='--')
        axes[1].plot(range(offset, offset + len(history_fine.history[val_acc_key])),
                     history_fine.history[val_acc_key], label='Val Acc (Fine-tune)', linestyle='--')
    axes[1].set_title('Model Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('models/training_history.png', dpi=150, bbox_inches='tight')
    print("✅ Saved training plots to models/training_history.png")
    plt.close()


# ========================
# MAIN EXECUTION
# ========================

def main():
    """Main training pipeline"""

    # Check GPU
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✅ GPU available: {len(gpus)} device(s)")
        for gpu in gpus:
            print(f"   {gpu}")
    else:
        print("⚠️  No GPU found. Training on CPU (will be slower)")

    # Load data
    df = load_and_prepare_data()

    # Create generators
    train_gen, val_gen, train_df = create_data_generators(df)

    # Build model
    model = build_model()

    # Train
    history = train_model(model, train_gen, val_gen, train_df)

    # Fine-tune (optional but recommended)
    print("\n" + "=" * 60)
    try:
        response = input("Do you want to fine-tune the model? (y/n): ")
    except Exception:
        response = 'n'
    history_fine = None
    if response.lower() == 'y':
        history_fine = fine_tune_model(model, train_gen, val_gen)

    # Save final model
    model.save(PATHS['MODEL_SAVE'])
    print(f"\n✅ Final model saved to {PATHS['MODEL_SAVE']}")

    # Plot results
    plot_training_history(history, history_fine)

    print("\n" + "=" * 60)
    print("🎉 Training completed successfully!")
    print("=" * 60)
    print(f"\nModel files:")
    print(f"  Best model: {PATHS['BEST_MODEL']}")
    print(f"  Final model: {PATHS['MODEL_SAVE']}")
    print(f"  Training plots: models/training_history.png")
    print(f"\nTo use in your app, update MODEL_PATH in model_utils.py to:")
    print(f"  MODEL_PATH = '{PATHS['BEST_MODEL']}'")


if __name__ == "__main__":
    main()
