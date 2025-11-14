import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
import os

def create_sample_model():
    """Create a sample retinal disease classifier"""
    print("Creating sample model based on ResNet50...")
    
    # Load pre-trained ResNet50 (without top layer)
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Add custom classification layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(2, activation='softmax')(x)  # Binary: Healthy vs Diseased
    
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    model.save('models/retinal_model.h5')
    print("✅ Model saved to models/retinal_model.h5")

if __name__ == "__main__":
    create_sample_model()
