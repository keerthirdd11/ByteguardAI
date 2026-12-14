"""
Training Scripts for ByteGuard AI Models

This script demonstrates how the CNN, FNN, and RNN models are trained.
The actual training was done separately, but this shows the process.

Note: This is a template showing the training methodology.
Actual training requires:
- Large dataset of PE files (malicious + benign)
- GPU resources for efficient training
- Several hours/days of training time
"""

import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, LSTM
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import os
import json

# Import feature extraction functions (same as used in inference)
import sys
sys.path.append('dm')
from extract_features import extract_img, extract_sequence, extract_imports, grams_extractor, grams_rf, grams_row, normalized_row


# ============================================================================
# DATASET PREPARATION
# ============================================================================

def prepare_dataset(pe_files_dir, labels_file):
    """
    Prepares dataset from raw PE files.
    
    Args:
        pe_files_dir: Directory containing PE files
        labels_file: CSV file with file paths and labels (0=benign, 1=malicious)
    
    Returns:
        Dictionary containing extracted features and labels
    """
    print("Preparing dataset...")
    
    # Load labels
    labels_df = pd.read_csv(labels_file)
    
    # Load feature schemas
    with open('dm/dataset/DataSetFiles/CSVFiles/original/4-grams.csv', 'r') as f:
        grams_columns = f.readline().strip().split(',')
    
    with open('dm/dataset/DataSetFiles/CSVFiles/original/dlls.csv', 'r') as f:
        dlls_columns = f.readline().strip().split(',')[1:]  # Skip 'id' column
    
    with open('dm/dataset/DataSetFiles/CSVFiles/original/functions.csv', 'r') as f:
        functions_columns = f.readline().strip().split(',')[1:]  # Skip 'id' column
    
    byte_images_list = []
    sequences_list = []
    imports_list = []
    grams_list = []
    labels_list = []
    
    for idx, row in labels_df.iterrows():
        file_path = os.path.join(pe_files_dir, row['filename'])
        label = row['label']
        
        if not os.path.exists(file_path):
            continue
        
        print(f"Processing {idx+1}/{len(labels_df)}: {row['filename']}")
        
        try:
            # Extract byte-images
            imgs = extract_img(file_path)
            if imgs is not None and len(imgs) > 0:
                byte_images_list.append(imgs)
            else:
                continue
            
            # Extract sequences
            seq = extract_sequence(file_path)
            if seq is not None and len(seq) > 0:
                sequences_list.append(seq)
            else:
                continue
            
            # Extract imports
            imports = extract_imports(file_path, dlls_columns, functions_columns)
            if isinstance(imports, list):
                imports_list.append(imports)
            else:
                continue
            
            # Extract 4-grams
            grams_freq = grams_extractor(file_path, grams_columns[1:])  # Skip 'id' column
            grams_freq = grams_rf(grams_freq)
            grams_row_data = grams_row(grams_freq, grams_columns[1:])
            grams_normalized = normalized_row(grams_row_data)
            grams_list.append(grams_normalized.flatten())
            
            labels_list.append(label)
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue
    
    # Convert to numpy arrays
    # Note: Variable-length sequences need padding/truncation
    max_sequences = max(len(s) for s in sequences_list)
    
    return {
        'byte_images': np.array(byte_images_list),
        'sequences': sequences_list,  # Variable length, needs padding
        'imports': np.array(imports_list),
        'grams': np.array(grams_list),
        'labels': np.array(labels_list)
    }


# ============================================================================
# CNN MODEL TRAINING
# ============================================================================

def build_cnn_model():
    """Builds CNN architecture for byte-image classification."""
    model = Sequential([
        # First convolutional block
        Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
        MaxPooling2D(2, 2),
        
        # Second convolutional block
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        # Third convolutional block
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        # Flatten and dense layers
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')  # Binary classification
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model


def train_cnn(byte_images, labels, epochs=50, batch_size=32):
    """
    Trains CNN model on byte-images.
    
    Args:
        byte_images: List of numpy arrays, each containing multiple 64x64 images
        labels: Binary labels (0=benign, 1=malicious)
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    print("Training CNN model...")
    
    # Flatten byte_images: (num_samples, num_images_per_sample, 64, 64, 1)
    # We need to create one label per image, or use average pooling
    # For simplicity, we'll use the mean prediction per sample
    
    # Expand dataset: create one entry per image
    X_train = []
    y_train = []
    
    for imgs, label in zip(byte_images, labels):
        for img in imgs:
            X_train.append(img)
            y_train.append(label)
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    # Train/test split
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # Build model
    model = build_cnn_model()
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        'dm/models/Core/cnn64.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    # Train
    history = model.fit(
        X_train_split, y_train_split,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=[checkpoint, early_stop],
        verbose=1
    )
    
    print("CNN training completed!")
    return model, history


# ============================================================================
# FNN MODEL TRAINING (with Encoder)
# ============================================================================

def build_encoder(input_dim, encoded_dim=1024):
    """Builds encoder for dimensionality reduction."""
    model = Sequential([
        Dense(2048, activation='relu', input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(1536, activation='relu'),
        Dropout(0.3),
        Dense(encoded_dim, activation='relu')  # Encoded representation
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    return model


def build_fnn_model(input_dim=1024):
    """Builds FNN classifier for imports."""
    model = Sequential([
        Dense(512, activation='relu', input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model


def train_fnn(imports, labels, epochs=50, batch_size=64):
    """
    Trains FNN model on imports (with encoder training first).
    
    Args:
        imports: Import vectors (6709 dimensions)
        labels: Binary labels
        epochs: Number of training epochs
        batch_size: Batch size
    """
    print("Training FNN model (with encoder)...")
    
    imports = np.array(imports)
    labels = np.array(labels)
    
    # Train/test split
    X_train, X_val, y_train, y_val = train_test_split(
        imports, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    # Step 1: Train encoder (autoencoder)
    print("Step 1: Training encoder...")
    encoder = build_encoder(input_dim=imports.shape[1], encoded_dim=1024)
    
    encoder_checkpoint = ModelCheckpoint(
        'dm/models/encoders/dllf_encoder_part_0.h5',
        monitor='val_loss',
        save_best_only=True,
        verbose=1
    )
    
    encoder.fit(
        X_train, X_train,  # Autoencoder: input = target
        epochs=100,
        batch_size=batch_size,
        validation_data=(X_val, X_val),
        callbacks=[encoder_checkpoint],
        verbose=1
    )
    
    # Step 2: Encode imports
    print("Step 2: Encoding imports...")
    encoded_X_train = encoder.predict(X_train)
    encoded_X_val = encoder.predict(X_val)
    
    # Step 3: Train classifier on encoded features
    print("Step 3: Training classifier...")
    classifier = build_fnn_model(input_dim=1024)
    
    classifier_checkpoint = ModelCheckpoint(
        'dm/models/Core/func_dll_fnn.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    classifier.fit(
        encoded_X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(encoded_X_val, y_val),
        callbacks=[classifier_checkpoint, early_stop],
        verbose=1
    )
    
    print("FNN training completed!")
    return encoder, classifier


# ============================================================================
# RNN MODEL TRAINING
# ============================================================================

def pad_sequences(sequences, max_length=128, num_features=49):
    """
    Pads sequences to fixed length.
    
    Args:
        sequences: List of variable-length sequences
        max_length: Maximum sequence length
        num_features: Number of features per timestep (49 instruction categories)
    """
    padded = []
    for seq in sequences:
        # seq shape: (num_windows, 128, 49)
        # We'll use the first window or average multiple windows
        if len(seq) > 0:
            # Use first window, or average if multiple windows
            if len(seq) == 1:
                padded.append(seq[0])
            else:
                # Average across windows
                avg_seq = np.mean(seq, axis=0)
                padded.append(avg_seq)
        else:
            # Zero padding
            padded.append(np.zeros((max_length, num_features)))
    
    return np.array(padded)


def build_rnn_model(sequence_length=128, num_features=49):
    """Builds RNN/LSTM model for sequence classification."""
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(sequence_length, num_features)),
        Dropout(0.3),
        LSTM(64, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model


def train_rnn(sequences, labels, epochs=50, batch_size=32):
    """
    Trains RNN model on instruction sequences.
    
    Args:
        sequences: List of sequence arrays (variable length)
        labels: Binary labels
        epochs: Number of training epochs
        batch_size: Batch size
    """
    print("Training RNN model...")
    
    # Pad sequences to fixed length
    X_train = pad_sequences(sequences)
    y_train = np.array(labels)
    
    # Train/test split
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # Build model
    model = build_rnn_model()
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        'dm/models/Core/sequencer.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    # Train
    history = model.fit(
        X_train_split, y_train_split,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=[checkpoint, early_stop],
        verbose=1
    )
    
    print("RNN training completed!")
    return model, history


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def main():
    """
    Main training pipeline.
    
    Note: This is a template. Actual training requires:
    1. Large dataset of PE files
    2. Labels CSV file
    3. GPU resources
    4. Several hours/days of computation
    """
    
    # Configuration
    PE_FILES_DIR = "path/to/pe/files"  # Update with actual path
    LABELS_FILE = "path/to/labels.csv"  # CSV with columns: filename, label
    
    print("=" * 60)
    print("ByteGuard AI - Model Training Pipeline")
    print("=" * 60)
    
    # Step 1: Prepare dataset
    print("\n[Step 1] Preparing dataset...")
    dataset = prepare_dataset(PE_FILES_DIR, LABELS_FILE)
    
    print(f"Dataset prepared:")
    print(f"  - Byte-images: {len(dataset['byte_images'])} samples")
    print(f"  - Sequences: {len(dataset['sequences'])} samples")
    print(f"  - Imports: {len(dataset['imports'])} samples")
    print(f"  - Labels: {len(dataset['labels'])} samples")
    
    # Step 2: Train CNN
    print("\n[Step 2] Training CNN...")
    cnn_model, cnn_history = train_cnn(
        dataset['byte_images'],
        dataset['labels'],
        epochs=50,
        batch_size=32
    )
    
    # Step 3: Train FNN (with encoder)
    print("\n[Step 3] Training FNN...")
    encoder, fnn_model = train_fnn(
        dataset['imports'],
        dataset['labels'],
        epochs=50,
        batch_size=64
    )
    
    # Step 4: Train RNN
    print("\n[Step 4] Training RNN...")
    rnn_model, rnn_history = train_rnn(
        dataset['sequences'],
        dataset['labels'],
        epochs=50,
        batch_size=32
    )
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    print("\nTrained models saved to:")
    print("  - dm/models/Core/cnn64.h5")
    print("  - dm/models/Core/func_dll_fnn.h5")
    print("  - dm/models/Core/sequencer.h5")
    print("  - dm/models/encoders/dllf_encoder_part_0.h5")


if __name__ == "__main__":
    # Uncomment to run training (requires dataset)
    # main()
    
    print("Training script template loaded.")
    print("To train models:")
    print("1. Prepare dataset of PE files with labels")
    print("2. Update PE_FILES_DIR and LABELS_FILE paths")
    print("3. Uncomment main() call")
    print("4. Run: python train_models.py")

