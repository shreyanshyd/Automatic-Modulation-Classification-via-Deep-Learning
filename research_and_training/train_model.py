import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

print("1. Loading Data...")
X = np.load('X_data.npy')  
y = np.load('Y_labels.npy')

# --- PREPROCESSING ---
print("2. Preprocessing Data...")
# Neural networks expect channels at the end: (147000, 128, 2) instead of (147000, 2, 128)
X = np.transpose(X, (0, 2, 1)) 

# Convert integer labels to one-hot encoding
y_categorical = to_categorical(y, num_classes=7)

# Split into Train (80%) and Validation/Test (20%)
X_train, X_temp, y_train, y_temp = train_test_split(X, y_categorical, test_size=0.2, random_state=42, stratify=y)
# Split the remaining 20% into Validation (10%) and Test (10%)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print(f"Training shapes: X={X_train.shape}, y={y_train.shape}")


# --- UPGRADED DEEP CNN ARCHITECTURE ---
print("3. Building Upgraded Deep CNN Architecture...")
model = Sequential([
    # Block 1: Catching the raw high-frequency changes
    Conv1D(filters=64, kernel_size=3, padding='same', activation='relu', input_shape=(128, 2)),
    BatchNormalization(),
    Conv1D(filters=64, kernel_size=3, padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    
    # Block 2: Finding phase and amplitude patterns
    Conv1D(filters=128, kernel_size=3, padding='same', activation='relu'),
    BatchNormalization(),
    Conv1D(filters=128, kernel_size=3, padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    
    # Block 3: Deep feature extraction for QAM differentiation
    Conv1D(filters=256, kernel_size=3, padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    
    # The Decision Maker
    Flatten(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5), # Prevents memorization of the noise
    
    # Output Layer: 7 neurons for 7 modulation schemes
    Dense(7, activation='softmax')
])

model.compile(optimizer='adam', 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

model.summary()

# --- TRAINING ---
print("4. Starting Training...")
# EarlyStopping will stop training if the model stops improving, saving time.
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=30,           # Maximum number of sweeps through the dataset
    batch_size=128,      # How many frames to look at before updating weights
    validation_data=(X_val, y_val),
    callbacks=[early_stop]
)

print("\nTraining Complete! Saving upgraded model...")
model.save('amc_deep_cnn_model.h5')
print("Model saved as 'amc_deep_cnn_model.h5'.")