import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("1. Loading Data, Labels, and SNR...")
X = np.load('X_data.npy')
y = np.load('Y_labels.npy')
snr = np.load('SNR_labels.npy')

# Transpose X just like we did in training
X = np.transpose(X, (0, 2, 1))
y_categorical = to_categorical(y, num_classes=7)

# We must split the data the EXACT same way as training (using random_state=42)
# so the test set only contains frames the model has never seen.
X_train, X_temp, y_train, y_temp, snr_train, snr_temp = train_test_split(
    X, y_categorical, snr, test_size=0.2, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test, snr_val, snr_test = train_test_split(
    X_temp, y_temp, snr_temp, test_size=0.5, random_state=42, stratify=y_temp
)

print("2. Loading the Trained Model...")
model = tf.keras.models.load_model('amc_deep_cnn_model.h5')

print("3. Evaluating Accuracy across SNR levels...")
snr_levels = np.unique(snr_test)
accuracies = []

for current_snr in snr_levels:
    # Find all frames in the test set that match this specific noise level
    indices = np.where(snr_test == current_snr)[0]
    X_test_snr = X_test[indices]
    y_test_snr = y_test[indices]
    
    # Test the model on just these frames
    loss, acc = model.evaluate(X_test_snr, y_test_snr, verbose=0)
    accuracies.append(acc)
    print(f"SNR: {current_snr} dB -> Accuracy: {acc*100:.2f}%")

print("\n4. Plotting the Graph...")
# Create a beautiful, publication-ready plot
plt.figure(figsize=(10, 6))
plt.plot(snr_levels, accuracies, marker='o', linewidth=2, color='b')
plt.title("Modulation Classification Accuracy vs. SNR", fontsize=16)
plt.xlabel("Signal-to-Noise Ratio (dB)", fontsize=14)
plt.ylabel("Accuracy", fontsize=14)
plt.grid(True, which="both", ls="--")
plt.xticks(np.arange(-20, 22, 2))
plt.yticks(np.arange(0, 1.1, 0.1))

# Save the plot as an image and show it
plt.savefig('Accuracy_vs_SNR_Plot.png')
plt.show()
print("Saved plot to Desktop as 'Accuracy_vs_SNR_Plot.png'!")