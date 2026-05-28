import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model('amc_deep_cnn_model.h5')

MOD_MAP = {0: 'BPSK', 1: 'QPSK', 2: '8-PSK', 3: '16-QAM', 4: '64-QAM', 5: '128-QAM', 6: '256-QAM'}


def get_predictions(signal_batch):
    signal_batch = np.transpose(signal_batch, (0, 2, 1))

    predictions = model.predict(signal_batch, verbose=0)

    guessed_classes = np.argmax(predictions, axis=1)

    counts = np.bincount(guessed_classes, minlength=7)

    best_idx = np.argmax(counts)

    temp_counts = counts.copy()
    temp_counts[best_idx] = 0
    second_best_idx = np.argmax(temp_counts)

    return {
        'majority_vote': MOD_MAP[best_idx],
        'top_1_conf': (counts[best_idx] / len(signal_batch)) * 100,
        'top_2_guess': MOD_MAP[second_best_idx],
        'top_2_conf': (counts[second_best_idx] / len(signal_batch)) * 100
    }