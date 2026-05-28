import numpy as np


# root raised cosine filter to shape the pulses to avoid ISI
def get_rrc(num_taps, alpha, sps):
    t = np.arange(-num_taps // 2, num_taps // 2) / sps
    rrc = np.zeros(num_taps)

    for i in range(num_taps):
        if t[i] == 0.0:
            rrc[i] = 1.0 - alpha + (4 * alpha / np.pi)
        elif alpha != 0 and (t[i] == 1 / (4 * alpha) or t[i] == -1 / (4 * alpha)):
            rrc[i] = (alpha / np.sqrt(2)) * (((1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))) + (
                        (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha))))
        else:
            rrc[i] = (np.sin(np.pi * t[i] * (1 - alpha)) + 4 * alpha * t[i] * np.cos(np.pi * t[i] * (1 + alpha))) / (
                        np.pi * t[i] * (1 - (4 * alpha * t[i]) ** 2))

    # normalizing energy so it doesn't mess with our snr calculations later
    return rrc / np.sqrt(np.sum(rrc ** 2))


# constellation generators
def get_psk(M):
    phases = np.arange(M) * 2 * np.pi / M
    return np.exp(1j * phases)


def get_square_qam(M):
    # makes a square grid for 16, 64, and 256 qam
    dim = int(np.sqrt(M))
    axis = np.arange(-dim + 1, dim, 2)
    X, Y = np.meshgrid(axis, axis)
    c = X.flatten() + 1j * Y.flatten()
    return c / np.sqrt(np.mean(np.abs(c) ** 2))


def get_128_qam():
    # 12x12 grid but we drop the 4 points in each corner to get exactly 128
    axis = np.arange(-11, 12, 2)
    X, Y = np.meshgrid(axis, axis)
    mask = ~((np.abs(X) > 7) & (np.abs(Y) > 7))
    c = (X[mask] + 1j * Y[mask]).flatten()
    return c / np.sqrt(np.mean(np.abs(c) ** 2))


# storing all our required schemes
constellations = {
    'BPSK': get_psk(2),
    'QPSK': get_psk(4),
    '8-PSK': get_psk(8),
    '16-QAM': get_square_qam(16),
    '64-QAM': get_square_qam(64),
    '128-QAM': get_128_qam(),
    '256-QAM': get_square_qam(256)
}

# assigning integer labels for the neural net from 0 to 6
labels_map = {name: i for i, name in enumerate(constellations.keys())}

# base variables
n_samples = 128
sps = 8
n_symbols = n_samples // sps
rrc_taps = get_rrc(num_taps=33, alpha=0.35, sps=sps)

snrs_db = np.arange(-20, 22, 2)
frames_per_condition = 1000

total_frames = len(constellations) * len(snrs_db) * frames_per_condition

# X_data shape is in the form of [frames, channels, length]
X_data = np.zeros((total_frames, 2, n_samples), dtype=np.float32)
# Y_data shape is in the form of [frames]
Y_labels = np.zeros(total_frames, dtype=np.int32)

print(f"starting generation... total frames: {total_frames}")
idx = 0

for mod_name, const_points in constellations.items():
    curr_label = labels_map[mod_name]
    num_points = len(const_points)

    print(f"working on {mod_name}...")

    for snr in snrs_db:
        snr_linear = 10 ** (snr / 10)

        for _ in range(frames_per_condition):
            # first we generate random bits
            raw_symbols = np.random.randint(0, num_points, n_symbols)

            # then we map the bits to complex symbols based on the current scheme
            mapped_iq = const_points[raw_symbols]

            # then we upsample it by inserting zeros, and then apply the rrc filter
            upsampled = np.zeros(n_symbols * sps, dtype=complex)
            upsampled[::sps] = mapped_iq
            tx_signal = np.convolve(upsampled, rrc_taps, mode='same')

            # grabbing exactly 128 samples
            clean_frame = tx_signal[:n_samples]

            # figuring out noise power and adding awgn
            sig_power = np.mean(np.abs(clean_frame) ** 2)
            noise_power = sig_power / snr_linear

            n_real = np.random.normal(0, 1, n_samples)
            n_imag = np.random.normal(0, 1, n_samples)
            noise = np.sqrt(noise_power / 2) * (n_real + 1j * n_imag)

            rx_frame = clean_frame + noise

            # splitting the real/imaginary parts so pytorch/tensorflow can read it
            X_data[idx, 0, :] = np.real(rx_frame)
            X_data[idx, 1, :] = np.imag(rx_frame)
            Y_labels[idx] = curr_label

            idx += 1

print("saving arrays to .npy files...")
np.save('X_data.npy', X_data)
np.save('Y_labels.npy', Y_labels)
print("done.")