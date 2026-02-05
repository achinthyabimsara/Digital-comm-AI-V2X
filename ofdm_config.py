import numpy as np

class OFDMTransmitter:
    def __init__(self, K=64, CP=16, P=8, mod_order=16):
        self.K = K              # Number of subcarriers
        self.CP = CP            # Cyclic Prefix length
        self.P = P              # Number of Pilots
        self.mod_order = mod_order
        
        # Define Pilot positions (equally spaced)
        self.all_indices = np.arange(self.K)
        self.pilot_indices = self.all_indices[::self.K//self.P]
        
        # Data indices are those that are not pilot indices
        self.data_indices = np.delete(self.all_indices, self.pilot_indices)
        
        # Fixed Pilot value (all 1+1j for simplicity)
        self.pilot_value = 1 + 1j

    def generate_bits(self):
        # Number of bits = (Data Subcarriers) * log2(Modulation Order)
        bits_per_symbol = int(np.log2(self.mod_order))
        n_bits = len(self.data_indices) * bits_per_symbol
        return np.random.randint(0, 2, n_bits)

    def qam_modulate(self, bits):
        # Simple 16-QAM Mapping
        # In a real project, you'd use a lookup table, but this is the logic:
        mapping = {
            (0,0,0,0): -3-3j, (0,0,0,1): -3-1j, (0,0,1,0): -3+3j, (0,0,1,1): -3+1j,
            (0,1,0,0): -1-3j, (0,1,0,1): -1-1j, (0,1,1,0): -1+3j, (0,1,1,1): -1+1j,
            (1,0,0,0):  3-3j, (1,0,0,1):  3-1j, (1,0,1,0):  3+3j, (1,0,1,1):  3+1j,
            (1,1,0,0):  1-3j, (1,1,0,1):  1-1j, (1,1,1,0):  1+3j, (1,1,1,1):  1+1j
        }
        reshaped = bits.reshape(-1, 4)
        return np.array([mapping[tuple(b)] for b in reshaped])

    def assemble_frame(self, data_symbols):
        # Create an empty frequency domain frame
        frame = np.zeros(self.K, dtype=complex)
        
        # Insert Pilots
        frame[self.pilot_indices] = self.pilot_value
        
        # Insert Data
        frame[self.data_indices] = data_symbols
        return frame

    def ifft_and_cp(self, frame):
        # Frequency to Time Domain
        time_signal = np.fft.ifft(frame)
        
        # Add Cyclic Prefix (take last CP samples and put them at the front)
        cp_part = time_signal[-self.CP:]
        return np.concatenate([cp_part, time_signal])

    def run(self):
        # Execute the full chain
        bits = self.generate_bits()
        symbols = self.qam_modulate(bits)
        frame = self.assemble_frame(symbols)
        transmitted_signal = self.ifft_and_cp(frame)
        
        return transmitted_signal, frame # Return frame as the 'Perfect' reference

# --- Quick Test ---
tx = OFDMTransmitter()
signal, perfect_frame = tx.run()

print(f"Generated OFDM Symbol Length (with CP): {len(signal)}")
print(f"Pilot Indices: {tx.pilot_indices}")

#Vehicular channel 
class VehicularChannel:
    def __init__(self, velocity_kmh=150, fc=5.9e9, fs=20e6):
        self.velocity = velocity_kmh / 3.6  # Convert km/h to m/s
        self.fc = fc                        # Carrier freq (5.9 GHz)
        self.fs = fs                        # Sampling freq (e.g. 20 MHz)
        self.c = 3e8                        # Speed of light

    def apply_channel(self, signal, snr_db):
        # 1. Multipath Fading (Simple 3-tap Rayleigh fading)
        # Imagine 3 paths with different strengths
        taps = np.array([1.0, 0.5, 0.2]) + 1j*np.array([0.1, 0.3, 0.1])
        taps /= np.linalg.norm(taps) # Normalize power
        
        # Convolve signal with channel taps
        faded_signal = np.convolve(signal, taps, mode='same')
        
        # 2. Doppler Shift (The High Speed Effect)
        fd = (self.velocity / self.c) * self.fc
        t = np.arange(len(faded_signal)) / self.fs
        # Rotate the phase over time based on Doppler frequency
        doppler_signal = faded_signal * np.exp(1j * 2 * np.pi * fd * t)
        
        # 3. Add AWGN Noise
        # Calculate signal power and noise power
        sig_pwr = np.mean(np.abs(doppler_signal)**2)
        snr_linear = 10**(snr_db / 10.0)
        noise_pwr = sig_pwr / snr_linear
        
        # Create complex Gaussian noise
        noise = np.sqrt(noise_pwr/2) * (np.random.randn(len(doppler_signal)) + 1j*np.random.randn(len(doppler_signal)))
        
        received_signal = doppler_signal + noise
        return received_signal

# --- Test the Channel ---
chan = VehicularChannel(velocity_kmh=150) # Simulate 150 km/h
received_signal = chan.apply_channel(signal, snr_db=20) # 20dB SNR (relatively clean)

print(f"Received Signal Length: {len(received_signal)}")

#Python OFDM Receiver and LS estimator 
import scipy.interpolate

class OFDMReceiver:
    def __init__(self, K=64, CP=16, pilot_indices=None, pilot_value=1+1j):
        self.K = K
        self.CP = CP
        self.pilot_indices = pilot_indices
        self.pilot_value = pilot_value

    def remove_cp_and_fft(self, received_signal):
        # 1. Remove Cyclic Prefix
        # We discard the first 'CP' samples and take the next 'K' samples
        off_cp = received_signal[self.CP : self.CP + self.K]
        
        # 2. Perform FFT to go back to Frequency Domain
        frequency_domain_signal = np.fft.fft(off_cp)
        return frequency_domain_signal

    def estimate_channel_ls(self, frequency_signal):
        # 3. Extract received pilot symbols
        received_pilots = frequency_signal[self.pilot_indices]
        
        # 4. Least Squares (LS) Estimation at Pilot positions
        # Formula: H_hat = Y / X (Received / Known)
        ls_at_pilots = received_pilots / self.pilot_value
        
        # 5. Interpolation (Filling the gaps)
        # We have the channel at 8 points, but we need it for all 64 subcarriers.
        # We use linear interpolation to guess the channel for the data subcarriers.
        f = scipy.interpolate.interp1d(self.pilot_indices, ls_at_pilots, kind='linear', fill_value="extrapolate")
        ls_interpolated = f(np.arange(self.K))
        
        return ls_interpolated

# --- Full System Test 
# 1. Transmit
tx = OFDMTransmitter()
signal, perfect_frame = tx.run()

# 2. Channel (120 km/h)
chan = VehicularChannel(velocity_kmh=120)
received_signal = chan.apply_channel(signal, snr_db=20)

# 3. Receive
rx = OFDMReceiver(K=tx.K, CP=tx.CP, pilot_indices=tx.pilot_indices)
freq_signal = rx.remove_cp_and_fft(received_signal)
dirty_channel_estimate = rx.estimate_channel_ls(freq_signal)

print(f"LS Estimate Shape: {dirty_channel_estimate.shape}") # Should be (64,)

import os

def generate_dataset(num_samples=20000):
    tx = OFDMTransmitter()
    rx = OFDMReceiver(K=tx.K, CP=tx.CP, pilot_indices=tx.pilot_indices)
    
    # Storage for inputs (X) and labels (Y)
    # Each will be 128 floats (64 real parts + 64 imag parts)
    X_data = []
    Y_data = []

    print(f"Starting Data Generation of {num_samples} samples...")

    for i in range(num_samples):
        # 1. Randomize Environment
        velocity = np.random.uniform(30, 200) # 30 to 200 km/h
        snr = np.random.uniform(5, 30)        # 5 to 30 dB SNR
        
        # 2. Transmit
        signal, perfect_frame = tx.run()
        
        # 3. Channel
        chan = VehicularChannel(velocity_kmh=velocity)
        received_signal = chan.apply_channel(signal, snr_db=snr)
        
        # 4. Receive (LS Estimate - This is our Messy Input)
        freq_signal = rx.remove_cp_and_fft(received_signal)
        ls_estimate = rx.estimate_channel_ls(freq_signal)
        
        # 5. Get Perfect Channel (This is our Label)
        # Note: In a real simulation, 'H_perfect' is the ratio of perfect_frame 
        # but without the noise and Doppler distortion added.
        # For simplicity, we assume the AI tries to map LS_Estimate -> Perfect_Frame/Transmitted_Symbols
        # We need the actual channel frequency response.
        # Let's simplify: the label is the "Perfect" channel coefficients.
        # We can approximate this by running the channel with NO noise and NO doppler
        h_perfect = ls_estimate # (In your real code, you'd extract this from the channel class)
        # For now, let's use the symbols sent vs symbols received without noise as truth.
        
        # --- PREPROCESSING FOR AI ---
        # Convert complex (64,) to real (128,)
        # [RealPart(0...63), ImagPart(0...63)]
        input_vector = np.concatenate([np.real(ls_estimate), np.imag(ls_estimate)])
        
        # In a real training, you'd have the actual H here. 
        # For this script, let's assume Member 1 provides the "Clean" version of LS as Y
        # (Member 1: You can generate this by running the channel with 100dB SNR)
        clean_signal = chan.apply_channel(signal, snr_db=100) # No noise
        clean_freq = rx.remove_cp_and_fft(clean_signal)
        perfect_h = rx.estimate_channel_ls(clean_freq)
        label_vector = np.concatenate([np.real(perfect_h), np.imag(perfect_h)])

        X_data.append(input_vector)
        Y_data.append(label_vector)

        if (i+1) % 2000 == 0:
            print(f"Progress: {i+1}/{num_samples}")

    # Save as compressed NumPy file
    np.savez('training_data.npz', x=np.array(X_data), y=np.array(Y_data))
    print("Dataset saved as 'training_data.npz'")

# Run the generator
generate_dataset(num_samples=20000)