# Deep Learning-based Channel Estimation for OFDM in High-Mobility V2X

## Project Overview
This project addresses the challenge of Doppler-induced distortion in 5G/6G vehicular communication. Moving at high speeds (120-200 km/h) destroys OFDM orthogonality. We implemented a **Denoising Autoencoder** to estimate the channel more accurately than traditional Least Squares (LS) methods.

## Key Results
- **Error Reduction:** ~79% improvement over traditional LS estimation.
- **Velocity Tested:** Up to 200 km/h.
- **Environment:** 5.9 GHz Carrier Frequency (V2X Standard).

## Project Structure
- `src/`: Contains the OFDM physical layer simulator.
- `notebooks/`: Contains the AI training process and BER performance evaluation.
- `models/`: Contains the trained H5 model.

## Team Members
- Member 1: [Name] - Physical Layer Simulation
- Member 2: [Name] - Deep Learning Implementation
- Member 3: [Name] - Performance Analysis & Documentation
