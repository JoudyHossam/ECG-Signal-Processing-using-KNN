# ECG Signal Processing and Heartbeat Classification

A digital signal processing project for analyzing ECG signals and classifying heartbeats into Normal and PVC (Premature Ventricular Contraction) classes.

## Overview

This project applies DSP techniques to process ECG signals, extract meaningful features, and perform heartbeat classification using K-Nearest Neighbors (KNN).

## Dataset

MIT-BIH Arrhythmia Database  
Sampling Rate: 360 Hz

Classes:
- Normal heartbeat
- PVC heartbeat

## Processing Pipeline

### 1. Signal Preprocessing
- Butterworth bandpass filtering (0.5–40 Hz)
- Noise reduction
- Signal normalization

### 2. Feature Extraction
- Autocorrelation analysis
- Significant coefficient selection
- Discrete Cosine Transform (DCT)

### 3. Classification
- K-Nearest Neighbors (KNN) classifier
- Normal vs PVC heartbeat classification

## Technologies

- Python
- NumPy
- SciPy
- Scikit-learn
- Matplotlib

## Concepts Applied

- Digital Signal Processing
- Frequency Analysis
- Feature Extraction
- Machine Learning Classification
