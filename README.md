# Motion Prediction for Automated Vehicles

The code in this repository is similar to the code used in the motion prediction for automated vehicles project completed as part of the Electromobility Seminar during my M.Sc. in Commercial Vehicle Technology at RPTU Kaiserslautern. However, proprietary or sensitive information has been removed or substituted.

This project investigates data-driven approaches for short-term vehicle motion prediction in autonomous driving. The objective is to predict a target vehicle's future longitudinal velocity using historical driving data and compare the performance of classical machine learning and deep learning models.

---

## Overview

Reliable motion prediction is a fundamental component of autonomous driving systems. Accurate prediction of surrounding vehicles enables safer motion planning, collision avoidance, and trajectory generation.

This project compares different learning-based approaches for vehicle motion prediction using real-world driving data:

- Multi-Layer Perceptron (MLP)
- Long Short-Term Memory (LSTM)
- XGBoost

The models are evaluated using identical datasets and preprocessing pipelines to compare prediction accuracy and generalization performance.

---

## Dataset

The project uses recorded vehicle trajectory data containing temporal information such as:

- Vehicle velocity
- Longitudinal acceleration
- Relative distance
- Relative velocity
- Additional driving context

Historical observations are transformed into fixed-length input sequences to predict future vehicle motion.

---

## Data Processing Pipeline

The complete preprocessing pipeline includes:

- Loading raw trajectory data
- Data cleaning
- Feature normalization
- Sliding-window sequence generation
- Train/validation/test split
- PyTorch Dataset and DataLoader creation

The pipeline is designed to support reproducible experiments across multiple prediction models.

---

## Models

### Multi-Layer Perceptron (MLP)

A feed-forward neural network that predicts future vehicle motion using flattened historical observations.

Features include:

- Sequence-to-sequence prediction, where only the first prediction is implemented
- GPU training
- Hyperparameter optimization

---

### Long Short-Term Memory (LSTM)

An LSTM-based sequence model that captures temporal dependencies in driving behavior.

Features include:

- Sequence-to-sequence prediction, where only the first prediction is implemented
- GPU training
- Hyperparameter optimization

---

### XGBoost

Gradient-boosted decision trees provide a non-neural baseline for comparison.

---

## Hyperparameter Optimization

Model hyperparameters were optimized using **Optuna**, including:

- Learning rate
- Hidden layer dimensions
- Number of layers
- Dropout
- Batch size

Automated hyperparameter search improved model performance while reducing manual tuning effort.

---

## Technologies

- Python
- PyTorch
- XGBoost
- Optuna
- NumPy
- Pandas
- Scikit-learn

---

## Repository Structure

```
├── data/                 # Dataset --> Put your data here
├── data_preparation/     # Data preparation pipeline
├── models/               # MLP, LSTM and XGBoost implementations
├── model_preparation.py  # DataLoaders and Training functions
├── main.py               # Model creation, training, and evaluation
└── README.md
```

---

## Results

The project evaluates each model using standard regression metrics including:

- Root Mean Squared Error (RMSE)

The experiments highlight the advantages of sequence-based deep learning models and XGBoost for capturing temporal driving behavior.


---

## Future Work

Planned extensions include:

- Building XGBosst model with Pytorch
- Multi-modal trajectory prediction (New Project: upcoming soon)
