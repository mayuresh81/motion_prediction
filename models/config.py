from torch import nn

# To trigger hyperparameter tuning
HYPERPARAMETER_TUNING = False

# General parameters
# Proportion of data segregated for testing, between [0,1]
TEST_PROPORTION = 0.2
# Number of features supplied as input to the model
INPUT_SIZE = 8
# Number of features predicted by the model
OUTPUT_SIZE = 2

down_sampling_step = 10
pastHistory = 10
predictionHorizon = 10
batch_size = 10
num_epoch = 3
loss_function = nn.MSELoss()

# MLP parameters
hidden_size_mlp = 108
learning_rate_mlp = 0.001
dropout_mlp = 0.2

# LSTM parameters
hidden_size_lstm = 108
num_layers_lstm = 3
learning_rate_lstm = 0.001
dropout_lstm = 0.0

# XGB parameters
num_estimators_xgb = 12
learning_rate_xgb = 0.55
