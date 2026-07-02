from typing import Tuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split

from data_preparation.data_preprocessing import Data_Preprocessing
from models.config import TEST_PROPORTION


class Data_Preparation:
    def prepare_NN_data(
        data_df: pd.DataFrame,
        pastHistory: int,
        predictionHorizon: int,
        down_sampling_step: int,
    ):
        processed_data = Data_Preprocessing.label_Encoding(data_df)
        processed_data = Data_Preprocessing.norm_data(processed_data)
        processed_data = Data_Preprocessing.down_sampling(
            processed_data, down_sampling_step
        )
        processed_data = pd.DataFrame(processed_data)
        # This section has been omitted because it is tightly
        # coupled to a dataset that is not publicly available.
        X_input = np.array(
            [X[i - pastHistory : i].copy() for i in range(pastHistory, len(X))]
        )
        Y_output = np.array(
            [
                Y[i : i + predictionHorizon].copy().flatten()
                for i in range(1, len(Y) - predictionHorizon + 1)
            ]
        )
        return X_input, Y_output

    def prepare_XGB_data(
        data_df: pd.DataFrame,
        pastHistory: int,
        predictionHorizon: int,
        down_sampling_step: int,
    ):
        processed_data = Data_Preprocessing.label_Encoding(data_df)
        processed_data = Data_Preprocessing.norm_data(processed_data)
        preparedData = Data_Preprocessing.down_sampling(
            processed_data, down_sampling_step
        )
        preparedData = pd.DataFrame(preparedData)
        # This section has been omitted because it is tightly
        # coupled to a dataset that is not publicly available.
        X_input = np.array(
            [
                X[i - pastHistory : i].flatten().copy()
                for i in range(pastHistory, len(X))
            ]
        )
        Y_output = Y[1 : len(Y) - predictionHorizon + 1, :]
        return X_input, Y_output

    @staticmethod
    def data_split(x_data: NDArray[np.float32], y_data: NDArray[np.float32]) -> Tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
    ]:
        x_train, x_test, y_train, y_test = train_test_split(
            x_data, y_data, test_size=TEST_PROPORTION, random_state=42, shuffle=False
        )
        return x_train, x_test, y_train, y_test
