import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


class Data_Preprocessing:

    @staticmethod
    def label_Encoding(data_df: pd.DataFrame) -> pd.DataFrame:
        data_df = data_df.copy()
        encoder = LabelEncoder()
        # This section has been omitted because it is tightly
        # coupled to a dataset that is not publicly available.
        return data_df

    @staticmethod
    def norm_data(data_df: pd.DataFrame) -> pd.DataFrame:
        scaler = MinMaxScaler(feature_range=(0, 1))
        # MinMaxScaler outputs a NumPy array; converting back to DataFrame
        # preserves feature names and alignment for debugging and downstream pipelines.
        normed_data = pd.DataFrame(
            scaler.fit_transform(data_df),
            columns=data_df.columns,
            index=data_df.index,
        )
        return normed_data

    @staticmethod
    def down_sampling(data_df: pd.DataFrame, step_size: int) -> pd.DataFrame:
        downsampled_data_df = data_df.iloc[::step_size]
        return downsampled_data_df
