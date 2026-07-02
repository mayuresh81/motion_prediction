from __future__ import annotations

import torch

from data_preparation.data_preparation import Data_Preparation
from data_preparation.readDataset import import_data
from model_preparation import Recording_Dataset, evaluate_model, loader, train_model
from models import LSTM, MLP, XGB, config


def main() -> None:

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Import dataset
    dataset = import_data("./data")

    # Data preparation for NN-based models
    x_data_nn, y_data_nn = Data_Preparation.prepare_NN_data(
        dataset,
        config.pastHistory,
        config.predictionHorizon,
        config.down_sampling_step,
    )

    x_train_nn, x_test_nn, y_train_nn, y_test_nn = Data_Preparation.data_split(
        x_data=x_data_nn, y_data=y_data_nn
    )

    # DataLoaders for NN-based models
    train_dataset_nn = Recording_Dataset(x=x_train_nn, y=y_train_nn)
    test_dataset_nn = Recording_Dataset(x=x_test_nn, y=y_test_nn)

    train_loader_nn, test_loader_nn = loader(
        train_dataset=train_dataset_nn,
        test_dataset=test_dataset_nn,
        batch_size=config.batch_size,
    )

    # Data preparation for XGB
    # XGB doesn't need DataLoaders
    x_data_xgb, y_data_xgb = Data_Preparation.prepare_XGB_data(
        dataset,
        config.pastHistory,
        config.predictionHorizon,
        config.down_sampling_step,
    )

    x_train_xgb, x_test_xgb, y_train_xgb, y_test_xgb = Data_Preparation.data_split(
        x_data=x_data_xgb, y_data=y_data_xgb
    )

    if config.HYPERPARAMETER_TUNING:
        import optuna

        def objective_MLP(trial):
            hidden_size_mlp = trial.suggest_int("hidden_dim", 32, 512, step=32)
            learning_rate_mlp = trial.suggest_float(
                "learning_rate", 1e-5, 1e-2, log=True
            )
            dropout_mlp = trial.suggest_float("dropout", 0.0, 0.5)

            mlp = MLP.MLP(
                input_size=config.INPUT_SIZE,
                hidden_dim=hidden_size_mlp,
                output_size=config.OUTPUT_SIZE,
                past_history=config.pastHistory,
                prediction_horizon=config.predictionHorizon,
                dropout=dropout_mlp,
            ).to(device)

            optimizer = torch.optim.Adam(mlp.parameters(), lr=learning_rate_mlp)

            train_model(
                model=mlp,
                train_loader=train_loader_nn,
                test_loader=test_loader_nn,
                optimizer=optimizer,
                loss_fn=config.loss_function,
                epochs=config.num_epoch,
                device=device,
            )

            _, mlp_loss = evaluate_model(
                mlp, x_test_nn, y_test_nn, config.loss_function, device
            )

            return mlp_loss

        def objective_LSTM(trial):
            hidden_size_lstm = trial.suggest_int("hidden_dim", 32, 512, step=32)
            num_layers_lstm = trial.suggest_int("num_layers_lstm", 1, 10, step=32)
            learning_rate_lstm = trial.suggest_float(
                "learning_rate", 1e-5, 1e-2, log=True
            )
            dropout_lstm = trial.suggest_float("dropout", 0.0, 0.5)

            lstm = LSTM.LSTM(
                input_size=config.INPUT_SIZE,
                hidden_size=hidden_size_lstm,
                num_layers=num_layers_lstm,
                output_size=config.OUTPUT_SIZE,
                prediction_horizon=config.predictionHorizon,
                dropout=dropout_lstm,
            ).to(device)

            optimizer = torch.optim.Adam(lstm.parameters(), lr=learning_rate_lstm)

            train_model(
                model=lstm,
                train_loader=train_loader_nn,
                test_loader=test_loader_nn,
                optimizer=optimizer,
                loss_fn=config.loss_function,
                epochs=config.num_epoch,
                device=device,
            )

            _, lstm_loss = evaluate_model(
                lstm, x_test_nn, y_test_nn, config.loss_function, device
            )

            return lstm_loss

        def objective_XGB(trial):
            num_estimators_xgb = trial.suggest_int("num_estimators_xgb", 5, 100)
            learning_rate_xgb = trial.suggest_float("learning_rate_xgb", 0.0, 0.99)

            xgb = XGB.XGB(
                n_estimators=num_estimators_xgb,
                learning_rate=learning_rate_xgb,
            )

            xgb.fit(x_train_xgb, y_train_xgb)
            prediction_xgb = xgb.predict(x_test_xgb)
            xgb_loss = xgb.eval(y_test_xgb, prediction_xgb)
            return xgb_loss

        study_mlp = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(),
        )

        study_lstm = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(),
        )

        study_xgb = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(),
        )

        study_mlp.optimize(objective_MLP, n_trials=1)
        study_lstm.optimize(objective_LSTM, n_trials=1)
        study_xgb.optimize(objective_XGB, n_trials=1)

        print(study_mlp.best_params)
        print(study_mlp.best_value)

        print(study_lstm.best_params)
        print(study_lstm.best_value)

        print(study_xgb.best_params)
        print(study_xgb.best_value)

    else:

        # ==========================================================================
        #                                    MLP
        # ==========================================================================

        print("==========MLP==========")

        mlp = MLP.MLP(
            input_size=config.INPUT_SIZE,
            hidden_dim=config.hidden_size_mlp,
            output_size=config.OUTPUT_SIZE,
            past_history=config.pastHistory,
            prediction_horizon=config.predictionHorizon,
            dropout=config.dropout_mlp,
        ).to(device)

        optimizer = torch.optim.Adam(mlp.parameters(), lr=config.learning_rate_mlp)

        train_model(
            model=mlp,
            train_loader=train_loader_nn,
            test_loader=test_loader_nn,
            optimizer=optimizer,
            loss_fn=config.loss_function,
            epochs=config.num_epoch,
            device=device,
        )

        prediction_mlp, mlp_loss = evaluate_model(
            mlp, x_test_nn, y_test_nn, config.loss_function, device
        )

        print(f"\nMLP Evaluation Loss : {mlp_loss}")

        # ==========================================================================
        #                                   LSTM
        # ==========================================================================

        print("==========LSTM==========")

        lstm = LSTM.LSTM(
            input_size=config.INPUT_SIZE,
            hidden_size=config.hidden_size_lstm,
            num_layers=config.num_layers_lstm,
            output_size=config.OUTPUT_SIZE,
            prediction_horizon=config.predictionHorizon,
            dropout=config.dropout_lstm,
        ).to(device)

        optimizer_lstm = torch.optim.Adam(
            lstm.parameters(), lr=config.learning_rate_lstm
        )

        train_model(
            model=lstm,
            train_loader=train_loader_nn,
            test_loader=test_loader_nn,
            optimizer=optimizer_lstm,
            loss_fn=config.loss_function,
            epochs=config.num_epoch,
            device=device,
        )

        prediction_lstm, lstm_loss = evaluate_model(
            lstm, x_test_nn, y_test_nn, config.loss_function, device
        )

        print(f"\nLSTM Evaluation Loss : {lstm_loss:.6f}")

        # ==========================================================================
        #                                    XGB
        # ==========================================================================

        print("==========XGB==========")

        xgb = XGB.XGB(
            n_estimators=config.num_estimators_xgb,
            learning_rate=config.learning_rate_xgb,
        )

        xgb.fit(x_train_xgb, y_train_xgb)
        prediction_xgb = xgb.predict(x_test_xgb)
        xgb_loss = xgb.eval(y_test_xgb, prediction_xgb)

        print(f"\nXGB Evaluation Loss : {xgb_loss:.6f}")


if __name__ == "__main__":
    main()
