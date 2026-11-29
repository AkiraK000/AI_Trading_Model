import pandas as pd
import lightgbm as lgb
import optuna
import joblib
import logging
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

INPUT_TRAINING_DATA_PATH = 'data/targetted_grid_bot_ETH_train_dataset_v1.csv'
MODEL_SAVE_PATH = 'models/ETH_grid_bot_model_v1.joblib'

# Параметры для Optuna
N_TRIALS = 1000  # Количество попыток для поиска лучших параметров
VALID_SIZE = 0.15  # валидация для Optuna
TEST_SIZE = 0.15   # тест трогаем один раз в конце


def split_chronologically(X, y, valid_size, test_size):
    """Делит ряд по времени: train → validation → test, без перемешивания."""
    n = len(X)
    n_test = int(n * test_size)
    n_valid = int(n * valid_size)
    n_train = n - n_valid - n_test
    return (X.iloc[:n_train], X.iloc[n_train:n_train + n_valid], X.iloc[n_train + n_valid:],
            y.iloc[:n_train], y.iloc[n_train:n_train + n_valid], y.iloc[n_train + n_valid:])

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_model():
    """
    Главная функция для обучения модели регрессии.
    """
    logging.info(f"Загрузка готовых данных из {INPUT_TRAINING_DATA_PATH}...")
    try:
        df = pd.read_csv(INPUT_TRAINING_DATA_PATH, index_col=0, parse_dates=True)
    except FileNotFoundError:
        logging.error(f"Файл для обучения не найден. Проверьте путь: {INPUT_TRAINING_DATA_PATH}")
        return

    X = df.drop(columns=['open', 'high', 'low', 'close', 'volume', 'target'])
    y = df['target']

    X_train, X_valid, X_test, y_train, y_valid, y_test = split_chronologically(X, y, VALID_SIZE, TEST_SIZE)
    logging.info(f"Данные разделены. Обучение: {len(X_train)}, валидация: {len(X_valid)}, тест: {len(X_test)}")

    def objective(trial):
        params = {
            'objective': 'regression_l1',
            'metric': 'rmse',
            'n_estimators': trial.suggest_int('n_estimators', 200, 2000),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1),
            'num_leaves': trial.suggest_int('num_leaves', 20, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'min_child_samples': trial.suggest_int('min_child_samples', 20, 200),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
            'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
            'verbose': -1,
            'n_jobs': -1
        }

        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_valid)
        return float(np.sqrt(mean_squared_error(y_valid, preds)))

    logging.info(f"Запуск поиска лучших гиперпараметров с Optuna ({N_TRIALS} попыток)...")
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=N_TRIALS)

    logging.info(f"Поиск завершен! Лучшее значение RMSE: {study.best_value}")
    logging.info(f"Лучшие гиперпараметры: {study.best_params}")

    logging.info("Обучение финальной модели на лучших параметрах...")
    final_model = lgb.LGBMRegressor(**study.best_params)
    final_model.fit(pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid]))  # тест в обучении не участвует

    # Оценка финальной модели на тестовых данных — единственный раз
    logging.info("\nОценка финальной модели на тестовых данных")
    test_preds = final_model.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, test_preds)))
    r2 = r2_score(y_test, test_preds)

    logging.info(f"RMSE (Root Mean Squared Error): {rmse:.6f}")
    logging.info(f"R^2 Score (коэффициент детерминации): {r2:.4f}")

    print("\nПример предсказаний (в %):")
    comparison = pd.DataFrame({'Реальная волатильность': y_test * 100, 'Предсказанная волатильность': test_preds * 100})
    print(comparison.head(10))

    # Сохранение модели
    logging.info(f"\nСохранение модели в файл '{MODEL_SAVE_PATH}'...")
    joblib.dump(final_model, MODEL_SAVE_PATH)
    logging.info("Модель успешно сохранена!")

if __name__ == '__main__':
    train_model()
