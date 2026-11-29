import pandas as pd
import lightgbm as lgb
import optuna
import joblib  # Для сохранения модели
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, confusion_matrix
import os
import numpy as np

DATASET_PATH = 'data/ETH_data_for_train_v1.csv'
# Имя файла для сохранения обученной модели
MODEL_PATH = 'models/ETH_filter_model_v1.0.2.joblib'
# Целевая колонка
TARGET_COLUMN = 'target'
# Количество попыток Optuna для поиска лучших параметров
N_TRIALS = 1000

def load_and_prepare_data(path: str):
    """
    Загружает данные и подготавливает их к обучению.
    """
    print(f"Загрузка данных из '{path}'...")
    if not os.path.exists(path):
        print(f"Ошибка: Файл не найден. Убедитесь, что скрипт разметки был запущен успешно.")
        return None, None, None, None, None, None

    df = pd.read_csv(path, index_col='open_time', parse_dates=True)
    # Подготовка данных для модели
    # принимать решение именно в эти моменты.
    model_data = df[df['is_impulse']].copy()

    print(f"Общее количество импульсов для обучения и теста: {len(model_data)}")
    print(f"Распределение классов:\n{model_data[TARGET_COLUMN].value_counts(normalize=True)}")

    y = model_data[TARGET_COLUMN]
    # Исключаем из признаков все, что связано с будущим, целью или не является параметров
    excluded_cols = [
        TARGET_COLUMN, 'is_impulse', 'impulse_direction',
        'long_trend_filter', 'short_trend_filter'
    ]
    X = model_data.drop(columns=excluded_cols)
    # Убедимся, что все колонки числовые (чисто на всякий случай)
    X = X.select_dtypes(include=np.number)
    print(f"Количество признаков для модели: {X.shape[1]}")

    # Делим по времени на выборки
    n = len(X)
    n_test = int(n * 0.15)
    n_valid = int(n * 0.15)
    n_train = n - n_valid - n_test
    X_train, X_valid, X_test = X.iloc[:n_train], X.iloc[n_train:n_train + n_valid], X.iloc[n_train + n_valid:]
    y_train, y_valid, y_test = y.iloc[:n_train], y.iloc[n_train:n_train + n_valid], y.iloc[n_train + n_valid:]

    print(f"Размер обучающей выборки: {len(X_train)}")
    print(f"Размер валидационной выборки: {len(X_valid)}")
    print(f"Размер тестовой выборки: {len(X_test)}")

    return X_train, X_valid, X_test, y_train, y_valid, y_test

def objective(trial, X_train, y_train, X_valid, y_valid):
    """
    Функция, которую Optuna будет оптимизировать.
    Она обучает модель с предложенными параметрами и возвращает метрику качества.
    """
    params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'n_estimators': trial.suggest_int('n_estimators', 25, 5000),
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 0.5, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.1, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.1, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
        'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
        'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
        # Для несбалансированных классов можно добавить scale_pos_weight
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, 15.0)
    }

    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)

    preds = model.predict(X_valid)
    f1 = f1_score(y_valid, preds)
    return f1

def print_metrics(y_true, y_pred, title="Метрики"):
    """Красиво выводит основные метрики классификации."""
    print(f"\n{title}")
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"Точность (Accuracy): {accuracy:.4f}")
    print(f"Точность входа (Precision): {precision:.4f} (Доля верных предсказаний '1' среди всех предсказаний '1')")
    print(f"Полнота (Recall): {recall:.4f} (Доля найденных '1' среди всех реальных '1')")
    print(f"F1-мера: {f1:.4f} (Гармоническое среднее Precision и Recall)")

    print("\nМатрица ошибок:")
    print(pd.DataFrame(confusion_matrix(y_true, y_pred), index=['Реальный 0', 'Реальный 1'], columns=['Предсказанный 0', 'Предсказанный 1']))

if __name__ == "__main__":
    # Загрузка и подготовка данных
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_and_prepare_data(DATASET_PATH)

    if X_train is not None:
        print("\nЗапуск поиска лучших гиперпараметров с Optuna...")
        study = optuna.create_study(direction='maximize')
        study.optimize(lambda trial: objective(trial, X_train, y_train, X_valid, y_valid), n_trials=N_TRIALS)

        print("\nПоиск завершен!")
        print(f"Лучшее значение F1-меры: {study.best_value:.4f}")
        print("Лучшие гиперпараметры:")
        print(study.best_params)

        print("\nОбучение финальной модели на лучших параметрах...")
        best_params = study.best_params
        final_model = lgb.LGBMClassifier(**best_params)
        final_model.fit(pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid]))  # тест не участвует

        # Оценка финальной модели
        predictions = final_model.predict(X_test)
        print_metrics(y_test, predictions, title="Оценка финальной модели на тестовых данных")

        print(f"\nСохранение модели в файл '{MODEL_PATH}'...")
        try:
            output_dir = os.path.dirname(MODEL_PATH)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)

            joblib.dump(final_model, MODEL_PATH)
            print("Модель успешно сохранена!")
        except Exception as e:
            print(f"Ошибка при сохранении модели: {e}")
