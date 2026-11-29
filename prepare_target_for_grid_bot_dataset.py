import pandas as pd
import numpy as np
import logging

INPUT_FEATURE_DATA_PATH = 'data/grid_bot_ETH_train_dataset_v1.csv'
# Выходной файл: датасет, готовый для обучения (с фичами и таргетом), не путать с другими файлами
OUTPUT_TRAINING_DATA_PATH = 'data/targetted_grid_bot_ETH_train_dataset_v1.csv'

LOOKAHEAD_MINUTES = 180

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def create_volatility_target(df: pd.DataFrame, lookahead: int) -> pd.DataFrame:
    """
    Создает целевую переменную (target) для модели регрессии.
    Цель - предсказать будущую волатильность как (max-min)/mean за N следующих свечей.
    Это и будет "идеальный" шаг для сетки.

    :param df: DataFrame с фичами.
    :param lookahead: Количество минут для расчета будущей волатильности.
    :return: DataFrame с добавленной колонкой 'target'.
    """
    logging.info(f"Начинаем создание целевой переменной с горизонтом {lookahead} минут...")
    # Окно считается по перевёрнутому ряду, поэтому closed='right' включает текущую
    # точку. Сдвигаем результат на одну свечу, чтобы в окно попадало только будущее.
    future_max_high = df['high'].iloc[::-1].rolling(window=lookahead, closed='right').max().shift(1).iloc[::-1]
    future_min_low = df['low'].iloc[::-1].rolling(window=lookahead, closed='right').min().shift(1).iloc[::-1]
    future_mean_close = df['close'].iloc[::-1].rolling(window=lookahead, closed='right').mean().shift(1).iloc[::-1]
    epsilon = 1e-9    # Нужен для технической защиты от деления на 0, но возможной проблемы не решает. Хз пока, что с этим сделать. Можно просто выбрасывать строчку, где этот ноль попадается
    df['target'] = (future_max_high - future_min_low) / (future_mean_close + epsilon)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=['target'], inplace=True)
    logging.info("Целевая переменная 'target' успешно создана.")
    logging.info("Статистика по целевой переменной (будущая волатильность в %):")
    # Умножаем на 100 для наглядности (чтобы видеть в процентах)
    print((df['target'] * 100).describe())
    return df

def run_labelling():
    """
    Главная функция, запускающая процесс разметки.
    """
    logging.info(f"Загрузка данных с фичами из {INPUT_FEATURE_DATA_PATH}...")
    try:
        df_features = pd.read_csv(INPUT_FEATURE_DATA_PATH, index_col=0, parse_dates=True)
    except FileNotFoundError:
        logging.error(f"Файл С фичами не найден. Проверьте путь: {INPUT_FEATURE_DATA_PATH}")
        return
    # Создание целевой переменной
    df_labelled = create_volatility_target(df_features, lookahead=LOOKAHEAD_MINUTES)
    # Сохранение финального датасета
    logging.info(f"Сохранение итогового датасета в {OUTPUT_TRAINING_DATA_PATH}...")
    df_labelled.to_csv(OUTPUT_TRAINING_DATA_PATH)
    logging.info("Процесс разметки данных успешно завершен!")

if __name__ == '__main__':
    run_labelling()
