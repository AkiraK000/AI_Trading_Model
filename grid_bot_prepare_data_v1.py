import pandas as pd
import ta
import logging

# Входной файл: ожидается CSV с минутными данными
INPUT_MINUTE_DATA_PATH = 'data/ETHUSDT_1m_data.csv'

# Выходной файл: здесь будет сохранен обогащенный датасет
OUTPUT_FEATURE_DATA_PATH = 'data/adaptive_grid_features_5m_full.csv'

BASE_TIMEFRAME_MIN = 5

# Старшие таймфреймы для сбора контекста (в минутах)
CONTEXT_TIMEFRAMES_MIN = [60, 240]

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def resample_data(df: pd.DataFrame, timeframe_min: int) -> pd.DataFrame:
    """
    Преобразует данные в заданный таймфрейм.
    """
    logging.info(f"Передискретизация данных в {timeframe_min}-минутный таймфрейм...")
    agg_rules = {
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }
    resampled_df = df.resample(f'{timeframe_min}T').agg(agg_rules)
    resampled_df.dropna(inplace=True)
    logging.info(f"Передискретизация завершена. Получено {len(resampled_df)} свечей.")
    return resampled_df

def add_all_technical_indicators(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """
    Добавляет все технические индикаторы из библиотеки `ta`.
    Добавляет префикс к названиям колонок, чтобы мы знали, с какого таймфрейма фича.
    """
    original_columns = set(df.columns)
    ta.add_all_ta_features(
        df,
        open="open",
        high="high",
        low="low",
        close="close",
        volume="volume",
        fillna=True
    )
    new_columns = set(df.columns) - original_columns
    rename_dict = {col: f"{prefix}{col}" for col in new_columns}
    # Переименовываем новые колонки
    df.rename(columns=rename_dict, inplace=True)

    logging.info(f"Добавлено {len(new_columns)} признаков с префиксом '{prefix}'.")
    return df

def run_feature_engineering():
    """
    Главная функция, которая запускает весь процесс создания фичей.
    """
    logging.info(f"Загрузка минутных данных из {INPUT_MINUTE_DATA_PATH}...")
    try:
        df_minute = pd.read_csv(INPUT_MINUTE_DATA_PATH, header=None)
        df_minute.columns = ['open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_asset_volume',
                             'number_of_trades', 'taker_by_base_asset_volume', 'taker_by_quote_asset_volume', 'ignore']
        df_minute['open_time'] = pd.to_datetime(df_minute['open_time'], unit='ms')
        df_minute.set_index('open_time', inplace=True)
        df_minute = df_minute[['open', 'high', 'low', 'close', 'volume']]
        df_minute = df_minute.apply(pd.to_numeric)
    except FileNotFoundError:
        logging.error(f"Файл с минутными данными не найден. Проверьте путь: {INPUT_MINUTE_DATA_PATH}")
        return

    df_base = resample_data(df_minute, BASE_TIMEFRAME_MIN)

    logging.info(f"Добавление всех индикаторов для основного {BASE_TIMEFRAME_MIN}-минутного таймфрейма...")
    df_base = add_all_technical_indicators(df_base, prefix=f'tf{BASE_TIMEFRAME_MIN}_')

    for tf in CONTEXT_TIMEFRAMES_MIN:
        logging.info(f"Обработка контекстного таймфрейма: {tf} минут")

        df_context = resample_data(df_minute, tf)

        logging.info(f"Добавление всех индикаторов для {tf}-минутного таймфрейма...")
        df_context = add_all_technical_indicators(df_context, prefix=f'tf{tf}_')

        feature_columns = [col for col in df_context.columns if col.startswith(f'tf{tf}_')]
        # Бар старшего таймфрейма закрывается только к концу своего интервала,
        # поэтому сдвигаем на один бар: строка t получает данные предыдущего закрытого бара.
        df_context_features = df_context[feature_columns].shift(1)

        logging.info(f"Объединение {tf}-минутных фичей с базовым датафреймом...")
        df_base = pd.merge_asof(
            left=df_base,
            right=df_context_features,
            left_index=True,
            right_index=True,
            direction='backward'
        )

    # Финальная очистка и сохранение
    logging.info("Финальная очистка данных (удаление NaN)...")
    # Надо, а то в начале будут оставаться отсутствующие значения
    df_base.dropna(inplace=True)

    logging.info(f"Итоговый размер датасета с фичами: {df_base.shape}")
    print("\nПример финальных данных с фичами с разных таймфреймов:")
    pd.set_option('display.max_columns', None)
    print(df_base.head())

    logging.info(f"Сохранение результата в {OUTPUT_FEATURE_DATA_PATH}...")
    df_base.to_csv(OUTPUT_FEATURE_DATA_PATH)
    logging.info("Процесс создания фичей успешно завершен!")

if __name__ == '__main__':
    run_feature_engineering()
