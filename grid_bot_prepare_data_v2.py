import pandas as pd
import ta
import logging

INPUT_MINUTE_DATA_PATH = 'data/ETHUSDT_1m_data.csv'
OUTPUT_FEATURE_DATA_PATH = 'data/adaptive_grid_features_1m_full.csv'

# Основной таймфрейм
BASE_TIMEFRAME_MIN = 1

# Старшие таймфреймы для контекста
CONTEXT_TIMEFRAMES_MIN = [5, 15, 60]

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def resample_data(df: pd.DataFrame, timeframe_min: int) -> pd.DataFrame:
    """Преобразует данные в заданный таймфрейм."""
    logging.info(f"Передискретизация данных в {timeframe_min}-минутный таймфрейм...")
    agg_rules = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    resampled_df = df.resample(f'{timeframe_min}T').agg(agg_rules)
    resampled_df.dropna(inplace=True)
    logging.info(f"Передискретизация завершена. Получено {len(resampled_df)} свечей.")
    return resampled_df

def add_all_technical_indicators(df: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """Добавляет все технические индикаторы из библиотеки `ta`."""
    original_columns = set(df.columns)
    ta.add_all_ta_features(df, open="open", high="high", low="low", close="close", volume="volume", fillna=True)
    new_columns = set(df.columns) - original_columns
    rename_dict = {col: f"{prefix}{col}" for col in new_columns}
    df.rename(columns=rename_dict, inplace=True)
    logging.info(f"Добавлено {len(new_columns)} признаков с префиксом '{prefix}'.")
    return df

def run_feature_engineering():
    """Главная функция, которая запускает весь процесс создания фичей."""
    logging.info(f"Загрузка минутных данных из {INPUT_MINUTE_DATA_PATH}...")
    try:
        # Загружаем и сразу готовим базовый датафрейм
        df_base = pd.read_csv(INPUT_MINUTE_DATA_PATH, header=None)
        df_base.columns = ['open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_asset_volume',
                           'number_of_trades', 'taker_by_base_asset_volume', 'taker_by_quote_asset_volume', 'ignore']
        df_base['open_time'] = pd.to_datetime(df_base['open_time'], unit='ms')
        df_base.set_index('open_time', inplace=True)
        df_base = df_base[['open', 'high', 'low', 'close', 'volume']]
        df_base = df_base.apply(pd.to_numeric)
        logging.info(f"Загружено {len(df_base)} минутных свечей.")
    except FileNotFoundError:
        logging.error(f"Файл с минутными данными не найден. Проверьте путь: {INPUT_MINUTE_DATA_PATH}")
        return

    logging.info(f"Добавление всех индикаторов для основного 1-минутного таймфрейма...")
    df_base = add_all_technical_indicators(df_base, prefix=f'tf{BASE_TIMEFRAME_MIN}_')

    for tf in CONTEXT_TIMEFRAMES_MIN:
        logging.info(f"Обработка контекстного таймфрейма: {tf} минут")

        # Для создания контекстных данных используем исходный df_base, но без фичей
        df_context_raw = df_base[['open', 'high', 'low', 'close', 'volume']]
        df_context = resample_data(df_context_raw, tf)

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
