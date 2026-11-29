import pandas as pd
import numpy as np
import ta
import os

CSV_FILE_PATH = os.path.expanduser('~/PycharmProjects/Assistant_v4/data/ETHUSDT_DATA.csv')
OUTPUT_CSV_PATH = 'data/ETH_data_for_train_v1.csv'

# Параметры стратегии
ATR_LEN = 14
ADX_LEN = 14
EMA_SHORT = 20
EMA_MEDIUM = 50
VOLUME_MA_LEN = 20
CANDLE_SIZE_MULT = 1.5  # Свеча >= 1.5 * ATR
VOLUME_SPIKE_MULT = 2.0  # Объем >= средний + 2 * std
IMPULSE_CANDLE_PERC = 0.005  # Движение в свече >= 0.5%
TARGET_PERC = 0.007  # Тейк-профит +0.7%
STOP_PERC = 0.0035  # Стоп-лосс -0.35%
LOOKAHEAD_HOURS = 6  # Горизонт прогноза 6 часов

def normalize_timestamp(ts: int) -> int:
    """
    Приводит временную метку к миллисекундам,
    независимо от того, была она в мс или мкс.
    """
    # Если число очень большое (типично для микросекунд), делим на 1000.
    if ts > 10 ** 12:  # Порог для миллисекунд (1 трлн)
        return ts // 1000
    return ts

def load_and_prepare_data(file_path: str) -> pd.DataFrame:
    """
    Загружает и подготавливает данные из CSV-файла формата Binance,
    используя логику обработки таймстампов.
    """
    print(f"Загрузка данных из файла: {file_path}")
    if not os.path.exists(file_path):
        print(f"Ошибка: Файл не найден по пути: {file_path}")
        return pd.DataFrame()

    df = pd.read_csv(file_path, header=None)
    columns_names = [
        'open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time',
        'quote_asset_volume', 'number_of_trades', 'taker_by_base_asset_volume',
        'taker_by_quote_asset_volume', 'ignore'
    ]
    df.columns = columns_names

    print("Нормализация таймстампов...")
    df['open_time'] = df['open_time'].apply(normalize_timestamp)

    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
    df.set_index('open_time', inplace=True)

    df = df[['open', 'high', 'low', 'close', 'volume']]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df.dropna(inplace=True)

    print("Данные успешно загружены и очищены.")
    return df

def create_impulse_strategy_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Создает фичи с помощью библиотеки 'ta' и размечает данные по импульсной стратегии.
    """
    if df.empty:
        return df

    print("\nРасчет технических индикаторов с помощью библиотеки 'ta'...")
    ta.add_all_ta_features(
        df, open="open", high="high", low="low", close="close", volume="volume", fillna=True
    )
    print(f"Добавлено {len(df.columns) - 5} колонок с индикаторами.")

    print("\nПриступаем к разметке данных по импульсной стратегии...")

    atr_col = 'volatility_atr'
    adx_col = 'trend_adx'
    ema_short_col = 'trend_ema_fast'  # ta обычно создает fast/slow
    ema_medium_col = 'trend_ema_slow'  # ta обычно создает fast/slow

    df['ema_short'] = ta.trend.EMAIndicator(df['close'], window=EMA_SHORT, fillna=True).ema_indicator()
    df['ema_medium'] = ta.trend.EMAIndicator(df['close'], window=EMA_MEDIUM, fillna=True).ema_indicator()
    df['adx'] = ta.trend.ADXIndicator(df['high'], df['low'], df['close'], window=ADX_LEN, fillna=True).adx()

    # Определение импульсов
    df['volume_ma'] = df['volume'].rolling(window=VOLUME_MA_LEN).mean()
    df['volume_std'] = df['volume'].rolling(window=VOLUME_MA_LEN).std()
    df['candle_range'] = df['high'] - df['low']

    is_volume_spike = df['volume'] >= (df['volume_ma'] + VOLUME_SPIKE_MULT * df['volume_std'])
    is_large_candle = df['candle_range'] >= (df[atr_col] * CANDLE_SIZE_MULT)
    is_strong_move = abs(df['close'] - df['open']) / df['open'] >= IMPULSE_CANDLE_PERC

    df['is_impulse'] = is_volume_spike & is_large_candle & is_strong_move
    df['impulse_direction'] = np.sign(df['close'] - df['open'])

    # Разметка целевой переменной (Target)
    df['target'] = 0
    impulse_indices = df[df['is_impulse']].index
    print(f"Найдено {len(impulse_indices)} потенциальных импульсов. Проверяем цели...")

    for i in impulse_indices:
        impulse_row = df.loc[i]
        direction = impulse_row['impulse_direction']
        if direction == 0: continue

        entry_price = impulse_row['close']
        end_time = i + pd.Timedelta(hours=LOOKAHEAD_HOURS)
        future_candles = df.loc[(df.index > i) & (df.index <= end_time)]
        if future_candles.empty: continue

        take_profit_price = entry_price * (1 + TARGET_PERC * direction)
        stop_loss_price = entry_price * (1 - STOP_PERC * direction)
        target_hit = False

        for _, future_row in future_candles.iterrows():
            if direction == 1:  # Лонг
                if future_row['high'] >= take_profit_price: target_hit = True; break
                if future_row['low'] <= stop_loss_price: break
            elif direction == -1:  # Шорт
                if future_row['low'] <= take_profit_price: target_hit = True; break
                if future_row['high'] >= stop_loss_price: break

        if target_hit:
            df.loc[i, 'target'] = 1

    print("Разметка завершена.")

    # Финальная подготовка данных
    df['long_trend_filter'] = (df['ema_short'] > df['ema_medium']) & (df['adx'] > 20)
    df['short_trend_filter'] = (df['ema_short'] < df['ema_medium']) & (df['adx'] > 20)

    df.drop(columns=['volume_ma', 'volume_std', 'candle_range'], inplace=True)

    return df

if __name__ == "__main__":
    raw_data = load_and_prepare_data(CSV_FILE_PATH)
    if not raw_data.empty:
        final_dataset = create_impulse_strategy_dataset(raw_data.copy())

        # Анализ и сохранение результатов
        print("\nИтоговые результаты")
        print(f"Итоговый размер данных: {final_dataset.shape}")

        impulse_events = final_dataset[final_dataset['is_impulse']]
        print(f"\nВсего найдено и размечено импульсов: {len(impulse_events)}")

        if not impulse_events.empty:
            print(f"Из них прибыльных (target=1): {impulse_events['target'].sum()}")
            win_rate = impulse_events['target'].mean() * 100
            print(f"Процент прибыльных сигналов (Win Rate): {win_rate:.2f}%")

        # Сохранение результата
        try:
            output_dir = os.path.dirname(OUTPUT_CSV_PATH)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)

            final_dataset.to_csv(OUTPUT_CSV_PATH)
            print(f"\nОбработанные данные сохранены в файл: '{OUTPUT_CSV_PATH}'")
        except Exception as e:
            print(f"\nОшибка при сохранении файла: {e}")
