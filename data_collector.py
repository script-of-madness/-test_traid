"""
Модуль для сбора и обработки рыночных данных
"""
import asyncio
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from loguru import logger

from api_client import api_client


class DataCollector:
    """Класс для сбора и обработки рыночных данных"""
    
    def __init__(self):
        self.historical_data = {}
        self.real_time_data = {}
    
    async def collect_historical_data(
        self,
        figi: str,
        days: int = 365,
        interval: str = "hour"
    ) -> pd.DataFrame:
        """
        Собрать исторические данные
        
        Args:
            figi: FIGI инструмента
            days: Количество дней истории
            interval: Интервал свечей
            
        Returns:
            DataFrame с историческими данными
        """
        logger.info(f"Сбор исторических данных для {figi}")
        
        to_date = datetime.now()
        from_date = to_date - timedelta(days=days)
        
        candles = await api_client.get_candles(figi, from_date, to_date, interval)
        
        if not candles:
            logger.warning(f"Не удалось получить данные для {figi}")
            return pd.DataFrame()
        
        df = pd.DataFrame(candles)
        df['time'] = pd.to_datetime(df['time'])
        df.set_index('time', inplace=True)
        df.sort_index(inplace=True)
        
        # Добавляем технические индикаторы
        df = self._add_technical_indicators(df)
        
        logger.info(f"Собрано {len(df)} свечей для {figi}")
        self.historical_data[figi] = df
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавить технические индикаторы
        
        Args:
            df: DataFrame с ценами
            
        Returns:
            DataFrame с индикаторами
        """
        # SMA (Simple Moving Average)
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        df['sma_200'] = df['close'].rolling(window=200).mean()
        
        # EMA (Exponential Moving Average)
        df['ema_12'] = df['close'].ewm(span=12, adjust=False).mean()
        df['ema_26'] = df['close'].ewm(span=26, adjust=False).mean()
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # RSI (Relative Strength Index)
        df['rsi'] = self._calculate_rsi(df['close'], 14)
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        
        # Stochastic Oscillator
        df['stoch_k'], df['stoch_d'] = self._calculate_stochastic(df, 14)
        
        # ATR (Average True Range)
        df['atr'] = self._calculate_atr(df, 14)
        
        # Volume indicators
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # Price changes
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Volatility
        df['volatility'] = df['returns'].rolling(window=20).std()
        
        # Support and Resistance levels
        df['support'] = df['low'].rolling(window=20).min()
        df['resistance'] = df['high'].rolling(window=20).max()
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Вычислить RSI"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_stochastic(
        self,
        df: pd.DataFrame,
        period: int = 14
    ) -> tuple[pd.Series, pd.Series]:
        """Вычислить Stochastic Oscillator"""
        low_min = df['low'].rolling(window=period).min()
        high_max = df['high'].rolling(window=period).max()
        
        stoch_k = 100 * ((df['close'] - low_min) / (high_max - low_min))
        stoch_d = stoch_k.rolling(window=3).mean()
        
        return stoch_k, stoch_d
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Вычислить ATR (Average True Range)"""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        
        return atr
    
    def prepare_features(self, df: pd.DataFrame, lookback: int = 60) -> tuple:
        """
        Подготовить признаки для модели
        
        Args:
            df: DataFrame с данными
            lookback: Количество временных шагов для прогноза
            
        Returns:
            X, y для обучения модели
        """
        # Выбираем релевантные признаки
        feature_columns = [
            'open', 'high', 'low', 'close', 'volume',
            'sma_20', 'sma_50', 'sma_200',
            'ema_12', 'ema_26',
            'macd', 'macd_signal', 'macd_hist',
            'rsi', 'stoch_k', 'stoch_d',
            'bb_upper', 'bb_middle', 'bb_lower',
            'atr', 'volatility',
            'volume_ratio',
            'returns', 'log_returns',
        ]
        
        # Удаляем NaN
        df_clean = df[feature_columns].dropna()
        
        if len(df_clean) < lookback + 1:
            logger.warning("Недостаточно данных для создания признаков")
            return None, None
        
        # Создаем последовательности
        X, y = [], []
        
        for i in range(lookback, len(df_clean)):
            X.append(df_clean.iloc[i-lookback:i].values)
            # Предсказываем изменение цены на следующий период
            y.append(df_clean['close'].iloc[i] / df_clean['close'].iloc[i-1] - 1)
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"Подготовлено {len(X)} образцов для обучения")
        
        return X, y
    
    async def get_real_time_data(self, figi: str) -> Dict:
        """
        Получить данные в реальном времени
        
        Args:
            figi: FIGI инструмента
            
        Returns:
            Словарь с текущими данными
        """
        try:
            prices = await api_client.get_last_prices([figi])
            
            if figi in prices:
                self.real_time_data[figi] = {
                    'price': prices[figi],
                    'timestamp': datetime.now(),
                }
                
                return self.real_time_data[figi]
            
            return {}
        except Exception as e:
            logger.error(f"Ошибка получения данных в реальном времени: {e}")
            return {}
    
    def get_available_features(self) -> List[str]:
        """Получить список доступных признаков"""
        return [
            'open', 'high', 'low', 'close', 'volume',
            'sma_20', 'sma_50', 'sma_200',
            'ema_12', 'ema_26',
            'macd', 'macd_signal', 'macd_hist',
            'rsi', 'stoch_k', 'stoch_d',
            'bb_upper', 'bb_middle', 'bb_lower',
            'atr', 'volatility',
            'volume_ratio',
            'returns', 'log_returns',
        ]


# Глобальный экземпляр коллектора данных
data_collector = DataCollector()
