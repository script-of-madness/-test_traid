"""
Модуль для исторического анализа и визуализации торговых данных
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from loguru import logger
import json

from api_client import api_client
from data_collector import data_collector
from ml_models import ModelFactory, ModelEnsemble
from utils import get_trading_instruments


class HistoricalAnalyzer:
    """Анализатор исторических данных с визуализацией"""
    
    def __init__(self):
        self.model_factory = ModelFactory()
        self.ensemble = None
        
    async def load_historical_data(
        self, 
        figi: str, 
        days: int = 365,
        interval: str = "1day"
    ) -> pd.DataFrame:
        """Загрузить исторические данные"""
        logger.info(f"Загрузка исторических данных для {figi} за {days} дней")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Получить свечи
        candles = await api_client.get_candles(
            figi=figi,
            from_=start_date,
            to=end_date,
            interval=interval
        )
        
        if not candles:
            raise ValueError(f"Не удалось получить данные для {figi}")
        
        # Преобразовать в DataFrame
        df = pd.DataFrame(candles)
        df['time'] = pd.to_datetime(df['time'])
        df.set_index('time', inplace=True)
        
        # Добавить технические индикаторы
        df = data_collector.add_technical_indicators(df)
        
        logger.info(f"Загружено {len(df)} свечей для {figi}")
        return df
    
    def create_price_chart(
        self, 
        df: pd.DataFrame, 
        ticker: str,
        show_indicators: bool = True,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Создать интерактивный график цены с индикаторами"""
        
        # Основной график цены
        fig = make_subplots(
            rows=4, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=[
                f'{ticker} - Цена и объем',
                'MACD',
                'RSI',
                'Bollinger Bands'
            ],
            row_heights=[0.4, 0.2, 0.2, 0.2]
        )
        
        # Свечи
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df['open'],
                high=df['high'],
                low=df['low'],
                close=df['close'],
                name='Цена',
                increasing_line_color='#00ff00',
                decreasing_line_color='#ff0000'
            ),
            row=1, col=1
        )
        
        # Объем
        colors = ['red' if close < open else 'green' 
                 for close, open in zip(df['close'], df['open'])]
        
        fig.add_trace(
            go.Bar(
                x=df.index,
                y=df['volume'],
                name='Объем',
                marker_color=colors,
                opacity=0.7
            ),
            row=1, col=1
        )
        
        if show_indicators:
            # MACD
            if 'macd' in df.columns:
                fig.add_trace(
                    go.Scatter(x=df.index, y=df['macd'], name='MACD', line=dict(color='blue')),
                    row=2, col=1
                )
                fig.add_trace(
                    go.Scatter(x=df.index, y=df['macd_signal'], name='MACD Signal', line=dict(color='red')),
                    row=2, col=1
                )
                fig.add_trace(
                    go.Scatter(x=df.index, y=df['macd_histogram'], name='MACD Hist', 
                              mode='lines+markers', marker=dict(size=4)),
                    row=2, col=1
                )
            
            # RSI
            if 'rsi' in df.columns:
                fig.add_trace(
                    go.Scatter(x=df.index, y=df['rsi'], name='RSI', line=dict(color='purple')),
                    row=3, col=1
                )
                # Уровни перекупленности/перепроданности
                fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
                fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
            
            # Bollinger Bands
            if 'bb_upper' in df.columns:
                fig.add_trace(
                    go.Scatter(x=df.index, y=df['bb_upper'], name='BB Upper', 
                              line=dict(color='gray', dash='dash')),
                    row=4, col=1
                )
                fig.add_trace(
                    go.Scatter(x=df.index, y=df['bb_middle'], name='BB Middle', 
                              line=dict(color='blue')),
                    row=4, col=1
                )
                fig.add_trace(
                    go.Scatter(x=df.index, y=df['bb_lower'], name='BB Lower', 
                              line=dict(color='gray', dash='dash')),
                    row=4, col=1
                )
                fig.add_trace(
                    go.Scatter(x=df.index, y=df['close'], name='Close', 
                              line=dict(color='black')),
                    row=4, col=1
                )
        
        # Настройка макета
        fig.update_layout(
            title=f'Исторический анализ {ticker}',
            xaxis_rangeslider_visible=False,
            height=800,
            showlegend=True,
            template='plotly_white'
        )
        
        # Настройка осей
        fig.update_xaxes(title_text="Дата", row=4, col=1)
        fig.update_yaxes(title_text="Цена (₽)", row=1, col=1)
        fig.update_yaxes(title_text="MACD", row=2, col=1)
        fig.update_yaxes(title_text="RSI", row=3, col=1)
        fig.update_yaxes(title_text="Цена (₽)", row=4, col=1)
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"График сохранен: {save_path}")
        
        return fig
    
    async def blind_test_model(
        self,
        figi: str,
        ticker: str,
        start_date: datetime,
        end_date: datetime,
        model_type: str = "ensemble",
        lookback: int = 60
    ) -> Dict[str, Any]:
        """Слепое тестирование модели на исторических данных"""
        
        logger.info(f"Слепое тестирование модели {model_type} для {ticker}")
        logger.info(f"Период: {start_date.date()} - {end_date.date()}")
        
        # Загрузить данные за больший период для обучения
        train_days = (end_date - start_date).days + 365
        df_full = await self.load_historical_data(figi, train_days)
        
        # Разделить на обучающую и тестовую выборки
        train_end = start_date
        test_start = start_date
        test_end = end_date
        
        train_data = df_full[df_full.index < train_end]
        test_data = df_full[(df_full.index >= test_start) & (df_full.index <= test_end)]
        
        if len(train_data) < lookback * 2:
            raise ValueError("Недостаточно данных для обучения")
        
        if len(test_data) < lookback:
            raise ValueError("Недостаточно данных для тестирования")
        
        logger.info(f"Обучающих данных: {len(train_data)}")
        logger.info(f"Тестовых данных: {len(test_data)}")
        
        # Подготовить данные для обучения
        feature_columns = [col for col in train_data.columns 
                          if col not in ['open', 'high', 'low', 'close', 'volume', 'time']]
        
        X_train, y_train = self._prepare_sequences(
            train_data[feature_columns].values, 
            train_data['close'].values, 
            lookback
        )
        
        # Обучить модель
        if model_type == "ensemble":
            model = ModelEnsemble(lookback=lookback, features=len(feature_columns))
            model.train(X_train, y_train, epochs=50, verbose=0)
        else:
            model = self.model_factory.create_model(model_type, lookback, len(feature_columns))
            model.train(X_train, y_train, epochs=50, verbose=0)
        
        # Тестирование
        predictions = []
        actual_prices = []
        trading_signals = []
        positions = []
        portfolio_value = 100000  # Начальный капитал
        position_size = 0
        entry_price = 0
        
        for i in range(lookback, len(test_data)):
            # Подготовить данные для предсказания
            X_test = test_data[feature_columns].iloc[i-lookback:i].values.reshape(1, lookback, -1)
            
            # Получить предсказание
            if model_type == "ensemble":
                prediction = model.predict(X_test)[0]
            else:
                prediction = model.predict(X_test)[0]
            
            current_price = test_data['close'].iloc[i]
            predictions.append(prediction)
            actual_prices.append(current_price)
            
            # Торговая логика
            signal = 0
            if prediction > 0.01:  # Покупка
                signal = 1
                if position_size == 0:  # Открыть позицию
                    position_size = portfolio_value * 0.1 / current_price  # 10% капитала
                    entry_price = current_price
                    positions.append({
                        'date': test_data.index[i],
                        'action': 'BUY',
                        'price': current_price,
                        'size': position_size
                    })
            elif prediction < -0.01:  # Продажа
                signal = -1
                if position_size > 0:  # Закрыть позицию
                    pnl = (current_price - entry_price) * position_size
                    portfolio_value += pnl
                    positions.append({
                        'date': test_data.index[i],
                        'action': 'SELL',
                        'price': current_price,
                        'size': position_size,
                        'pnl': pnl
                    })
                    position_size = 0
            
            trading_signals.append(signal)
        
        # Рассчитать метрики
        results = self._calculate_metrics(
            predictions, actual_prices, trading_signals, positions, portfolio_value
        )
        
        # Добавить данные для визуализации
        results['test_data'] = test_data
        results['predictions'] = predictions
        results['trading_signals'] = trading_signals
        results['positions'] = positions
        
        logger.info(f"Тестирование завершено. Итоговая стоимость портфеля: {portfolio_value:.2f} ₽")
        
        return results
    
    def _prepare_sequences(self, X: np.ndarray, y: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
        """Подготовить последовательности для обучения"""
        X_sequences = []
        y_sequences = []
        
        for i in range(lookback, len(X)):
            X_sequences.append(X[i-lookback:i])
            y_sequences.append(y[i])
        
        return np.array(X_sequences), np.array(y_sequences)
    
    def _calculate_metrics(
        self, 
        predictions: List[float], 
        actual_prices: List[float], 
        signals: List[int], 
        positions: List[Dict], 
        final_value: float
    ) -> Dict[str, Any]:
        """Рассчитать метрики качества"""
        
        # Метрики прогнозирования
        mae = np.mean(np.abs(np.array(predictions) - np.array(actual_prices)))
        mse = np.mean((np.array(predictions) - np.array(actual_prices)) ** 2)
        rmse = np.sqrt(mse)
        
        # Торговые метрики
        total_trades = len([p for p in positions if 'pnl' in p])
        profitable_trades = len([p for p in positions if 'pnl' in p and p['pnl'] > 0])
        win_rate = profitable_trades / total_trades if total_trades > 0 else 0
        
        total_pnl = sum([p.get('pnl', 0) for p in positions])
        max_drawdown = self._calculate_max_drawdown(actual_prices)
        
        # Sharpe ratio (упрощенный)
        returns = np.diff(actual_prices) / actual_prices[:-1]
        sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'total_trades': total_trades,
            'profitable_trades': profitable_trades,
            'win_rate': win_rate,
            'total_pnl': total_pnl,
            'final_portfolio_value': final_value,
            'total_return': (final_value - 100000) / 100000 * 100,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio
        }
    
    def _calculate_max_drawdown(self, prices: List[float]) -> float:
        """Рассчитать максимальную просадку"""
        peak = prices[0]
        max_dd = 0
        
        for price in prices:
            if price > peak:
                peak = price
            dd = (peak - price) / peak
            if dd > max_dd:
                max_dd = dd
        
        return max_dd * 100
    
    def create_blind_test_chart(
        self, 
        results: Dict[str, Any], 
        ticker: str,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Создать график результатов слепого тестирования"""
        
        test_data = results['test_data']
        predictions = results['predictions']
        signals = results['trading_signals']
        positions = results['positions']
        
        # Создать подграфики
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=[
                f'{ticker} - Цена, прогнозы и сигналы',
                'Торговые сигналы',
                'Кумулятивная доходность'
            ],
            row_heights=[0.5, 0.25, 0.25]
        )
        
        # Основной график цены
        fig.add_trace(
            go.Scatter(
                x=test_data.index,
                y=test_data['close'],
                name='Фактическая цена',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        
        # Прогнозы (сдвинутые на lookback)
        lookback = 60
        pred_dates = test_data.index[lookback:]
        pred_values = predictions
        
        fig.add_trace(
            go.Scatter(
                x=pred_dates,
                y=pred_values,
                name='Прогнозы модели',
                line=dict(color='red', width=1, dash='dash')
            ),
            row=1, col=1
        )
        
        # Торговые позиции
        buy_positions = [p for p in positions if p['action'] == 'BUY']
        sell_positions = [p for p in positions if p['action'] == 'SELL']
        
        if buy_positions:
            fig.add_trace(
                go.Scatter(
                    x=[p['date'] for p in buy_positions],
                    y=[p['price'] for p in buy_positions],
                    mode='markers',
                    marker=dict(symbol='triangle-up', size=10, color='green'),
                    name='Покупки'
                ),
                row=1, col=1
            )
        
        if sell_positions:
            fig.add_trace(
                go.Scatter(
                    x=[p['date'] for p in sell_positions],
                    y=[p['price'] for p in sell_positions],
                    mode='markers',
                    marker=dict(symbol='triangle-down', size=10, color='red'),
                    name='Продажи'
                ),
                row=1, col=1
            )
        
        # Торговые сигналы
        signal_dates = test_data.index[lookback:]
        fig.add_trace(
            go.Scatter(
                x=signal_dates,
                y=signals,
                mode='lines+markers',
                name='Торговые сигналы',
                line=dict(color='purple', width=1)
            ),
            row=2, col=1
        )
        
        # Кумулятивная доходность
        portfolio_values = [100000]  # Начальный капитал
        current_value = 100000
        
        for i, pos in enumerate(positions):
            if 'pnl' in pos:
                current_value += pos['pnl']
                portfolio_values.append(current_value)
        
        if len(portfolio_values) > 1:
            fig.add_trace(
                go.Scatter(
                    x=[p['date'] for p in positions if 'pnl' in p],
                    y=portfolio_values[1:],
                    name='Стоимость портфеля',
                    line=dict(color='green', width=2)
                ),
                row=3, col=1
            )
        
        # Настройка макета
        fig.update_layout(
            title=f'Результаты слепого тестирования {ticker}',
            height=900,
            showlegend=True,
            template='plotly_white'
        )
        
        # Настройка осей
        fig.update_xaxes(title_text="Дата", row=3, col=1)
        fig.update_yaxes(title_text="Цена (₽)", row=1, col=1)
        fig.update_yaxes(title_text="Сигнал", row=2, col=1)
        fig.update_yaxes(title_text="Стоимость (₽)", row=3, col=1)
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"График слепого тестирования сохранен: {save_path}")
        
        return fig
    
    def create_metrics_dashboard(self, results: Dict[str, Any], ticker: str) -> go.Figure:
        """Создать дашборд с метриками"""
        
        metrics = [
            ('MAE', results['mae']),
            ('RMSE', results['rmse']),
            ('Win Rate', f"{results['win_rate']:.1%}"),
            ('Total Trades', results['total_trades']),
            ('Total P&L', f"{results['total_pnl']:.2f} ₽"),
            ('Total Return', f"{results['total_return']:.2f}%"),
            ('Max Drawdown', f"{results['max_drawdown']:.2f}%"),
            ('Sharpe Ratio', f"{results['sharpe_ratio']:.2f}")
        ]
        
        fig = go.Figure(data=[
            go.Bar(
                x=[m[0] for m in metrics],
                y=[m[1] if isinstance(m[1], (int, float)) else 0 for m in metrics],
                text=[str(m[1]) for m in metrics],
                textposition='auto',
                marker_color=['blue', 'green', 'orange', 'red', 'purple', 'brown', 'pink', 'gray']
            )
        ])
        
        fig.update_layout(
            title=f'Метрики качества модели для {ticker}',
            xaxis_title='Метрика',
            yaxis_title='Значение',
            template='plotly_white'
        )
        
        return fig


# Глобальный экземпляр анализатора
historical_analyzer = HistoricalAnalyzer()