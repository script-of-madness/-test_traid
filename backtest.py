"""
Скрипт для бэктестинга торговой стратегии с визуализацией
"""
import asyncio
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from loguru import logger

from data_collector import data_collector
from ml_models import ModelEnsemble, ModelFactory
from trading_engine import TradingEngine, TradeMode


async def run_backtest(
    figi: str,
    ticker: str,
    start_date: datetime,
    end_date: datetime,
    initial_balance: float = 100000.0,
    model_type: str = "ensemble",
    lookback: int = 60,
    create_charts: bool = True
) -> Dict:
    """
    Запустить бэктест стратегии с визуализацией
    
    Args:
        figi: FIGI инструмента
        ticker: Тикер
        start_date: Начальная дата
        end_date: Конечная дата
        initial_balance: Начальный баланс
        model_type: Тип модели (ensemble, lstm, transformer, hybrid)
        lookback: Период анализа
        create_charts: Создавать ли графики
        
    Returns:
        Словарь с результатами бэктеста
    """
    logger.info(f"Запуск бэктеста для {ticker} с {start_date} по {end_date}")
    logger.info(f"Модель: {model_type}, Период анализа: {lookback} дней")
    
    # Собрать исторические данные (больше данных для обучения)
    train_days = (end_date - start_date).days + 365
    df_full = await data_collector.collect_historical_data(figi, days=train_days)
    
    if df_full.empty:
        logger.error(f"Не удалось собрать данные для {ticker}")
        return {}
    
    # Разделить на обучающую и тестовую выборки
    train_data = df_full[df_full.index < start_date]
    test_data = df_full[(df_full.index >= start_date) & (df_full.index <= end_date)]
    
    if len(train_data) < lookback * 2:
        logger.error(f"Недостаточно данных для обучения")
        return {}
    
    if len(test_data) < 100:
        logger.error(f"Недостаточно данных для бэктеста")
        return {}
    
    logger.info(f"Обучающих данных: {len(train_data)}")
    logger.info(f"Тестовых данных: {len(test_data)}")
    
    # Подготовить данные для обучения
    feature_columns = [col for col in train_data.columns 
                      if col not in ['open', 'high', 'low', 'close', 'volume', 'time']]
    
    X_train, y_train = _prepare_sequences(
        train_data[feature_columns].values, 
        train_data['close'].values, 
        lookback
    )
    
    # Обучить модель
    if model_type == "ensemble":
        model = ModelEnsemble(lookback=lookback, features=len(feature_columns))
        model.train(X_train, y_train, epochs=50, verbose=0)
    else:
        model_factory = ModelFactory()
        model = model_factory.create_model(model_type, lookback, len(feature_columns))
        model.train(X_train, y_train, epochs=50, verbose=0)
    
    # Запустить бэктест
    results = await _run_backtest_simulation(
        test_data, model, feature_columns, lookback, initial_balance, model_type
    )
    
    # Добавить метаданные
    results['ticker'] = ticker
    results['start_date'] = start_date
    results['end_date'] = end_date
    results['model_type'] = model_type
    results['lookback'] = lookback
    results['test_data'] = test_data
    
    # Создать графики
    if create_charts:
        chart_path = await _create_backtest_charts(results, ticker)
        results['chart_path'] = chart_path
    
    logger.info(f"Бэктест завершен. Итоговая доходность: {results['total_return']:.2f}%")
    
    return results


def _prepare_sequences(X: np.ndarray, y: np.ndarray, lookback: int) -> tuple:
    """Подготовить последовательности для обучения"""
    X_sequences = []
    y_sequences = []
    
    for i in range(lookback, len(X)):
        X_sequences.append(X[i-lookback:i])
        y_sequences.append(y[i])
    
    return np.array(X_sequences), np.array(y_sequences)


async def _run_backtest_simulation(
    test_data: pd.DataFrame,
    model,
    feature_columns: List[str],
    lookback: int,
    initial_balance: float,
    model_type: str
) -> Dict:
    """Запустить симуляцию бэктеста"""
    
    portfolio_value = initial_balance
    position_size = 0
    entry_price = 0
    trades = []
    portfolio_values = [initial_balance]
    predictions = []
    actual_prices = []
    signals = []
    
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
                trades.append({
                    'date': test_data.index[i],
                    'action': 'BUY',
                    'price': current_price,
                    'size': position_size,
                    'portfolio_value': portfolio_value
                })
        elif prediction < -0.01:  # Продажа
            signal = -1
            if position_size > 0:  # Закрыть позицию
                pnl = (current_price - entry_price) * position_size
                portfolio_value += pnl
                trades.append({
                    'date': test_data.index[i],
                    'action': 'SELL',
                    'price': current_price,
                    'size': position_size,
                    'pnl': pnl,
                    'portfolio_value': portfolio_value
                })
                position_size = 0
        
        signals.append(signal)
        portfolio_values.append(portfolio_value)
    
    # Рассчитать метрики
    metrics = _calculate_backtest_metrics(
        predictions, actual_prices, signals, trades, portfolio_values, initial_balance
    )
    
    return {
        'trades': trades,
        'portfolio_values': portfolio_values,
        'predictions': predictions,
        'actual_prices': actual_prices,
        'signals': signals,
        'final_portfolio_value': portfolio_value,
        **metrics
    }


def _calculate_backtest_metrics(
    predictions: List[float],
    actual_prices: List[float],
    signals: List[int],
    trades: List[Dict],
    portfolio_values: List[float],
    initial_balance: float
) -> Dict:
    """Рассчитать метрики бэктеста"""
    
    # Метрики прогнозирования
    mae = np.mean(np.abs(np.array(predictions) - np.array(actual_prices)))
    mse = np.mean((np.array(predictions) - np.array(actual_prices)) ** 2)
    rmse = np.sqrt(mse)
    
    # Торговые метрики
    closed_trades = [t for t in trades if 'pnl' in t]
    total_trades = len(closed_trades)
    profitable_trades = len([t for t in closed_trades if t['pnl'] > 0])
    win_rate = profitable_trades / total_trades if total_trades > 0 else 0
    
    total_pnl = sum([t.get('pnl', 0) for t in closed_trades])
    total_return = (portfolio_values[-1] - initial_balance) / initial_balance * 100
    
    # Максимальная просадка
    max_drawdown = _calculate_max_drawdown(portfolio_values)
    
    # Sharpe ratio
    returns = np.diff(portfolio_values) / portfolio_values[:-1]
    sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
    
    # Коэффициент прибыльности
    avg_win = np.mean([t['pnl'] for t in closed_trades if t['pnl'] > 0]) if profitable_trades > 0 else 0
    avg_loss = np.mean([t['pnl'] for t in closed_trades if t['pnl'] < 0]) if total_trades - profitable_trades > 0 else 0
    profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')
    
    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'total_trades': total_trades,
        'profitable_trades': profitable_trades,
        'win_rate': win_rate,
        'total_pnl': total_pnl,
        'total_return': total_return,
        'max_drawdown': max_drawdown,
        'sharpe_ratio': sharpe_ratio,
        'profit_factor': profit_factor,
        'avg_win': avg_win,
        'avg_loss': avg_loss
    }


def _calculate_max_drawdown(portfolio_values: List[float]) -> float:
    """Рассчитать максимальную просадку"""
    peak = portfolio_values[0]
    max_dd = 0
    
    for value in portfolio_values:
        if value > peak:
            peak = value
        dd = (peak - value) / peak
        if dd > max_dd:
            max_dd = dd
    
    return max_dd * 100


async def _create_backtest_charts(results: Dict, ticker: str) -> str:
    """Создать графики результатов бэктеста"""
    
    os.makedirs("results", exist_ok=True)
    
    # Создать интерактивный график
    fig = _create_backtest_plotly_chart(results, ticker)
    
    # Сохранить график
    chart_path = f"results/{ticker}_backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    fig.write_html(chart_path)
    
    logger.info(f"График бэктеста сохранен: {chart_path}")
    return chart_path


def _create_backtest_plotly_chart(results: Dict, ticker: str) -> go.Figure:
    """Создать интерактивный график бэктеста"""
    
    test_data = results['test_data']
    trades = results['trades']
    portfolio_values = results['portfolio_values']
    predictions = results['predictions']
    signals = results['signals']
    
    # Создать подграфики
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=[
            f'{ticker} - Цена, прогнозы и сделки',
            'Торговые сигналы',
            'Стоимость портфеля',
            'Доходность портфеля (%)'
        ],
        row_heights=[0.4, 0.2, 0.2, 0.2]
    )
    
    # Основной график цены
    fig.add_trace(
        go.Scatter(
            x=test_data.index,
            y=test_data['close'],
            name='Цена закрытия',
            line=dict(color='blue', width=2)
        ),
        row=1, col=1
    )
    
    # Прогнозы
    lookback = results['lookback']
    pred_dates = test_data.index[lookback:]
    fig.add_trace(
        go.Scatter(
            x=pred_dates,
            y=predictions,
            name='Прогнозы модели',
            line=dict(color='red', width=1, dash='dash')
        ),
        row=1, col=1
    )
    
    # Торговые сделки
    buy_trades = [t for t in trades if t['action'] == 'BUY']
    sell_trades = [t for t in trades if t['action'] == 'SELL']
    
    if buy_trades:
        fig.add_trace(
            go.Scatter(
                x=[t['date'] for t in buy_trades],
                y=[t['price'] for t in buy_trades],
                mode='markers',
                marker=dict(symbol='triangle-up', size=12, color='green'),
                name='Покупки'
            ),
            row=1, col=1
        )
    
    if sell_trades:
        fig.add_trace(
            go.Scatter(
                x=[t['date'] for t in sell_trades],
                y=[t['price'] for t in sell_trades],
                mode='markers',
                marker=dict(symbol='triangle-down', size=12, color='red'),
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
    
    # Стоимость портфеля
    portfolio_dates = [test_data.index[0]] + [t['date'] for t in trades if 'pnl' in t]
    fig.add_trace(
        go.Scatter(
            x=portfolio_dates,
            y=portfolio_values,
            name='Стоимость портфеля',
            line=dict(color='green', width=2)
        ),
        row=3, col=1
    )
    
    # Доходность портфеля
    returns = [(v - portfolio_values[0]) / portfolio_values[0] * 100 for v in portfolio_values]
    fig.add_trace(
        go.Scatter(
            x=portfolio_dates,
            y=returns,
            name='Доходность (%)',
            line=dict(color='orange', width=2)
        ),
        row=4, col=1
    )
    
    # Настройка макета
    fig.update_layout(
        title=f'Результаты бэктеста {ticker} - {results["model_type"].upper()}',
        height=1000,
        showlegend=True,
        template='plotly_white'
    )
    
    # Настройка осей
    fig.update_xaxes(title_text="Дата", row=4, col=1)
    fig.update_yaxes(title_text="Цена (₽)", row=1, col=1)
    fig.update_yaxes(title_text="Сигнал", row=2, col=1)
    fig.update_yaxes(title_text="Стоимость (₽)", row=3, col=1)
    fig.update_yaxes(title_text="Доходность (%)", row=4, col=1)
    
    return fig


def create_backtest_summary(results: Dict) -> str:
    """Создать текстовую сводку результатов бэктеста"""
    
    summary = f"""
╔══════════════════════════════════════════════════════════════╗
║                    РЕЗУЛЬТАТЫ БЭКТЕСТА                       ║
╚══════════════════════════════════════════════════════════════╝

📊 ОБЩАЯ ИНФОРМАЦИЯ:
   Инструмент: {results['ticker']}
   Период: {results['start_date'].strftime('%Y-%m-%d')} - {results['end_date'].strftime('%Y-%m-%d')}
   Модель: {results['model_type'].upper()}
   Период анализа: {results['lookback']} дней

💰 ФИНАНСОВЫЕ РЕЗУЛЬТАТЫ:
   Начальный капитал: 100,000.00 ₽
   Итоговая стоимость: {results['final_portfolio_value']:,.2f} ₽
   Общая доходность: {results['total_return']:+.2f}%
   Общий P&L: {results['total_pnl']:+,.2f} ₽

📈 ТОРГОВЫЕ МЕТРИКИ:
   Всего сделок: {results['total_trades']}
   Прибыльных сделок: {results['profitable_trades']}
   Процент прибыльных: {results['win_rate']:.1%}
   Средняя прибыль: {results['avg_win']:+.2f} ₽
   Средний убыток: {results['avg_loss']:+.2f} ₽
   Коэффициент прибыльности: {results['profit_factor']:.2f}

📊 РИСК-МЕТРИКИ:
   Максимальная просадка: {results['max_drawdown']:.2f}%
   Коэффициент Шарпа: {results['sharpe_ratio']:.2f}

🤖 КАЧЕСТВО ПРОГНОЗОВ:
   MAE: {results['mae']:.4f}
   RMSE: {results['rmse']:.4f}

"""
    
    return summary


async def run_comprehensive_backtest(
    ticker: str,
    start_date: str,
    end_date: str,
    model_types: List[str] = None,
    lookback_periods: List[int] = None
) -> Dict:
    """Запустить комплексный бэктест с разными моделями и параметрами"""
    
    if model_types is None:
        model_types = ["ensemble", "lstm", "transformer", "hybrid"]
    
    if lookback_periods is None:
        lookback_periods = [30, 60, 90]
    
    # Найти FIGI по тикеру
    from utils import get_trading_instruments
    instruments = get_trading_instruments()
    instrument = next((i for i in instruments if i['ticker'] == ticker), None)
    
    if not instrument:
        raise ValueError(f"Инструмент {ticker} не найден")
    
    # Парсинг дат
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    
    results = {}
    
    for model_type in model_types:
        results[model_type] = {}
        
        for lookback in lookback_periods:
            logger.info(f"Бэктест: {ticker}, {model_type}, {lookback} дней")
            
            try:
                result = await run_backtest(
                    figi=instrument['figi'],
                    ticker=ticker,
                    start_date=start_dt,
                    end_date=end_dt,
                    model_type=model_type,
                    lookback=lookback,
                    create_charts=True
                )
                
                results[model_type][lookback] = result
                
            except Exception as e:
                logger.error(f"Ошибка бэктеста {model_type}-{lookback}: {e}")
                results[model_type][lookback] = {'error': str(e)}
    
    # Создать сравнительный отчет
    comparison_chart = _create_comparison_chart(results, ticker)
    comparison_path = f"results/{ticker}_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    comparison_chart.write_html(comparison_path)
    
    results['comparison_chart'] = comparison_path
    
    return results


def _create_comparison_chart(results: Dict, ticker: str) -> go.Figure:
    """Создать сравнительный график результатов"""
    
    # Подготовить данные для сравнения
    model_names = []
    lookback_periods = []
    total_returns = []
    sharpe_ratios = []
    max_drawdowns = []
    win_rates = []
    
    for model_type, model_results in results.items():
        for lookback, result in model_results.items():
            if 'error' not in result:
                model_names.append(f"{model_type.upper()}-{lookback}")
                lookback_periods.append(lookback)
                total_returns.append(result.get('total_return', 0))
                sharpe_ratios.append(result.get('sharpe_ratio', 0))
                max_drawdowns.append(result.get('max_drawdown', 0))
                win_rates.append(result.get('win_rate', 0) * 100)
    
    # Создать подграфики
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[
            'Общая доходность (%)',
            'Коэффициент Шарпа',
            'Максимальная просадка (%)',
            'Процент прибыльных сделок (%)'
        ]
    )
    
    # График доходности
    fig.add_trace(
        go.Bar(
            x=model_names,
            y=total_returns,
            name='Доходность',
            marker_color=['green' if r > 0 else 'red' for r in total_returns]
        ),
        row=1, col=1
    )
    
    # График Шарпа
    fig.add_trace(
        go.Bar(
            x=model_names,
            y=sharpe_ratios,
            name='Шарп',
            marker_color='blue'
        ),
        row=1, col=2
    )
    
    # График просадки
    fig.add_trace(
        go.Bar(
            x=model_names,
            y=max_drawdowns,
            name='Просадка',
            marker_color='red'
        ),
        row=2, col=1
    )
    
    # График винрейта
    fig.add_trace(
        go.Bar(
            x=model_names,
            y=win_rates,
            name='Винрейт',
            marker_color='purple'
        ),
        row=2, col=2
    )
    
    fig.update_layout(
        title=f'Сравнение результатов бэктеста {ticker}',
        height=600,
        showlegend=False,
        template='plotly_white'
    )
    
    return fig


async def main():
    """Главная функция для запуска бэктеста"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Запуск бэктеста торговой стратегии')
    parser.add_argument('--ticker', required=True, help='Тикер инструмента')
    parser.add_argument('--start', required=True, help='Дата начала (YYYY-MM-DD)')
    parser.add_argument('--end', required=True, help='Дата окончания (YYYY-MM-DD)')
    parser.add_argument('--model', default='ensemble', help='Тип модели')
    parser.add_argument('--lookback', type=int, default=60, help='Период анализа')
    parser.add_argument('--comprehensive', action='store_true', help='Комплексный бэктест')
    
    args = parser.parse_args()
    
    if args.comprehensive:
        # Комплексный бэктест
        results = await run_comprehensive_backtest(
            ticker=args.ticker,
            start_date=args.start,
            end_date=args.end
        )
        
        print(f"Комплексный бэктест завершен. Результаты сохранены в results/")
        print(f"Сравнительный график: {results['comparison_chart']}")
        
    else:
        # Обычный бэктест
        from utils import get_trading_instruments
        
        instruments = get_trading_instruments()
        instrument = next((i for i in instruments if i['ticker'] == args.ticker), None)
        
        if not instrument:
            print(f"Инструмент {args.ticker} не найден")
            return
        
        start_dt = datetime.strptime(args.start, "%Y-%m-%d")
        end_dt = datetime.strptime(args.end, "%Y-%m-%d")
        
        results = await run_backtest(
            figi=instrument['figi'],
            ticker=args.ticker,
            start_date=start_dt,
            end_date=end_dt,
            model_type=args.model,
            lookback=args.lookback
        )
        
        print(create_backtest_summary(results))
        print(f"График сохранен: {results.get('chart_path', 'Не создан')}")


if __name__ == "__main__":
    asyncio.run(main())
    
    # Загрузить модели
    ensemble = ModelEnsemble()
    
    try:
        lstm_model = ModelFactory.create_model('lstm')
        lstm_model.load(f'models/{ticker}_lstm.h5')
        ensemble.add_model(lstm_model, weight=0.3)
        
        transformer_model = ModelFactory.create_model('transformer')
        transformer_model.load(f'models/{ticker}_transformer.h5')
        ensemble.add_model(transformer_model, weight=0.4)
        
        hybrid_model = ModelFactory.create_model('hybrid')
        hybrid_model.load(f'models/{ticker}_hybrid.h5')
        ensemble.add_model(hybrid_model, weight=0.3)
    except Exception as e:
        logger.error(f"Ошибка загрузки моделей: {e}")
        return {}
    
    # Симуляция торговли
    balance = initial_balance
    equity = initial_balance
    position = None
    trades = []
    
    lookback = 60
    
    for i in range(lookback, len(df)):
        current_row = df.iloc[i]
        current_price = current_row['close']
        current_time = df.index[i]
        
        # Подготовить данные для прогноза
        X, _ = data_collector.prepare_features(df.iloc[:i+1], lookback=lookback)
        
        if X is None or len(X) == 0:
            continue
        
        # Получить прогноз
        try:
            prediction = ensemble.predict(X[-1:])
            prediction = float(prediction[0])
        except:
            continue
        
        # Логика торговли
        if position is None:
            # Нет открытой позиции
            if prediction > 0.01:  # Прогноз роста > 1%
                # Открыть LONG
                position_size = balance * 0.95  # Использовать 95% баланса
                quantity = int(position_size / current_price)
                
                if quantity > 0:
                    position = {
                        'type': 'LONG',
                        'quantity': quantity,
                        'entry_price': current_price,
                        'entry_time': current_time,
                        'stop_loss': current_price * 0.98,
                        'take_profit': current_price * 1.04,
                    }
                    
                    balance -= position_size
                    logger.info(
                        f"{current_time}: Открыта LONG позиция {ticker} "
                        f"{quantity} лотов @ {current_price:.2f}, "
                        f"Прогноз: {prediction:.2%}"
                    )
            
            elif prediction < -0.01:  # Прогноз падения < -1%
                # Открыть SHORT
                position_size = balance * 0.95
                quantity = int(position_size / current_price)
                
                if quantity > 0:
                    position = {
                        'type': 'SHORT',
                        'quantity': quantity,
                        'entry_price': current_price,
                        'entry_time': current_time,
                        'stop_loss': current_price * 1.02,
                        'take_profit': current_price * 0.96,
                    }
                    
                    balance -= position_size
                    logger.info(
                        f"{current_time}: Открыта SHORT позиция {ticker} "
                        f"{quantity} лотов @ {current_price:.2f}, "
                        f"Прогноз: {prediction:.2%}"
                    )
        
        else:
            # Есть открытая позиция
            if position['type'] == 'LONG':
                # Проверить стоп-лосс
                if current_price <= position['stop_loss']:
                    pnl = (current_price - position['entry_price']) * position['quantity']
                    balance += position['entry_price'] * position['quantity'] + pnl
                    
                    trades.append({
                        'type': 'LONG',
                        'entry_time': position['entry_time'],
                        'exit_time': current_time,
                        'entry_price': position['entry_price'],
                        'exit_price': current_price,
                        'quantity': position['quantity'],
                        'pnl': pnl,
                        'reason': 'stop_loss',
                    })
                    
                    logger.info(
                        f"{current_time}: Закрыта LONG позиция {ticker}, "
                        f"PnL: {pnl:.2f} ₽, Причина: stop_loss"
                    )
                    
                    position = None
                
                # Проверить тейк-профит
                elif current_price >= position['take_profit']:
                    pnl = (current_price - position['entry_price']) * position['quantity']
                    balance += position['entry_price'] * position['quantity'] + pnl
                    
                    trades.append({
                        'type': 'LONG',
                        'entry_time': position['entry_time'],
                        'exit_time': current_time,
                        'entry_price': position['entry_price'],
                        'exit_price': current_price,
                        'quantity': position['quantity'],
                        'pnl': pnl,
                        'reason': 'take_profit',
                    })
                    
                    logger.info(
                        f"{current_time}: Закрыта LONG позиция {ticker}, "
                        f"PnL: {pnl:.2f} ₽, Причина: take_profit"
                    )
                    
                    position = None
                
                # Проверить разворот сигнала
                elif prediction < -0.01:
                    pnl = (current_price - position['entry_price']) * position['quantity']
                    balance += position['entry_price'] * position['quantity'] + pnl
                    
                    trades.append({
                        'type': 'LONG',
                        'entry_time': position['entry_time'],
                        'exit_time': current_time,
                        'entry_price': position['entry_price'],
                        'exit_price': current_price,
                        'quantity': position['quantity'],
                        'pnl': pnl,
                        'reason': 'signal_reversal',
                    })
                    
                    logger.info(
                        f"{current_time}: Закрыта LONG позиция {ticker}, "
                        f"PnL: {pnl:.2f} ₽, Причина: signal_reversal"
                    )
                    
                    position = None
            
            else:  # SHORT
                # Проверить стоп-лосс
                if current_price >= position['stop_loss']:
                    pnl = (position['entry_price'] - current_price) * position['quantity']
                    balance += position['entry_price'] * position['quantity'] + pnl
                    
                    trades.append({
                        'type': 'SHORT',
                        'entry_time': position['entry_time'],
                        'exit_time': current_time,
                        'entry_price': position['entry_price'],
                        'exit_price': current_price,
                        'quantity': position['quantity'],
                        'pnl': pnl,
                        'reason': 'stop_loss',
                    })
                    
                    logger.info(
                        f"{current_time}: Закрыта SHORT позиция {ticker}, "
                        f"PnL: {pnl:.2f} ₽, Причина: stop_loss"
                    )
                    
                    position = None
                
                # Проверить тейк-профит
                elif current_price <= position['take_profit']:
                    pnl = (position['entry_price'] - current_price) * position['quantity']
                    balance += position['entry_price'] * position['quantity'] + pnl
                    
                    trades.append({
                        'type': 'SHORT',
                        'entry_time': position['entry_time'],
                        'exit_time': current_time,
                        'entry_price': position['entry_price'],
                        'exit_price': current_price,
                        'quantity': position['quantity'],
                        'pnl': pnl,
                        'reason': 'take_profit',
                    })
                    
                    logger.info(
                        f"{current_time}: Закрыта SHORT позиция {ticker}, "
                        f"PnL: {pnl:.2f} ₽, Причина: take_profit"
                    )
                    
                    position = None
                
                # Проверить разворот сигнала
                elif prediction > 0.01:
                    pnl = (position['entry_price'] - current_price) * position['quantity']
                    balance += position['entry_price'] * position['quantity'] + pnl
                    
                    trades.append({
                        'type': 'SHORT',
                        'entry_time': position['entry_time'],
                        'exit_time': current_time,
                        'entry_price': position['entry_price'],
                        'exit_price': current_price,
                        'quantity': position['quantity'],
                        'pnl': pnl,
                        'reason': 'signal_reversal',
                    })
                    
                    logger.info(
                        f"{current_time}: Закрыта SHORT позиция {ticker}, "
                        f"PnL: {pnl:.2f} ₽, Причина: signal_reversal"
                    )
                    
                    position = None
        
        # Обновить equity
        if position:
            if position['type'] == 'LONG':
                unrealized_pnl = (current_price - position['entry_price']) * position['quantity']
            else:
                unrealized_pnl = (position['entry_price'] - current_price) * position['quantity']
            
            equity = balance + position['entry_price'] * position['quantity'] + unrealized_pnl
        else:
            equity = balance
    
    # Закрыть последнюю позицию
    if position:
        final_price = df.iloc[-1]['close']
        if position['type'] == 'LONG':
            pnl = (final_price - position['entry_price']) * position['quantity']
        else:
            pnl = (position['entry_price'] - final_price) * position['quantity']
        
        balance += position['entry_price'] * position['quantity'] + pnl
        
        trades.append({
            'type': position['type'],
            'entry_time': position['entry_time'],
            'exit_time': df.index[-1],
            'entry_price': position['entry_price'],
            'exit_price': final_price,
            'quantity': position['quantity'],
            'pnl': pnl,
            'reason': 'end_of_period',
        })
    
    # Рассчитать статистику
    total_pnl = balance - initial_balance
    winning_trades = [t for t in trades if t['pnl'] > 0]
    losing_trades = [t for t in trades if t['pnl'] <= 0]
    
    win_rate = len(winning_trades) / len(trades) if trades else 0
    
    avg_win = np.mean([t['pnl'] for t in winning_trades]) if winning_trades else 0
    avg_loss = np.mean([t['pnl'] for t in losing_trades]) if losing_trades else 0
    
    profit_factor = abs(sum(t['pnl'] for t in winning_trades) / sum(t['pnl'] for t in losing_trades)) if losing_trades else float('inf')
    
    # Максимальная просадка
    equity_curve = []
    temp_balance = initial_balance
    
    for i, trade in enumerate(trades):
        if i == 0:
            equity_curve.append(temp_balance)
        else:
            equity_curve.append(temp_balance)
        
        temp_balance += trade['pnl']
        equity_curve.append(temp_balance)
    
    max_equity = max(equity_curve)
    min_equity_after_max = min(equity_curve[equity_curve.index(max_equity):])
    max_drawdown = (max_equity - min_equity_after_max) / max_equity if max_equity > 0 else 0
    
    results = {
        'ticker': ticker,
        'start_date': start_date,
        'end_date': end_date,
        'initial_balance': initial_balance,
        'final_balance': balance,
        'total_pnl': total_pnl,
        'total_return': (balance - initial_balance) / initial_balance,
        'total_trades': len(trades),
        'winning_trades': len(winning_trades),
        'losing_trades': len(losing_trades),
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'profit_factor': profit_factor,
        'max_drawdown': max_drawdown,
        'trades': trades,
    }
    
    logger.info(f"Бэктест завершен для {ticker}")
    logger.info(f"Начальный баланс: {initial_balance:.2f} ₽")
    logger.info(f"Конечный баланс: {balance:.2f} ₽")
    logger.info(f"Общая прибыль: {total_pnl:.2f} ₽ ({results['total_return']:.2%})")
    logger.info(f"Всего сделок: {len(trades)}")
    logger.info(f"Win Rate: {win_rate:.2%}")
    logger.info(f"Максимальная просадка: {max_drawdown:.2%}")
    
    return results


async def main():
    """Главная функция"""
    # Параметры бэктеста
    instruments = [
        {'figi': 'BBG004730N88', 'ticker': 'SBER'},
        {'figi': 'BBG004730ZJ9', 'ticker': 'GAZP'},
        {'figi': 'BBG0047315Y7', 'ticker': 'LKOH'},
    ]
    
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2023, 12, 31)
    initial_balance = 100000.0
    
    # Запустить бэктесты
    for instrument in instruments:
        results = await run_backtest(
            instrument['figi'],
            instrument['ticker'],
            start_date,
            end_date,
            initial_balance
        )
        
        if results:
            print(f"\n{'='*60}")
            print(f"Результаты бэктеста для {results['ticker']}")
            print(f"{'='*60}")
            print(f"Период: {results['start_date'].date()} - {results['end_date'].date()}")
            print(f"Начальный баланс: {results['initial_balance']:,.2f} ₽")
            print(f"Конечный баланс: {results['final_balance']:,.2f} ₽")
            print(f"Общая прибыль: {results['total_pnl']:,.2f} ₽")
            print(f"Доходность: {results['total_return']:.2%}")
            print(f"Всего сделок: {results['total_trades']}")
            print(f"Прибыльных: {results['winning_trades']}")
            print(f"Убыточных: {results['losing_trades']}")
            print(f"Win Rate: {results['win_rate']:.2%}")
            print(f"Средняя прибыль: {results['avg_win']:,.2f} ₽")
            print(f"Средний убыток: {results['avg_loss']:,.2f} ₽")
            print(f"Profit Factor: {results['profit_factor']:.2f}")
            print(f"Максимальная просадка: {results['max_drawdown']:.2%}")
            print(f"{'='*60}\n")


if __name__ == "__main__":
    asyncio.run(main())
