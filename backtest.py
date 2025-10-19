"""
Скрипт для бэктестинга торговой стратегии
"""
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List
import pandas as pd
import numpy as np
from loguru import logger

from data_collector import data_collector
from ml_models import ModelEnsemble, ModelFactory
from trading_engine import TradingEngine, TradeMode


async def run_backtest(
    figi: str,
    ticker: str,
    start_date: datetime,
    end_date: datetime,
    initial_balance: float = 100000.0
) -> Dict:
    """
    Запустить бэктест стратегии
    
    Args:
        figi: FIGI инструмента
        ticker: Тикер
        start_date: Начальная дата
        end_date: Конечная дата
        initial_balance: Начальный баланс
        
    Returns:
        Словарь с результатами бэктеста
    """
    logger.info(f"Запуск бэктеста для {ticker} с {start_date} по {end_date}")
    
    # Собрать исторические данные
    df = await data_collector.collect_historical_data(figi, days=365)
    
    if df.empty:
        logger.error(f"Не удалось собрать данные для {ticker}")
        return {}
    
    # Фильтровать по датам
    df = df[(df.index >= start_date) & (df.index <= end_date)]
    
    if len(df) < 100:
        logger.error(f"Недостаточно данных для бэктеста")
        return {}
    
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
