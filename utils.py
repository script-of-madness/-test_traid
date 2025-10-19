"""
Вспомогательные утилиты
"""
import os
import json
from datetime import datetime
from typing import Dict, List, Any
import pandas as pd
import numpy as np
from loguru import logger


def save_results(filename: str, data: Dict):
    """
    Сохранить результаты в JSON файл
    
    Args:
        filename: Имя файла
        data: Данные для сохранения
    """
    os.makedirs('results', exist_ok=True)
    
    filepath = os.path.join('results', filename)
    
    # Конвертировать datetime в строки
    def convert_datetime(obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, dict):
            return {k: convert_datetime(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_datetime(item) for item in obj]
        return obj
    
    data = convert_datetime(data)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Результаты сохранены: {filepath}")


def load_results(filename: str) -> Dict:
    """
    Загрузить результаты из JSON файла
    
    Args:
        filename: Имя файла
        
    Returns:
        Загруженные данные
    """
    filepath = os.path.join('results', filename)
    
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """
    Рассчитать коэффициент Шарпа
    
    Args:
        returns: Доходность
        risk_free_rate: Безрисковая ставка
        
    Returns:
        Коэффициент Шарпа
    """
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    sharpe_ratio = np.sqrt(252) * excess_returns.mean() / returns.std()
    
    return sharpe_ratio


def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    """
    Рассчитать коэффициент Сортино
    
    Args:
        returns: Доходность
        risk_free_rate: Безрисковая ставка
        
    Returns:
        Коэффициент Сортино
    """
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - risk_free_rate
    downside_returns = excess_returns[excess_returns < 0]
    
    if len(downside_returns) == 0 or downside_returns.std() == 0:
        return 0.0
    
    sortino_ratio = np.sqrt(252) * excess_returns.mean() / downside_returns.std()
    
    return sortino_ratio


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """
    Рассчитать максимальную просадку
    
    Args:
        equity_curve: Кривая капитала
        
    Returns:
        Максимальная просадка
    """
    if len(equity_curve) == 0:
        return 0.0
    
    running_max = equity_curve.expanding().max()
    drawdown = (equity_curve - running_max) / running_max
    max_drawdown = drawdown.min()
    
    return abs(max_drawdown)


def calculate_calmar_ratio(total_return: float, max_drawdown: float) -> float:
    """
    Рассчитать коэффициент Кальмара
    
    Args:
        total_return: Общая доходность
        max_drawdown: Максимальная просадка
        
    Returns:
        Коэффициент Кальмара
    """
    if max_drawdown == 0:
        return 0.0
    
    calmar_ratio = total_return / max_drawdown
    
    return calmar_ratio


def format_currency(amount: float) -> str:
    """
    Форматировать валюту
    
    Args:
        amount: Сумма
        
    Returns:
        Отформатированная строка
    """
    return f"{amount:,.2f} ₽"


def format_percent(value: float) -> str:
    """
    Форматировать процент
    
    Args:
        value: Значение
        
    Returns:
        Отформатированная строка
    """
    return f"{value:.2%}"


def get_trading_instruments() -> List[Dict]:
    """
    Получить список торговых инструментов
    
    Returns:
        Список инструментов
    """
    return [
        {
            'figi': 'BBG004730N88',
            'ticker': 'SBER',
            'name': 'Сбербанк',
            'sector': 'Финансы',
        },
        {
            'figi': 'BBG004730ZJ9',
            'ticker': 'GAZP',
            'name': 'Газпром',
            'sector': 'Нефть и газ',
        },
        {
            'figi': 'BBG0047315Y7',
            'ticker': 'LKOH',
            'name': 'Лукойл',
            'sector': 'Нефть и газ',
        },
        {
            'figi': 'BBG004730JJ5',
            'ticker': 'GMKN',
            'name': 'ГМК Норникель',
            'sector': 'Металлургия',
        },
        {
            'figi': 'BBG00475KKY8',
            'ticker': 'ROSN',
            'name': 'Роснефть',
            'sector': 'Нефть и газ',
        },
        {
            'figi': 'BBG004730RP0',
            'ticker': 'MTSS',
            'name': 'МТС',
            'sector': 'Телекоммуникации',
        },
        {
            'figi': 'BBG004731489',
            'ticker': 'NVTK',
            'name': 'Новатэк',
            'sector': 'Нефть и газ',
        },
        {
            'figi': 'BBG004730ZJ9',
            'ticker': 'SBERP',
            'name': 'Сбербанк (привилегированные)',
            'sector': 'Финансы',
        },
        {
            'figi': 'BBG00475JZZ6',
            'ticker': 'ALRS',
            'name': 'Алроса',
            'sector': 'Добыча',
        },
        {
            'figi': 'BBG004731354',
            'ticker': 'PHOR',
            'name': 'ФосАгро',
            'sector': 'Химия',
        },
    ]


def validate_config() -> bool:
    """
    Проверить конфигурацию
    
    Returns:
        True если конфигурация валидна
    """
    from config import settings
    
    errors = []
    
    # Проверка токенов
    if settings.mode == 'sandbox':
        if not settings.tinkoff_sandbox_token:
            errors.append("TINKOFF_SANDBOX_TOKEN не установлен")
    else:
        if not settings.tinkoff_token:
            errors.append("TINKOFF_TOKEN не установлен")
    
    # Проверка параметров торговли
    if settings.risk_per_trade <= 0 or settings.risk_per_trade > 0.1:
        errors.append("RISK_PER_TRADE должен быть между 0 и 0.1")
    
    if settings.stop_loss_percent <= 0 or settings.stop_loss_percent > 0.1:
        errors.append("STOP_LOSS_PERCENT должен быть между 0 и 0.1")
    
    if settings.take_profit_percent <= 0 or settings.take_profit_percent > 0.2:
        errors.append("TAKE_PROFIT_PERCENT должен быть между 0 и 0.2")
    
    if settings.max_position_size <= 0:
        errors.append("MAX_POSITION_SIZE должен быть больше 0")
    
    # Вывод ошибок
    if errors:
        logger.error("Ошибки конфигурации:")
        for error in errors:
            logger.error(f"  - {error}")
        return False
    
    logger.info("Конфигурация валидна")
    return True


def print_system_info():
    """Вывести информацию о системе"""
    import sys
    import platform
    
    print("\n" + "="*60)
    print("ИНФОРМАЦИЯ О СИСТЕМЕ")
    print("="*60)
    print(f"Python: {sys.version}")
    print(f"Платформа: {platform.platform()}")
    print(f"Процессор: {platform.processor()}")
    print(f"Архитектура: {platform.machine()}")
    print("="*60 + "\n")


def create_report(backtest_results: Dict, filename: str = None):
    """
    Создать отчет о бэктесте
    
    Args:
        backtest_results: Результаты бэктеста
        filename: Имя файла для сохранения
    """
    if filename is None:
        filename = f"backtest_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    os.makedirs('reports', exist_ok=True)
    filepath = os.path.join('reports', filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("ОТЧЕТ О БЭКТЕСТЕ\n")
        f.write("="*80 + "\n\n")
        
        f.write(f"Инструмент: {backtest_results['ticker']}\n")
        f.write(f"Период: {backtest_results['start_date']} - {backtest_results['end_date']}\n\n")
        
        f.write("РЕЗУЛЬТАТЫ:\n")
        f.write("-"*80 + "\n")
        f.write(f"Начальный баланс: {format_currency(backtest_results['initial_balance'])}\n")
        f.write(f"Конечный баланс: {format_currency(backtest_results['final_balance'])}\n")
        f.write(f"Общая прибыль: {format_currency(backtest_results['total_pnl'])}\n")
        f.write(f"Доходность: {format_percent(backtest_results['total_return'])}\n\n")
        
        f.write("СТАТИСТИКА СДЕЛОК:\n")
        f.write("-"*80 + "\n")
        f.write(f"Всего сделок: {backtest_results['total_trades']}\n")
        f.write(f"Прибыльных: {backtest_results['winning_trades']}\n")
        f.write(f"Убыточных: {backtest_results['losing_trades']}\n")
        f.write(f"Win Rate: {format_percent(backtest_results['win_rate'])}\n")
        f.write(f"Средняя прибыль: {format_currency(backtest_results['avg_win'])}\n")
        f.write(f"Средний убыток: {format_currency(backtest_results['avg_loss'])}\n")
        f.write(f"Profit Factor: {backtest_results['profit_factor']:.2f}\n\n")
        
        f.write("РИСКИ:\n")
        f.write("-"*80 + "\n")
        f.write(f"Максимальная просадка: {format_percent(backtest_results['max_drawdown'])}\n\n")
        
        f.write("="*80 + "\n")
    
    logger.info(f"Отчет сохранен: {filepath}")
