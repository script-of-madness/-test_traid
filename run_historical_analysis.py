"""
Скрипт для запуска исторического анализа и слепого тестирования
"""
import asyncio
import sys
from datetime import datetime, timedelta
from loguru import logger

from historical_analysis import historical_analyzer
from model_evaluation import model_evaluator
from utils import get_trading_instruments


async def main():
    """Главная функция"""
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║         📊 ИСТОРИЧЕСКИЙ АНАЛИЗ И СЛЕПОЕ ТЕСТИРОВАНИЕ 📊      ║
    ║                                                              ║
    ║              Анализ качества моделей на                      ║
    ║              исторических данных                             ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Получить список инструментов
    instruments = get_trading_instruments()
    
    print("\n📋 Доступные инструменты:")
    for i, instrument in enumerate(instruments, 1):
        print(f"  {i}. {instrument['ticker']} - {instrument['name']}")
    
    # Выбор инструмента
    while True:
        try:
            choice = input(f"\nВыберите инструмент (1-{len(instruments)}): ")
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(instruments):
                selected_instrument = instruments[choice_idx]
                break
            else:
                print("❌ Неверный выбор")
        except ValueError:
            print("❌ Введите число")
    
    print(f"\n✅ Выбран: {selected_instrument['ticker']} - {selected_instrument['name']}")
    
    # Выбор типа анализа
    print("\n🔍 Выберите тип анализа:")
    print("  1. Исторический график с индикаторами")
    print("  2. Слепое тестирование модели")
    print("  3. Комплексный анализ (график + тестирование)")
    
    while True:
        try:
            analysis_choice = input("Выберите (1-3): ")
            if analysis_choice in ['1', '2', '3']:
                break
            else:
                print("❌ Неверный выбор")
        except ValueError:
            print("❌ Введите число")
    
    # Выполнить анализ
    if analysis_choice in ['1', '3']:
        await run_historical_chart(selected_instrument)
    
    if analysis_choice in ['2', '3']:
        await run_blind_test(selected_instrument)


async def run_historical_chart(instrument):
    """Запустить создание исторического графика"""
    print(f"\n📈 Создание исторического графика для {instrument['ticker']}...")
    
    try:
        # Загрузить данные
        df = await historical_analyzer.load_historical_data(
            figi=instrument['figi'],
            days=365
        )
        
        # Создать график
        fig = historical_analyzer.create_price_chart(
            df=df,
            ticker=instrument['ticker'],
            show_indicators=True,
            save_path=f"results/{instrument['ticker']}_historical.html"
        )
        
        print(f"✅ График сохранен: results/{instrument['ticker']}_historical.html")
        
    except Exception as e:
        print(f"❌ Ошибка создания графика: {e}")


async def run_blind_test(instrument):
    """Запустить слепое тестирование"""
    print(f"\n🔍 Слепое тестирование для {instrument['ticker']}...")
    
    # Выбор периода
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90)
    
    print(f"📅 Период тестирования: {start_date.date()} - {end_date.date()}")
    
    # Выбор модели
    print("\n🤖 Выберите модель:")
    print("  1. Ансамбль (рекомендуется)")
    print("  2. LSTM")
    print("  3. Transformer")
    print("  4. Hybrid")
    
    model_choices = {
        '1': 'ensemble',
        '2': 'lstm',
        '3': 'transformer',
        '4': 'hybrid'
    }
    
    while True:
        try:
            model_choice = input("Выберите модель (1-4): ")
            if model_choice in model_choices:
                model_type = model_choices[model_choice]
                break
            else:
                print("❌ Неверный выбор")
        except ValueError:
            print("❌ Введите число")
    
    try:
        # Запустить тестирование
        results = await historical_analyzer.blind_test_model(
            figi=instrument['figi'],
            ticker=instrument['ticker'],
            start_date=start_date,
            end_date=end_date,
            model_type=model_type,
            lookback=60
        )
        
        # Создать график результатов
        fig = historical_analyzer.create_blind_test_chart(
            results=results,
            ticker=instrument['ticker'],
            save_path=f"results/{instrument['ticker']}_blind_test.html"
        )
        
        # Вывести результаты
        print(f"\n📊 РЕЗУЛЬТАТЫ СЛЕПОГО ТЕСТИРОВАНИЯ:")
        print(f"   Общая доходность: {results['total_return']:+.2f}%")
        print(f"   Всего сделок: {results['total_trades']}")
        print(f"   Прибыльных сделок: {results['profitable_trades']}")
        print(f"   Процент прибыльных: {results['win_rate']:.1f}%")
        print(f"   Общий P&L: {results['total_pnl']:+.2f} ₽")
        print(f"   Максимальная просадка: {results['max_drawdown']:.2f}%")
        print(f"   Коэффициент Шарпа: {results['sharpe_ratio']:.2f}")
        print(f"   MAE: {results['mae']:.4f}")
        print(f"   RMSE: {results['rmse']:.4f}")
        
        print(f"\n✅ Результаты сохранены: results/{instrument['ticker']}_blind_test.html")
        
    except Exception as e:
        print(f"❌ Ошибка слепого тестирования: {e}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n👋 Анализ прерван пользователем")
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        sys.exit(1)