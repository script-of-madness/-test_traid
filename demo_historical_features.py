"""
Демонстрация новых возможностей исторического анализа
"""
import asyncio
import os
from datetime import datetime, timedelta
from loguru import logger

from historical_analysis import historical_analyzer
from model_evaluation import model_evaluator
from backtest import run_comprehensive_backtest
from utils import get_trading_instruments


async def demo_historical_analysis():
    """Демонстрация исторического анализа"""
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║                    ДЕМОНСТРАЦИЯ ВОЗМОЖНОСТЕЙ                  ║
    ║                                                              ║
    ║         📊 Исторический анализ и слепое тестирование 📊      ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Создать папки для результатов
    os.makedirs("results", exist_ok=True)
    os.makedirs("evaluation_reports", exist_ok=True)
    
    # Получить список инструментов
    instruments = get_trading_instruments()
    
    print("📋 Доступные инструменты:")
    for i, instrument in enumerate(instruments[:5], 1):  # Показать первые 5
        print(f"  {i}. {instrument['ticker']} - {instrument['name']}")
    
    # Выбрать инструмент для демонстрации
    selected_instrument = instruments[0]  # SBER
    print(f"\n✅ Выбран для демонстрации: {selected_instrument['ticker']} - {selected_instrument['name']}")
    
    try:
        # 1. Создать исторический график
        print("\n📈 1. Создание исторического графика...")
        df = await historical_analyzer.load_historical_data(
            figi=selected_instrument['figi'],
            days=180  # 6 месяцев
        )
        
        fig = historical_analyzer.create_price_chart(
            df=df,
            ticker=selected_instrument['ticker'],
            show_indicators=True,
            save_path=f"results/{selected_instrument['ticker']}_demo_historical.html"
        )
        
        print(f"✅ График сохранен: results/{selected_instrument['ticker']}_demo_historical.html")
        
        # 2. Запустить слепое тестирование
        print("\n🔍 2. Запуск слепого тестирования...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=60)
        
        results = await historical_analyzer.blind_test_model(
            figi=selected_instrument['figi'],
            ticker=selected_instrument['ticker'],
            start_date=start_date,
            end_date=end_date,
            model_type="ensemble",
            lookback=30
        )
        
        # Создать график результатов
        fig = historical_analyzer.create_blind_test_chart(
            results=results,
            ticker=selected_instrument['ticker'],
            save_path=f"results/{selected_instrument['ticker']}_demo_blind_test.html"
        )
        
        print(f"✅ Результаты слепого тестирования:")
        print(f"   📊 Общая доходность: {results['total_return']:+.2f}%")
        print(f"   📈 Всего сделок: {results['total_trades']}")
        print(f"   🎯 Процент прибыльных: {results['win_rate']:.1f}%")
        print(f"   💰 Общий P&L: {results['total_pnl']:+.2f} ₽")
        print(f"   📉 Максимальная просадка: {results['max_drawdown']:.2f}%")
        print(f"   📊 Коэффициент Шарпа: {results['sharpe_ratio']:.2f}")
        print(f"   🔍 MAE: {results['mae']:.4f}")
        print(f"   🔍 RMSE: {results['rmse']:.4f}")
        
        # 3. Запустить бэктестинг
        print(f"\n📊 3. Запуск бэктестинга...")
        
        backtest_results = await run_comprehensive_backtest(
            ticker=selected_instrument['ticker'],
            start_date="2024-01-01",
            end_date="2024-03-01"
        )
        
        print(f"✅ Бэктестинг завершен")
        print(f"   📈 Сравнительный график: {backtest_results.get('comparison_chart', 'Не создан')}")
        
        # 4. Демонстрация оценки моделей
        print(f"\n🤖 4. Демонстрация оценки моделей...")
        
        # Создать синтетические данные для демонстрации
        import numpy as np
        
        np.random.seed(42)
        n_points = 100
        actual_prices = np.cumsum(np.random.randn(n_points) * 0.01) + 100
        
        # Создать "прогнозы" разных моделей
        lstm_pred = actual_prices + np.random.randn(n_points) * 0.5
        transformer_pred = actual_prices + np.random.randn(n_points) * 0.3
        ensemble_pred = actual_prices + np.random.randn(n_points) * 0.2
        
        # Подготовить данные для оценки
        models_results = {
            'LSTM': {'y_true': actual_prices, 'y_pred': lstm_pred},
            'Transformer': {'y_true': actual_prices, 'y_pred': transformer_pred},
            'Ensemble': {'y_true': actual_prices, 'y_pred': ensemble_pred}
        }
        
        # Создать рейтинг моделей
        ranking = model_evaluator.create_model_ranking(models_results)
        print(f"\n📊 Рейтинг моделей:")
        print(ranking[['Модель', 'MAE', 'RMSE', 'R²', 'Направленная точность', 'Общий балл']].to_string(index=False))
        
        # Создать график сравнения
        comparison_fig = model_evaluator.compare_models(
            models_results,
            save_path="evaluation_reports/demo_model_comparison.html"
        )
        
        # Сохранить полный отчет
        report_dir = model_evaluator.save_evaluation_report(
            models_results,
            output_dir="evaluation_reports"
        )
        
        print(f"✅ Отчеты об оценке сохранены в: {report_dir}")
        
        # 5. Итоговая сводка
        print(f"""
        
        ╔══════════════════════════════════════════════════════════════╗
        ║                        ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА                ║
        ╚══════════════════════════════════════════════════════════════╝
        
        📁 Созданные файлы:
        
        📈 Исторические графики:
           • results/{selected_instrument['ticker']}_demo_historical.html
        
        🔍 Слепое тестирование:
           • results/{selected_instrument['ticker']}_demo_blind_test.html
        
        📊 Бэктестинг:
           • results/{selected_instrument['ticker']}_comparison_*.html
        
        🤖 Оценка моделей:
           • evaluation_reports/demo_model_comparison.html
           • evaluation_reports/model_ranking_*.csv
           • evaluation_reports/evaluation_report_*.txt
        
        🌐 Веб-интерфейс:
           • http://localhost:8000 - основной интерфейс
           • http://localhost:8000/historical - исторический анализ
        
        🚀 Для запуска веб-интерфейса выполните:
           python main.py
        
        """)
        
    except Exception as e:
        print(f"❌ Ошибка демонстрации: {e}")
        logger.error(f"Ошибка демонстрации: {e}")


async def main():
    """Главная функция"""
    try:
        await demo_historical_analysis()
    except KeyboardInterrupt:
        print("\n\n👋 Демонстрация прервана пользователем")
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        logger.error(f"Критическая ошибка: {e}")


if __name__ == "__main__":
    asyncio.run(main())