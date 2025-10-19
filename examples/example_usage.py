"""
Примеры использования торговой системы
"""
import asyncio
from datetime import datetime
from loguru import logger

from api_client import api_client
from data_collector import data_collector
from ml_models import ModelFactory
from trading_engine import TradingEngine, TradeMode
from utils import get_trading_instruments


async def example_1_get_account_info():
    """Пример 1: Получение информации о счетах"""
    logger.info("Пример 1: Получение информации о счетах")
    
    accounts = await api_client.get_accounts()
    
    for account in accounts:
        logger.info(f"Счет: {account['name']}")
        logger.info(f"  ID: {account['id']}")
        logger.info(f"  Тип: {account['type']}")
        logger.info(f"  Статус: {account['status']}")
        logger.info("")


async def example_2_get_portfolio():
    """Пример 2: Получение портфеля"""
    logger.info("Пример 2: Получение портфеля")
    
    accounts = await api_client.get_accounts()
    if not accounts:
        logger.error("Нет доступных счетов")
        return
    
    account_id = accounts[0]['id']
    portfolio = await api_client.get_portfolio(account_id)
    
    logger.info(f"Общая стоимость портфеля: {portfolio['total_amount_shares']:.2f} ₽")
    logger.info(f"Ожидаемая доходность: {portfolio['expected_yield']:.2f} ₽")
    logger.info(f"Позиций: {len(portfolio['positions'])}")
    
    for pos in portfolio['positions'][:5]:  # Первые 5
        logger.info(f"  {pos['ticker']}: {pos['balance']} шт @ {pos['current_price']:.2f} ₽")


async def example_3_collect_data():
    """Пример 3: Сбор исторических данных"""
    logger.info("Пример 3: Сбор исторических данных")
    
    figi = 'BBG004730N88'  # SBER
    ticker = 'SBER'
    
    df = await data_collector.collect_historical_data(figi, days=30)
    
    logger.info(f"Собрано {len(df)} свечей для {ticker}")
    logger.info(f"Период: {df.index[0]} - {df.index[-1]}")
    logger.info(f"Последняя цена: {df['close'].iloc[-1]:.2f} ₽")
    logger.info(f"Изменение за период: {(df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100:.2f}%")


async def example_4_train_model():
    """Пример 4: Обучение модели"""
    logger.info("Пример 4: Обучение модели")
    
    figi = 'BBG004730N88'  # SBER
    ticker = 'SBER'
    
    # Собрать данные
    df = await data_collector.collect_historical_data(figi, days=365)
    
    # Подготовить признаки
    X, y = data_collector.prepare_features(df, lookback=60)
    
    if X is None or len(X) == 0:
        logger.error("Недостаточно данных")
        return
    
    # Разделить на train/val
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    
    # Создать и обучить модель
    model = ModelFactory.create_model('lstm', lookback=60, features=X.shape[2])
    model.build_model()
    
    history = model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=10,  # Для примера
        batch_size=32
    )
    
    logger.info("Модель обучена")
    logger.info(f"Финальный loss: {history['loss'][-1]:.6f}")
    logger.info(f"Финальный val_loss: {history['val_loss'][-1]:.6f}")
    
    # Сохранить модель
    model.save(f'models/{ticker}_example.h5')


async def example_5_predict():
    """Пример 5: Получение прогноза"""
    logger.info("Пример 5: Получение прогноза")
    
    figi = 'BBG004730N88'  # SBER
    ticker = 'SBER'
    
    # Собрать данные
    df = await data_collector.collect_historical_data(figi, days=30)
    
    # Подготовить признаки
    X, _ = data_collector.prepare_features(df, lookback=60)
    
    if X is None or len(X) == 0:
        logger.error("Недостаточно данных")
        return
    
    # Загрузить модель
    try:
        model = ModelFactory.create_model('lstm', lookback=60, features=X.shape[2])
        model.load(f'models/{ticker}_example.h5')
    except:
        logger.error("Модель не найдена. Сначала обучите модель (пример 4)")
        return
    
    # Получить прогноз
    prediction = model.predict(X[-1:])
    logger.info(f"Прогноз для {ticker}: {prediction[0]:.4f} ({prediction[0]*100:.2f}%)")
    
    if prediction[0] > 0.01:
        logger.info("Рекомендация: ПОКУПАТЬ")
    elif prediction[0] < -0.01:
        logger.info("Рекомендация: ПРОДАВАТЬ")
    else:
        logger.info("Рекомендация: УДЕРЖИВАТЬ")


async def example_6_paper_trading():
    """Пример 6: Бумажная торговля"""
    logger.info("Пример 6: Бумажная торговля")
    
    # Получить счета
    accounts = await api_client.get_accounts()
    if not accounts:
        logger.error("Нет доступных счетов")
        return
    
    account_id = accounts[0]['id']
    
    # Создать торговый движок
    engine = TradingEngine(
        account_id=account_id,
        mode=TradeMode.PAPER,
        initial_balance=100000.0
    )
    
    # Инициализировать с инструментами
    instruments = [
        {'figi': 'BBG004730N88', 'ticker': 'SBER', 'name': 'Сбербанк'},
        {'figi': 'BBG004730ZJ9', 'ticker': 'GAZP', 'name': 'Газпром'},
    ]
    
    await engine.initialize(instruments)
    
    logger.info("Торговый движок инициализирован")
    logger.info("Запуск торговли...")
    
    # Запустить на 1 минуту для примера
    import asyncio
    await asyncio.sleep(60)
    
    # Получить статистику
    stats = engine.get_statistics()
    logger.info(f"Статистика: {stats}")


async def example_7_backtest():
    """Пример 7: Бэктест"""
    logger.info("Пример 7: Бэктест")
    
    from backtest import run_backtest
    
    results = await run_backtest(
        figi='BBG004730N88',
        ticker='SBER',
        start_date=datetime(2023, 1, 1),
        end_date=datetime(2023, 12, 31),
        initial_balance=100000.0
    )
    
    if results:
        logger.info(f"Результаты бэктеста для {results['ticker']}:")
        logger.info(f"  Доходность: {results['total_return']:.2%}")
        logger.info(f"  Win Rate: {results['win_rate']:.2%}")
        logger.info(f"  Максимальная просадка: {results['max_drawdown']:.2%}")


async def main():
    """Главная функция с примерами"""
    logger.info("Запуск примеров использования")
    logger.info("="*60)
    
    # Выберите пример для запуска
    examples = {
        '1': example_1_get_account_info,
        '2': example_2_get_portfolio,
        '3': example_3_collect_data,
        '4': example_4_train_model,
        '5': example_5_predict,
        '6': example_6_paper_trading,
        '7': example_7_backtest,
    }
    
    print("\nДоступные примеры:")
    print("1. Получение информации о счетах")
    print("2. Получение портфеля")
    print("3. Сбор исторических данных")
    print("4. Обучение модели")
    print("5. Получение прогноза")
    print("6. Бумажная торговля")
    print("7. Бэктест")
    print("0. Запустить все примеры")
    
    choice = input("\nВыберите пример (0-7): ")
    
    if choice == '0':
        # Запустить все примеры
        for name, func in examples.items():
            try:
                await func()
                await asyncio.sleep(2)
            except Exception as e:
                logger.error(f"Ошибка в примере {name}: {e}")
    
    elif choice in examples:
        try:
            await examples[choice]()
        except Exception as e:
            logger.error(f"Ошибка: {e}")
    
    else:
        logger.error("Неверный выбор")


if __name__ == "__main__":
    asyncio.run(main())
