"""
Скрипт для обучения нейронных моделей
"""
import asyncio
import numpy as np
from sklearn.model_selection import train_test_split
from loguru import logger
import matplotlib.pyplot as plt

from data_collector import data_collector
from ml_models import ModelFactory
from api_client import api_client
from config import settings


async def train_models_for_instrument(figi: str, ticker: str):
    """
    Обучить модели для конкретного инструмента
    
    Args:
        figi: FIGI инструмента
        ticker: Тикер инструмента
    """
    logger.info(f"Обучение моделей для {ticker} ({figi})")
    
    # Собрать исторические данные
    logger.info("Сбор исторических данных...")
    df = await data_collector.collect_historical_data(figi, days=365)
    
    if df.empty:
        logger.error(f"Не удалось собрать данные для {ticker}")
        return
    
    # Подготовить признаки
    logger.info("Подготовка признаков...")
    X, y = data_collector.prepare_features(df, lookback=60)
    
    if X is None or len(X) == 0:
        logger.error(f"Недостаточно данных для обучения {ticker}")
        return
    
    # Разделить на train/val/test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, shuffle=False
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, shuffle=False
    )
    
    logger.info(
        f"Разделение данных: Train: {len(X_train)}, "
        f"Val: {len(X_val)}, Test: {len(X_test)}"
    )
    
    # Обучение LSTM модели
    logger.info("Обучение LSTM модели...")
    lstm_model = ModelFactory.create_model(
        'lstm',
        lookback=60,
        features=X.shape[2]
    )
    
    lstm_history = lstm_model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=100,
        batch_size=32
    )
    
    # Сохранить LSTM модель
    lstm_model.save(f'models/{ticker}_lstm.h5')
    
    # Оценка LSTM
    lstm_pred = lstm_model.predict(X_test)
    lstm_mae = np.mean(np.abs(lstm_pred - y_test))
    lstm_mse = np.mean((lstm_pred - y_test) ** 2)
    
    logger.info(f"LSTM результаты: MAE={lstm_mae:.4f}, MSE={lstm_mse:.4f}")
    
    # Обучение Transformer модели
    logger.info("Обучение Transformer модели...")
    transformer_model = ModelFactory.create_model(
        'transformer',
        lookback=60,
        features=X.shape[2]
    )
    
    transformer_history = transformer_model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=100,
        batch_size=32
    )
    
    # Сохранить Transformer модель
    transformer_model.save(f'models/{ticker}_transformer.h5')
    
    # Оценка Transformer
    transformer_pred = transformer_model.predict(X_test)
    transformer_mae = np.mean(np.abs(transformer_pred - y_test))
    transformer_mse = np.mean((transformer_pred - y_test) ** 2)
    
    logger.info(
        f"Transformer результаты: MAE={transformer_mae:.4f}, "
        f"MSE={transformer_mse:.4f}"
    )
    
    # Обучение Hybrid модели
    logger.info("Обучение Hybrid модели...")
    hybrid_model = ModelFactory.create_model(
        'hybrid',
        lookback=60,
        features=X.shape[2]
    )
    
    hybrid_history = hybrid_model.train(
        X_train, y_train,
        X_val, y_val,
        epochs=100,
        batch_size=32
    )
    
    # Сохранить Hybrid модель
    hybrid_model.save(f'models/{ticker}_hybrid.h5')
    
    # Оценка Hybrid
    hybrid_pred = hybrid_model.predict(X_test)
    hybrid_mae = np.mean(np.abs(hybrid_pred - y_test))
    hybrid_mse = np.mean((hybrid_pred - y_test) ** 2)
    
    logger.info(f"Hybrid результаты: MAE={hybrid_mae:.4f}, MSE={hybrid_mse:.4f}")
    
    # Визуализация результатов
    plot_training_results(
        ticker,
        y_test,
        lstm_pred,
        transformer_pred,
        hybrid_pred,
        lstm_history,
        transformer_history,
        hybrid_history
    )
    
    logger.info(f"Обучение моделей для {ticker} завершено")


def plot_training_results(
    ticker: str,
    y_test: np.ndarray,
    lstm_pred: np.ndarray,
    transformer_pred: np.ndarray,
    hybrid_pred: np.ndarray,
    lstm_history: dict,
    transformer_history: dict,
    hybrid_history: dict
):
    """
    Визуализировать результаты обучения
    
    Args:
        ticker: Тикер инструмента
        y_test: Реальные значения
        lstm_pred: Прогнозы LSTM
        transformer_pred: Прогнозы Transformer
        hybrid_pred: Прогнозы Hybrid
        lstm_history: История обучения LSTM
        transformer_history: История обучения Transformer
        hybrid_history: История обучения Hybrid
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'Результаты обучения моделей для {ticker}', fontsize=16)
    
    # Прогнозы vs Реальность
    ax1 = axes[0, 0]
    ax1.plot(y_test[:100], label='Реальные значения', alpha=0.7)
    ax1.plot(lstm_pred[:100], label='LSTM', alpha=0.7)
    ax1.plot(transformer_pred[:100], label='Transformer', alpha=0.7)
    ax1.plot(hybrid_pred[:100], label='Hybrid', alpha=0.7)
    ax1.set_title('Прогнозы vs Реальность')
    ax1.set_xlabel('Время')
    ax1.set_ylabel('Изменение цены')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Loss кривые LSTM
    ax2 = axes[0, 1]
    ax2.plot(lstm_history['loss'], label='Train Loss')
    ax2.plot(lstm_history['val_loss'], label='Val Loss')
    ax2.set_title('LSTM: Loss')
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Loss кривые Transformer
    ax3 = axes[1, 0]
    ax3.plot(transformer_history['loss'], label='Train Loss')
    ax3.plot(transformer_history['val_loss'], label='Val Loss')
    ax3.set_title('Transformer: Loss')
    ax3.set_xlabel('Эпоха')
    ax3.set_ylabel('Loss')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Loss кривые Hybrid
    ax4 = axes[1, 1]
    ax4.plot(hybrid_history['loss'], label='Train Loss')
    ax4.plot(hybrid_history['val_loss'], label='Val Loss')
    ax4.set_title('Hybrid: Loss')
    ax4.set_xlabel('Эпоха')
    ax4.set_ylabel('Loss')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'models/{ticker}_training_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Графики сохранены: models/{ticker}_training_results.png")


async def main():
    """Главная функция"""
    logger.info("Начало обучения моделей")
    
    # Список инструментов для обучения
    instruments = [
        {'figi': 'BBG004730N88', 'ticker': 'SBER', 'name': 'Сбербанк'},
        {'figi': 'BBG004730ZJ9', 'ticker': 'GAZP', 'name': 'Газпром'},
        {'figi': 'BBG0047315Y7', 'ticker': 'LKOH', 'name': 'Лукойл'},
        {'figi': 'BBG004730JJ5', 'ticker': 'GMKN', 'name': 'ГМК Норникель'},
        {'figi': 'BBG00475KKY8', 'ticker': 'ROSN', 'name': 'Роснефть'},
    ]
    
    # Обучить модели для каждого инструмента
    for instrument in instruments:
        try:
            await train_models_for_instrument(
                instrument['figi'],
                instrument['ticker']
            )
        except Exception as e:
            logger.error(f"Ошибка обучения для {instrument['ticker']}: {e}")
    
    logger.info("Обучение всех моделей завершено")


if __name__ == "__main__":
    asyncio.run(main())
