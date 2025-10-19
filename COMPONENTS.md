# 🔧 Компоненты системы

## Описание всех компонентов торговой системы

---

## 📦 Основные модули

### 1. `api_client.py` - Клиент Tinkoff API
**Назначение**: Интеграция с Tinkoff Investments API

**Основные функции**:
- Получение информации о счетах
- Получение портфеля
- Получение рыночных данных (свечи, цены)
- Размещение заявок (лимитные и рыночные)
- Отмена заявок
- Получение операций

**Ключевые методы**:
```python
get_accounts()              # Список счетов
get_portfolio()             # Портфель
get_candles()               # Исторические свечи
get_last_prices()           # Текущие цены
place_limit_order()         # Лимитная заявка
place_market_order()        # Рыночная заявка
cancel_order()              # Отмена заявки
```

---

### 2. `config.py` - Конфигурация
**Назначение**: Управление настройками системы

**Параметры**:
- API токены (Sandbox/Production)
- Режим работы
- Торговые параметры (риск, стоп-лосс, тейк-профит)
- База данных
- Логирование
- ML параметры
- Веб-сервер

**Использование**:
```python
from config import settings

print(settings.mode)  # sandbox/production
print(settings.risk_per_trade)  # 0.02
```

---

### 3. `data_collector.py` - Сбор данных
**Назначение**: Сбор и обработка рыночных данных

**Основные функции**:
- Сбор исторических данных
- Расчет технических индикаторов (24 признака)
- Подготовка данных для обучения
- Real-time обновление данных

**Технические индикаторы**:
- SMA, EMA (скользящие средние)
- MACD (индикатор схождения-расхождения)
- RSI (индекс относительной силы)
- Bollinger Bands
- Stochastic Oscillator
- ATR (Average True Range)
- Volume indicators
- Volatility

**Ключевые методы**:
```python
collect_historical_data()   # Сбор истории
prepare_features()          # Подготовка признаков
get_real_time_data()        # Real-time данные
```

---

### 4. `ml_models.py` - Нейронные модели
**Назначение**: Нейронные сети для прогнозирования

**Модели**:

#### LSTM (Long Short-Term Memory)
- 3 слоя LSTM (128→64→32)
- Dropout и BatchNormalization
- Полносвязные слои (32→16→1)
- Оптимизатор: Adam
- Loss: MSE

#### Transformer
- Multi-Head Attention (8 голов)
- Feed Forward Network
- Layer Normalization
- Global Average Pooling
- Оптимизатор: Adam
- Loss: Huber

#### Hybrid (LSTM + Transformer)
- Комбинация обеих архитектур
- Concatenate слои
- Оптимизатор: Adam
- Loss: MSE

#### Ensemble (Ансамбль)
- Взвешенное среднее прогнозов
- LSTM: 0.3, Transformer: 0.4, Hybrid: 0.3

**Ключевые методы**:
```python
build_model()              # Построить модель
train()                    # Обучить модель
predict()                  # Получить прогноз
save()                     # Сохранить модель
load()                     # Загрузить модель
```

---

### 5. `trading_engine.py` - Торговый движок
**Назначение**: Управление торговлей

**Основные функции**:
- Управление позициями
- Принятие торговых решений
- Риск-менеджмент
- Тестовый и реальный контуры

**Режимы работы**:
- Backtest - тестирование на истории
- Paper - бумажная торговля
- Live - реальная торговля

**Ключевые методы**:
```python
initialize()               # Инициализация
run()                      # Запуск движка
_make_trading_decisions()  # Принятие решений
_open_position()           # Открыть позицию
_close_position()          # Закрыть позицию
_manage_positions()        # Управление позициями
get_statistics()           # Получить статистику
```

---

### 6. `web_interface.py` - Веб-интерфейс
**Назначение**: Веб-интерфейс для мониторинга

**Технологии**:
- FastAPI
- WebSocket
- HTML/CSS/JavaScript

**Страницы**:
- Dashboard - главная страница
- Статистика торговли
- Открытые позиции
- История сделок
- Логи системы

**API endpoints**:
```python
POST /api/start            # Запустить движок
POST /api/stop             # Остановить движок
GET /api/statistics        # Статистика
GET /api/positions         # Позиции
GET /api/history           # История
WebSocket /ws              # Real-time обновления
```

---

### 7. `train_models.py` - Обучение моделей
**Назначение**: Обучение нейронных моделей

**Процесс**:
1. Сбор исторических данных
2. Подготовка признаков
3. Разделение на train/val/test
4. Обучение LSTM, Transformer, Hybrid
5. Сохранение моделей
6. Визуализация результатов

**Инструменты**:
- SBER, GAZP, LKOH, GMKN, ROSN

---

### 8. `backtest.py` - Бэктестинг
**Назначение**: Тестирование стратегии на истории

**Функции**:
- Симуляция торговли
- Расчет метрик
- Визуализация результатов

**Метрики**:
- Общая доходность
- Win Rate
- Profit Factor
- Максимальная просадка
- Средняя прибыль/убыток

---

### 9. `main.py` - Главный файл
**Назначение**: Запуск системы

**Функции**:
- Настройка логирования
- Запуск веб-сервера
- Управление системой

---

### 10. `utils.py` - Утилиты
**Назначение**: Вспомогательные функции

**Функции**:
- Сохранение/загрузка результатов
- Расчет метрик (Sharpe, Sortino, Calmar)
- Форматирование данных
- Валидация конфигурации
- Создание отчетов

---

## 📚 Документация

### 1. `README.md` - Основная документация
**Содержание**:
- Описание системы
- Возможности
- Архитектура
- Установка
- Настройка
- Обучение моделей
- Запуск
- API документация
- FAQ

### 2. `GUIDE.md` - Подробное руководство
**Содержание**:
- Быстрый старт
- Архитектура системы
- Как работают нейронные сети
- Процесс принятия решений
- Тестовый контур
- Реальный контур
- Мониторинг
- Оптимизация параметров
- Типичные сценарии
- Устранение неполадок

### 3. `QUICKSTART.md` - Быстрый старт
**Содержание**:
- Установка за 5 минут
- Получение токена
- Настройка
- Обучение моделей
- Запуск
- Следующие шаги

### 4. `PROJECT_SUMMARY.md` - Сводка проекта
**Содержание**:
- Цель проекта
- Архитектура
- Структура проекта
- Нейронные модели
- Технические индикаторы
- Торговая стратегия
- Риск-менеджмент
- Метрики производительности

### 5. `START_HERE.md` - Начните отсюда
**Содержание**:
- Пошаговая инструкция
- Чек-лист готовности
- Полезные команды
- Следующие шаги

---

## 🛠️ Вспомогательные файлы

### 1. `requirements.txt` - Зависимости
Список всех Python пакетов:
- FastAPI, Uvicorn
- TensorFlow, Keras
- Pandas, NumPy, Scikit-learn
- Tinkoff API client
- И другие...

### 2. `.env.example` - Пример конфигурации
Шаблон для `.env` файла

### 3. `.gitignore` - Git ignore
Исключения для Git

### 4. `setup.sh` - Скрипт установки
Автоматическая установка системы

---

## 📁 Структура директорий

```
models/          # Обученные модели (.h5 файлы)
logs/            # Логи системы
data/            # Данные (свечи, индикаторы)
results/         # Результаты (JSON)
reports/         # Отчеты (TXT, PNG)
examples/        # Примеры использования
```

---

## 🔄 Поток данных

```
1. API → Данные → Data Collector
2. Data Collector → Индикаторы → ML Models
3. ML Models → Прогнозы → Trading Engine
4. Trading Engine → Решение → API
5. API → Исполнение → Trading Engine
6. Trading Engine → Обновление → Web Interface
```

---

## 🎯 Использование компонентов

### Обучение моделей
```bash
python train_models.py
```

### Запуск системы
```bash
python main.py
```

### Бэктестинг
```bash
python backtest.py
```

### Примеры использования
```bash
python examples/example_usage.py
```

### Установка
```bash
./setup.sh
```

---

## 📊 Метрики и мониторинг

### Статистика торговли
- Баланс
- Equity
- Общий P&L
- Всего сделок
- Win Rate
- Открытые позиции

### Метрики моделей
- Loss (MSE, MAE, MAPE)
- Точность прогнозов
- Время обучения
- Размер моделей

### Метрики системы
- Время отклика API
- Время принятия решения
- Потребление памяти
- Использование CPU/GPU

---

## 🔧 Настройка компонентов

### API клиент
```python
from api_client import api_client

# Получить счета
accounts = await api_client.get_accounts()
```

### Сбор данных
```python
from data_collector import data_collector

# Собрать историю
df = await data_collector.collect_historical_data(figi, days=365)
```

### Модели
```python
from ml_models import ModelFactory

# Создать модель
model = ModelFactory.create_model('lstm')
model.build_model()
```

### Торговый движок
```python
from trading_engine import TradingEngine, TradeMode

# Создать движок
engine = TradingEngine(account_id, TradeMode.PAPER)
await engine.initialize(instruments)
```

---

## 🚀 Развертывание

### Локально
```bash
./setup.sh
python main.py
```

### Docker (опционально)
```bash
docker build -t trading-system .
docker run -p 8000:8000 trading-system
```

### Cloud (опционально)
- AWS EC2
- Google Cloud Platform
- Azure
- Heroku

---

## 📈 Производительность

### Обучение моделей
- **Время**: 30-60 минут (CPU)
- **Память**: 4-8 GB
- **Размер моделей**: 10-50 MB каждая

### Торговля
- **Интервал обновления**: 5 минут
- **Задержка API**: < 100ms
- **Время принятия решения**: < 1 секунда

### Веб-интерфейс
- **Обновление**: Real-time
- **Задержка**: < 100ms
- **Память**: 200-500 MB

---

## ✅ Тестирование

### Unit тесты
```bash
pytest tests/
```

### Integration тесты
```bash
pytest tests/integration/
```

### Бэктестинг
```bash
python backtest.py
```

---

## 🔍 Отладка

### Логи
```bash
tail -f logs/trading.log
```

### Проверка конфигурации
```python
from config import settings
print(settings)
```

### Проверка API
```python
from api_client import api_client
accounts = await api_client.get_accounts()
print(accounts)
```

---

## 📚 Дополнительные ресурсы

### Документация
- [Tinkoff API](https://tinkoff.github.io/invest-openapi/)
- [TensorFlow](https://www.tensorflow.org/)
- [FastAPI](https://fastapi.tiangolo.com/)

### Курсы
- [Fast.ai](https://www.fast.ai/)
- [TensorFlow Tutorials](https://www.tensorflow.org/tutorials)

### Сообщества
- [OpenDataScience](https://ods.ai/)
- [Kaggle](https://www.kaggle.com/)

---

## 🎉 Итог

Все компоненты системы работают вместе для создания полноценной торговой системы с нейронными сетями.

**Система готова к использованию! 🚀**

---

*Создано с ❤️ для российского фондового рынка*
