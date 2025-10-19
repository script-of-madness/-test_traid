# 📊 Исторический анализ и слепое тестирование

## 🎯 Обзор

Добавлен мощный функционал для анализа исторических данных и тестирования качества нейронных моделей:

- **📈 Исторические графики** - интерактивные графики цен с техническими индикаторами
- **🔍 Слепое тестирование** - тестирование моделей на выбранных исторических периодах
- **📊 Улучшенный бэктестинг** - комплексное тестирование с визуализацией
- **🤖 Оценка моделей** - детальный анализ качества прогнозов

---

## 🚀 Быстрый старт

### 1. Запуск исторического анализа

```bash
# Через веб-интерфейс
python main.py
# Откройте http://localhost:8000 и нажмите "Исторический анализ"

# Через командную строку
python run_historical_analysis.py
```

### 2. Запуск слепого тестирования

```bash
# Через веб-интерфейс
# Откройте http://localhost:8000 и нажмите "Слепое тестирование"

# Через API
curl -X POST http://localhost:8000/api/blind-test \
  -H "Content-Type: application/json" \
  -d '{
    "figi": "BBG004730N88",
    "ticker": "SBER",
    "start_date": "2024-01-01",
    "end_date": "2024-03-01",
    "model_type": "ensemble",
    "lookback": 60
  }'
```

### 3. Запуск бэктестинга

```bash
# Через веб-интерфейс
# Откройте http://localhost:8000 и нажмите "Бэктестинг"

# Через командную строку
python backtest.py --ticker SBER --start 2024-01-01 --end 2024-03-01 --model ensemble

# Комплексный бэктест
python backtest.py --ticker SBER --start 2024-01-01 --end 2024-03-01 --comprehensive
```

---

## 📈 Исторические графики

### Возможности

- **Интерактивные графики** с использованием Plotly
- **24 технических индикатора** (MACD, RSI, Bollinger Bands, etc.)
- **Множественные временные рамки** (1 день, 1 неделя, 1 месяц, 1 год, 2 года)
- **Экспорт в HTML** для просмотра в браузере

### Поддерживаемые индикаторы

| Категория | Индикаторы |
|-----------|------------|
| **Цены** | OHLCV |
| **Скользящие** | SMA (20, 50, 200), EMA (12, 26) |
| **Тренд** | MACD, MACD Signal, MACD Histogram |
| **Моментум** | RSI, Stochastic Oscillator (K, D) |
| **Волатильность** | Bollinger Bands, ATR, Volatility |
| **Объем** | Volume SMA, Volume Ratio |
| **Изменения** | Returns, Log Returns |
| **Уровни** | Support, Resistance |

### Пример использования

```python
from historical_analysis import historical_analyzer

# Загрузить данные
df = await historical_analyzer.load_historical_data(
    figi="BBG004730N88",
    days=365
)

# Создать график
fig = historical_analyzer.create_price_chart(
    df=df,
    ticker="SBER",
    show_indicators=True,
    save_path="sber_chart.html"
)
```

---

## 🔍 Слепое тестирование

### Что это такое?

Слепое тестирование - это метод оценки качества моделей, при котором:
1. Модель обучается на данных **до** выбранного периода
2. Тестируется на данных **внутри** выбранного периода
3. Результаты сравниваются с фактическими данными

### Преимущества

- **Объективная оценка** - модель не "видела" тестовые данные
- **Реалистичные результаты** - имитирует реальную торговлю
- **Детальная аналитика** - множество метрик качества

### Метрики качества

#### Финансовые метрики
- **Общая доходность** - процент изменения портфеля
- **Общий P&L** - абсолютная прибыль/убыток
- **Максимальная просадка** - максимальная потеря от пика
- **Коэффициент Шарпа** - доходность на единицу риска

#### Торговые метрики
- **Всего сделок** - количество открытых/закрытых позиций
- **Процент прибыльных** - доля прибыльных сделок
- **Средняя прибыль/убыток** - средний размер сделок

#### Метрики прогнозирования
- **MAE** - средняя абсолютная ошибка
- **RMSE** - корень из средней квадратичной ошибки
- **MAPE** - средняя абсолютная процентная ошибка
- **R²** - коэффициент детерминации
- **Направленная точность** - точность предсказания направления

### Пример использования

```python
# Запуск слепого тестирования
results = await historical_analyzer.blind_test_model(
    figi="BBG004730N88",
    ticker="SBER",
    start_date=datetime(2024, 1, 1),
    end_date=datetime(2024, 3, 1),
    model_type="ensemble",
    lookback=60
)

# Создать график результатов
fig = historical_analyzer.create_blind_test_chart(
    results=results,
    ticker="SBER",
    save_path="sber_blind_test.html"
)
```

---

## 📊 Улучшенный бэктестинг

### Новые возможности

- **Визуализация результатов** - интерактивные графики
- **Сравнение моделей** - тестирование разных архитектур
- **Детальная аналитика** - множество метрик
- **Экспорт результатов** - HTML отчеты и CSV данные

### Типы бэктестинга

#### 1. Обычный бэктест
```bash
python backtest.py --ticker SBER --start 2024-01-01 --end 2024-03-01 --model ensemble
```

#### 2. Комплексный бэктест
```bash
python backtest.py --ticker SBER --start 2024-01-01 --end 2024-03-01 --comprehensive
```

Тестирует все модели (LSTM, Transformer, Hybrid, Ensemble) с разными периодами анализа.

### Результаты бэктестинга

После выполнения создаются файлы:
- `{ticker}_backtest_{timestamp}.html` - интерактивный график
- `{ticker}_comparison_{timestamp}.html` - сравнение моделей
- `results/` - папка с результатами

---

## 🤖 Оценка моделей

### Метрики качества прогнозов

#### Основные метрики
- **MAE** - средняя абсолютная ошибка
- **MSE** - средняя квадратичная ошибка
- **RMSE** - корень из средней квадратичной ошибки
- **MAPE** - средняя абсолютная процентная ошибка
- **R²** - коэффициент детерминации
- **Explained Variance** - объясненная дисперсия

#### Дополнительные метрики
- **Robust MAPE** - робастный MAPE (без деления на ноль)
- **Directional Accuracy** - точность направления движения
- **Theil U** - коэффициент Тейла U
- **Correlation** - корреляция Пирсона
- **Spearman Correlation** - корреляция Спирмена

### Визуализация анализа

Создаются графики:
1. **Фактические vs Прогнозируемые** - сравнение значений
2. **Ошибки прогнозирования** - временной ряд ошибок
3. **Q-Q график** - проверка нормальности остатков
4. **Гистограмма остатков** - распределение ошибок
5. **Кумулятивные ошибки** - накопленные ошибки
6. **Метрики качества** - численные показатели

### Пример использования

```python
from model_evaluation import model_evaluator

# Рассчитать метрики
metrics = model_evaluator.calculate_prediction_metrics(
    y_true=actual_prices,
    y_pred=predictions,
    model_name="LSTM"
)

# Создать график анализа
fig = model_evaluator.create_prediction_analysis_chart(
    y_true=actual_prices,
    y_pred=predictions,
    model_name="LSTM",
    save_path="lstm_analysis.html"
)

# Сравнить модели
comparison_fig = model_evaluator.compare_models({
    'LSTM': {'y_true': actual, 'y_pred': lstm_pred},
    'Transformer': {'y_true': actual, 'y_pred': trans_pred},
    'Ensemble': {'y_true': actual, 'y_pred': ens_pred}
})
```

---

## 🌐 Веб-интерфейс

### Новые страницы

#### 1. Исторический анализ
- URL: `http://localhost:8000/historical`
- Функции: графики, слепое тестирование

#### 2. Основной интерфейс
- URL: `http://localhost:8000`
- Новые кнопки: "Исторический анализ", "Слепое тестирование", "Бэктестинг", "Оценка моделей"

### API эндпоинты

#### Исторический анализ
```http
POST /api/historical/analysis
Content-Type: application/json

{
  "figi": "BBG004730N88",
  "ticker": "SBER",
  "days": 365,
  "show_indicators": true
}
```

#### Слепое тестирование
```http
POST /api/blind-test
Content-Type: application/json

{
  "figi": "BBG004730N88",
  "ticker": "SBER",
  "start_date": "2024-01-01",
  "end_date": "2024-03-01",
  "model_type": "ensemble",
  "lookback": 60
}
```

---

## 📁 Структура файлов

```
├── historical_analysis.py          # Основной модуль анализа
├── historical_web_interface.py     # Веб-интерфейс для анализа
├── model_evaluation.py             # Оценка качества моделей
├── backtest.py                     # Улучшенный бэктестинг
├── run_historical_analysis.py      # Скрипт запуска
├── results/                        # Папка с результатами
│   ├── {ticker}_historical.html   # Исторические графики
│   ├── {ticker}_blind_test.html   # Результаты слепого тестирования
│   └── {ticker}_backtest.html     # Результаты бэктестинга
└── evaluation_reports/             # Отчеты об оценке моделей
    ├── model_ranking.csv          # Рейтинг моделей
    ├── model_comparison.html      # Сравнение моделей
    └── evaluation_report.txt      # Текстовый отчет
```

---

## 🎯 Практические примеры

### Пример 1: Анализ SBER за последний год

```python
# 1. Создать исторический график
df = await historical_analyzer.load_historical_data("BBG004730N88", days=365)
fig = historical_analyzer.create_price_chart(df, "SBER", save_path="sber_analysis.html")

# 2. Запустить слепое тестирование
results = await historical_analyzer.blind_test_model(
    figi="BBG004730N88",
    ticker="SBER",
    start_date=datetime(2024, 1, 1),
    end_date=datetime(2024, 3, 1),
    model_type="ensemble"
)

# 3. Проанализировать результаты
print(f"Доходность: {results['total_return']:.2f}%")
print(f"Win Rate: {results['win_rate']:.1f}%")
print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
```

### Пример 2: Сравнение моделей

```python
# Запустить комплексный бэктест
results = await run_comprehensive_backtest(
    ticker="SBER",
    start_date="2024-01-01",
    end_date="2024-03-01"
)

# Результаты будут в results['comparison_chart']
```

### Пример 3: Оценка качества прогнозов

```python
# Подготовить данные
models_results = {
    'LSTM': {'y_true': actual, 'y_pred': lstm_pred},
    'Transformer': {'y_true': actual, 'y_pred': trans_pred},
    'Ensemble': {'y_true': actual, 'y_pred': ens_pred}
}

# Создать рейтинг
ranking = model_evaluator.create_model_ranking(models_results)
print(ranking)

# Сохранить полный отчет
model_evaluator.save_evaluation_report(models_results)
```

---

## ⚠️ Важные замечания

### Требования к данным
- Минимум 100 дней данных для бэктестинга
- Минимум 200 дней для слепого тестирования
- Данные должны быть без пропусков

### Производительность
- Слепое тестирование: 2-5 минут на инструмент
- Комплексный бэктест: 10-20 минут
- Исторические графики: 10-30 секунд

### Ограничения
- Максимум 2 года исторических данных
- Ограничение на количество одновременных тестов
- Требуется стабильное интернет-соединение

---

## 🚀 Следующие шаги

1. **Запустите исторический анализ** для ваших инструментов
2. **Проведите слепое тестирование** разных моделей
3. **Сравните результаты** и выберите лучшую модель
4. **Используйте полученные знания** для улучшения торговой стратегии

---

## 📞 Поддержка

При возникновении проблем:
1. Проверьте логи в `logs/trading.log`
2. Убедитесь, что API токен корректный
3. Проверьте доступность интернета
4. Убедитесь, что модели обучены

---

*Создано с ❤️ для анализа качества торговых моделей*