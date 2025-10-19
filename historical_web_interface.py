"""
Веб-интерфейс для исторического анализа и слепого тестирования
"""
from fastapi import FastAPI, HTTPException, Query, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import os
import json
from loguru import logger

from historical_analysis import historical_analyzer
from utils import get_trading_instruments


# Pydantic модели для API
class HistoricalDataRequest(BaseModel):
    """Запрос на получение исторических данных"""
    figi: str
    ticker: str
    days: int = 365
    interval: str = "1day"
    show_indicators: bool = True


class BlindTestRequest(BaseModel):
    """Запрос на слепое тестирование"""
    figi: str
    ticker: str
    start_date: str  # YYYY-MM-DD
    end_date: str    # YYYY-MM-DD
    model_type: str = "ensemble"  # lstm, transformer, hybrid, ensemble
    lookback: int = 60


class BlindTestResponse(BaseModel):
    """Ответ с результатами слепого тестирования"""
    success: bool
    metrics: Dict
    chart_path: Optional[str] = None
    error: Optional[str] = None


# HTML шаблоны
HISTORICAL_ANALYSIS_HTML = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Исторический анализ</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .header {
            text-align: center;
            margin-bottom: 30px;
            color: #333;
        }
        .form-section {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
        }
        .form-group {
            margin-bottom: 15px;
        }
        label {
            display: block;
            margin-bottom: 5px;
            font-weight: bold;
            color: #555;
        }
        select, input, button {
            width: 100%;
            padding: 10px;
            border: 1px solid #ddd;
            border-radius: 5px;
            font-size: 16px;
        }
        button {
            background: #007bff;
            color: white;
            border: none;
            cursor: pointer;
            font-weight: bold;
        }
        button:hover {
            background: #0056b3;
        }
        button:disabled {
            background: #6c757d;
            cursor: not-allowed;
        }
        .chart-container {
            margin-top: 20px;
            border: 1px solid #ddd;
            border-radius: 8px;
            padding: 10px;
        }
        .loading {
            text-align: center;
            padding: 20px;
            color: #666;
        }
        .error {
            background: #f8d7da;
            color: #721c24;
            padding: 10px;
            border-radius: 5px;
            margin: 10px 0;
        }
        .success {
            background: #d4edda;
            color: #155724;
            padding: 10px;
            border-radius: 5px;
            margin: 10px 0;
        }
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }
        .metric-card {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            border-left: 4px solid #007bff;
        }
        .metric-value {
            font-size: 24px;
            font-weight: bold;
            color: #007bff;
        }
        .metric-label {
            font-size: 14px;
            color: #666;
            margin-top: 5px;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Исторический анализ и слепое тестирование</h1>
            <p>Анализ исторических данных и тестирование моделей на выбранных периодах</p>
        </div>

        <div class="form-section">
            <h3>📈 Исторические графики</h3>
            <form id="historicalForm">
                <div class="form-group">
                    <label for="historicalTicker">Инструмент:</label>
                    <select id="historicalTicker" required>
                        <option value="">Выберите инструмент...</option>
                    </select>
                </div>
                <div class="form-group">
                    <label for="historicalDays">Период (дни):</label>
                    <select id="historicalDays">
                        <option value="30">30 дней</option>
                        <option value="90">90 дней</option>
                        <option value="180">180 дней</option>
                        <option value="365" selected>1 год</option>
                        <option value="730">2 года</option>
                    </select>
                </div>
                <div class="form-group">
                    <label for="showIndicators">
                        <input type="checkbox" id="showIndicators" checked> 
                        Показать технические индикаторы
                    </label>
                </div>
                <button type="submit" id="loadHistoricalBtn">Загрузить график</button>
            </form>
        </div>

        <div class="form-section">
            <h3>🔍 Слепое тестирование модели</h3>
            <form id="blindTestForm">
                <div class="form-group">
                    <label for="testTicker">Инструмент:</label>
                    <select id="testTicker" required>
                        <option value="">Выберите инструмент...</option>
                    </select>
                </div>
                <div class="form-group">
                    <label for="startDate">Дата начала:</label>
                    <input type="date" id="startDate" required>
                </div>
                <div class="form-group">
                    <label for="endDate">Дата окончания:</label>
                    <input type="date" id="endDate" required>
                </div>
                <div class="form-group">
                    <label for="modelType">Тип модели:</label>
                    <select id="modelType">
                        <option value="ensemble" selected>Ансамбль</option>
                        <option value="lstm">LSTM</option>
                        <option value="transformer">Transformer</option>
                        <option value="hybrid">Hybrid</option>
                    </select>
                </div>
                <div class="form-group">
                    <label for="lookback">Период анализа (дни):</label>
                    <select id="lookback">
                        <option value="30">30 дней</option>
                        <option value="60" selected>60 дней</option>
                        <option value="90">90 дней</option>
                        <option value="120">120 дней</option>
                    </select>
                </div>
                <button type="submit" id="runBlindTestBtn">Запустить тест</button>
            </form>
        </div>

        <div id="results"></div>
    </div>

    <script>
        // Загрузить список инструментов
        async function loadInstruments() {
            try {
                const response = await fetch('/api/instruments');
                const instruments = await response.json();
                
                const historicalSelect = document.getElementById('historicalTicker');
                const testSelect = document.getElementById('testTicker');
                
                instruments.forEach(instrument => {
                    const option1 = new Option(`${instrument.ticker} - ${instrument.name}`, instrument.figi);
                    const option2 = new Option(`${instrument.ticker} - ${instrument.name}`, instrument.figi);
                    historicalSelect.add(option1);
                    testSelect.add(option2);
                });
            } catch (error) {
                console.error('Ошибка загрузки инструментов:', error);
            }
        }

        // Установить даты по умолчанию
        function setDefaultDates() {
            const endDate = new Date();
            const startDate = new Date();
            startDate.setDate(startDate.getDate() - 90); // 90 дней назад
            
            document.getElementById('endDate').value = endDate.toISOString().split('T')[0];
            document.getElementById('startDate').value = startDate.toISOString().split('T')[0];
        }

        // Загрузить исторический график
        async function loadHistoricalChart() {
            const form = document.getElementById('historicalForm');
            const formData = new FormData(form);
            
            const data = {
                figi: document.getElementById('historicalTicker').value,
                ticker: document.getElementById('historicalTicker').selectedOptions[0].text.split(' - ')[0],
                days: parseInt(document.getElementById('historicalDays').value),
                show_indicators: document.getElementById('showIndicators').checked
            };
            
            if (!data.figi) {
                showError('Выберите инструмент');
                return;
            }
            
            const btn = document.getElementById('loadHistoricalBtn');
            btn.disabled = true;
            btn.textContent = 'Загрузка...';
            
            try {
                const response = await fetch('/api/historical/chart', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.success) {
                    showSuccess('График загружен успешно');
                    displayChart(result.chart_data, 'historicalChart');
                } else {
                    showError(result.error || 'Ошибка загрузки графика');
                }
            } catch (error) {
                showError('Ошибка: ' + error.message);
            } finally {
                btn.disabled = false;
                btn.textContent = 'Загрузить график';
            }
        }

        // Запустить слепое тестирование
        async function runBlindTest() {
            const data = {
                figi: document.getElementById('testTicker').value,
                ticker: document.getElementById('testTicker').selectedOptions[0].text.split(' - ')[0],
                start_date: document.getElementById('startDate').value,
                end_date: document.getElementById('endDate').value,
                model_type: document.getElementById('modelType').value,
                lookback: parseInt(document.getElementById('lookback').value)
            };
            
            if (!data.figi || !data.start_date || !data.end_date) {
                showError('Заполните все поля');
                return;
            }
            
            const btn = document.getElementById('runBlindTestBtn');
            btn.disabled = true;
            btn.textContent = 'Тестирование...';
            
            try {
                const response = await fetch('/api/blind-test', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.success) {
                    showSuccess('Тестирование завершено');
                    displayBlindTestResults(result);
                } else {
                    showError(result.error || 'Ошибка тестирования');
                }
            } catch (error) {
                showError('Ошибка: ' + error.message);
            } finally {
                btn.disabled = false;
                btn.textContent = 'Запустить тест';
            }
        }

        // Отобразить график
        function displayChart(chartData, containerId) {
            const container = document.getElementById('results');
            container.innerHTML = `
                <div class="chart-container">
                    <h3>📊 Исторический график</h3>
                    <div id="${containerId}"></div>
                </div>
            `;
            
            Plotly.newPlot(containerId, chartData.data, chartData.layout, {responsive: true});
        }

        // Отобразить результаты слепого тестирования
        function displayBlindTestResults(result) {
            const container = document.getElementById('results');
            container.innerHTML = `
                <div class="success">
                    <h3>✅ Результаты слепого тестирования</h3>
                </div>
                
                <div class="metrics-grid">
                    <div class="metric-card">
                        <div class="metric-value">${result.metrics.total_return.toFixed(2)}%</div>
                        <div class="metric-label">Общая доходность</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">${result.metrics.win_rate.toFixed(1)}%</div>
                        <div class="metric-label">Процент прибыльных сделок</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">${result.metrics.total_trades}</div>
                        <div class="metric-label">Всего сделок</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">${result.metrics.total_pnl.toFixed(2)} ₽</div>
                        <div class="metric-label">Общий P&L</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">${result.metrics.max_drawdown.toFixed(2)}%</div>
                        <div class="metric-label">Максимальная просадка</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">${result.metrics.sharpe_ratio.toFixed(2)}</div>
                        <div class="metric-label">Коэффициент Шарпа</div>
                    </div>
                </div>
                
                <div class="chart-container">
                    <h3>📈 График тестирования</h3>
                    <div id="blindTestChart"></div>
                </div>
            `;
            
            if (result.chart_data) {
                Plotly.newPlot('blindTestChart', result.chart_data.data, result.chart_data.layout, {responsive: true});
            }
        }

        // Показать сообщение об ошибке
        function showError(message) {
            const container = document.getElementById('results');
            container.innerHTML = `<div class="error">❌ ${message}</div>`;
        }

        // Показать сообщение об успехе
        function showSuccess(message) {
            const container = document.getElementById('results');
            container.innerHTML = `<div class="success">✅ ${message}</div>`;
        }

        // Обработчики событий
        document.getElementById('historicalForm').addEventListener('submit', (e) => {
            e.preventDefault();
            loadHistoricalChart();
        });

        document.getElementById('blindTestForm').addEventListener('submit', (e) => {
            e.preventDefault();
            runBlindTest();
        });

        // Инициализация
        document.addEventListener('DOMContentLoaded', () => {
            loadInstruments();
            setDefaultDates();
        });
    </script>
</body>
</html>
"""


# Создать FastAPI приложение для исторического анализа
historical_app = FastAPI(title="Historical Analysis API", version="1.0.0")


@historical_app.get("/", response_class=HTMLResponse)
async def historical_analysis_page():
    """Главная страница исторического анализа"""
    return HTMLResponse(content=HISTORICAL_ANALYSIS_HTML)


@historical_app.get("/api/instruments")
async def get_instruments():
    """Получить список доступных инструментов"""
    try:
        instruments = get_trading_instruments()
        return instruments
    except Exception as e:
        logger.error(f"Ошибка получения инструментов: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@historical_app.post("/api/historical/chart")
async def get_historical_chart(request: HistoricalDataRequest):
    """Получить исторический график"""
    try:
        logger.info(f"Запрос исторического графика для {request.ticker}")
        
        # Загрузить данные
        df = await historical_analyzer.load_historical_data(
            figi=request.figi,
            days=request.days,
            interval=request.interval
        )
        
        # Создать график
        fig = historical_analyzer.create_price_chart(
            df=df,
            ticker=request.ticker,
            show_indicators=request.show_indicators
        )
        
        # Конвертировать в JSON для отправки
        chart_data = {
            'data': fig.data,
            'layout': fig.layout
        }
        
        return {
            'success': True,
            'chart_data': chart_data
        }
        
    except Exception as e:
        logger.error(f"Ошибка создания исторического графика: {e}")
        return {
            'success': False,
            'error': str(e)
        }


@historical_app.post("/api/blind-test")
async def run_blind_test(request: BlindTestRequest):
    """Запустить слепое тестирование модели"""
    try:
        logger.info(f"Запуск слепого тестирования для {request.ticker}")
        
        # Парсинг дат
        start_date = datetime.strptime(request.start_date, "%Y-%m-%d")
        end_date = datetime.strptime(request.end_date, "%Y-%m-%d")
        
        if start_date >= end_date:
            raise ValueError("Дата начала должна быть раньше даты окончания")
        
        # Запуск тестирования
        results = await historical_analyzer.blind_test_model(
            figi=request.figi,
            ticker=request.ticker,
            start_date=start_date,
            end_date=end_date,
            model_type=request.model_type,
            lookback=request.lookback
        )
        
        # Создать график результатов
        fig = historical_analyzer.create_blind_test_chart(
            results=results,
            ticker=request.ticker
        )
        
        # Конвертировать в JSON
        chart_data = {
            'data': fig.data,
            'layout': fig.layout
        }
        
        return {
            'success': True,
            'metrics': {
                'mae': results['mae'],
                'rmse': results['rmse'],
                'total_trades': results['total_trades'],
                'profitable_trades': results['profitable_trades'],
                'win_rate': results['win_rate'],
                'total_pnl': results['total_pnl'],
                'final_portfolio_value': results['final_portfolio_value'],
                'total_return': results['total_return'],
                'max_drawdown': results['max_drawdown'],
                'sharpe_ratio': results['sharpe_ratio']
            },
            'chart_data': chart_data
        }
        
    except Exception as e:
        logger.error(f"Ошибка слепого тестирования: {e}")
        return {
            'success': False,
            'error': str(e)
        }


@historical_app.get("/api/historical/download/{ticker}")
async def download_historical_data(ticker: str, days: int = 365):
    """Скачать исторические данные в CSV"""
    try:
        # Найти FIGI по тикеру
        instruments = get_trading_instruments()
        instrument = next((i for i in instruments if i['ticker'] == ticker), None)
        
        if not instrument:
            raise HTTPException(status_code=404, detail="Инструмент не найден")
        
        # Загрузить данные
        df = await historical_analyzer.load_historical_data(
            figi=instrument['figi'],
            days=days
        )
        
        # Сохранить в CSV
        filename = f"{ticker}_historical_{days}days.csv"
        filepath = f"data/{filename}"
        
        os.makedirs("data", exist_ok=True)
        df.to_csv(filepath)
        
        return FileResponse(
            path=filepath,
            filename=filename,
            media_type='text/csv'
        )
        
    except Exception as e:
        logger.error(f"Ошибка скачивания данных: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(historical_app, host="0.0.0.0", port=8001)