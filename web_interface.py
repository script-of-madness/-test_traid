"""
Веб-интерфейс для мониторинга торговой системы
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Dict, Optional
import json
from datetime import datetime

from trading_engine import TradingEngine, TradeMode
from config import settings
from historical_analysis import historical_analyzer
from model_evaluation import model_evaluator

# FastAPI приложение
app = FastAPI(title="Trading System API", version="1.0.0")

# Глобальный экземпляр движка
trading_engine: Optional[TradingEngine] = None


# Pydantic модели для API
class EngineConfig(BaseModel):
    """Конфигурация движка"""
    account_id: str
    mode: str  # 'backtest', 'paper', 'live'
    initial_balance: float = 100000.0


class Instrument(BaseModel):
    """Инструмент для торговли"""
    figi: str
    ticker: str
    name: str


class StartRequest(BaseModel):
    """Запрос на запуск движка"""
    config: EngineConfig
    instruments: List[Instrument]


class HistoricalAnalysisRequest(BaseModel):
    """Запрос на исторический анализ"""
    figi: str
    ticker: str
    days: int = 365
    show_indicators: bool = True


class BlindTestRequest(BaseModel):
    """Запрос на слепое тестирование"""
    figi: str
    ticker: str
    start_date: str
    end_date: str
    model_type: str = "ensemble"
    lookback: int = 60


# WebSocket соединения для real-time обновлений
class ConnectionManager:
    """Менеджер WebSocket соединений"""
    
    def __init__(self):
        self.active_connections: List[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        """Подключить клиента"""
        await websocket.accept()
        self.active_connections.append(websocket)
    
    def disconnect(self, websocket: WebSocket):
        """Отключить клиента"""
        self.active_connections.remove(websocket)
    
    async def broadcast(self, message: dict):
        """Отправить сообщение всем подключенным клиентам"""
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except:
                pass


manager = ConnectionManager()


@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    """Главная страница"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Trading System Dashboard</title>
        <meta charset="utf-8">
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: #333;
                padding: 20px;
            }
            
            .container {
                max-width: 1400px;
                margin: 0 auto;
            }
            
            .header {
                background: white;
                padding: 30px;
                border-radius: 15px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.2);
                margin-bottom: 30px;
            }
            
            h1 {
                color: #667eea;
                font-size: 2.5em;
                margin-bottom: 10px;
            }
            
            .subtitle {
                color: #666;
                font-size: 1.1em;
            }
            
            .grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 20px;
                margin-bottom: 30px;
            }
            
            .card {
                background: white;
                padding: 25px;
                border-radius: 15px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            }
            
            .card h2 {
                color: #667eea;
                font-size: 1.3em;
                margin-bottom: 15px;
                border-bottom: 2px solid #667eea;
                padding-bottom: 10px;
            }
            
            .stat-item {
                display: flex;
                justify-content: space-between;
                padding: 10px 0;
                border-bottom: 1px solid #eee;
            }
            
            .stat-label {
                color: #666;
                font-weight: 500;
            }
            
            .stat-value {
                color: #333;
                font-weight: bold;
                font-size: 1.1em;
            }
            
            .positive {
                color: #10b981;
            }
            
            .negative {
                color: #ef4444;
            }
            
            .controls {
                background: white;
                padding: 25px;
                border-radius: 15px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.1);
                margin-bottom: 30px;
            }
            
            button {
                background: #667eea;
                color: white;
                border: none;
                padding: 12px 24px;
                border-radius: 8px;
                font-size: 1em;
                cursor: pointer;
                margin-right: 10px;
                transition: all 0.3s;
            }
            
            button:hover {
                background: #5568d3;
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
            }
            
            button:disabled {
                background: #ccc;
                cursor: not-allowed;
            }
            
            .danger {
                background: #ef4444;
            }
            
            .danger:hover {
                background: #dc2626;
            }
            
            table {
                width: 100%;
                border-collapse: collapse;
                margin-top: 15px;
            }
            
            th, td {
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #eee;
            }
            
            th {
                background: #f8f9fa;
                color: #667eea;
                font-weight: 600;
            }
            
            tr:hover {
                background: #f8f9fa;
            }
            
            .status-indicator {
                display: inline-block;
                width: 12px;
                height: 12px;
                border-radius: 50%;
                margin-right: 8px;
            }
            
            .status-running {
                background: #10b981;
                box-shadow: 0 0 10px #10b981;
            }
            
            .status-stopped {
                background: #ef4444;
            }
            
            .status-paper {
                background: #f59e0b;
            }
            
            #log-container {
                max-height: 400px;
                overflow-y: auto;
                background: #1e1e1e;
                color: #d4d4d4;
                padding: 15px;
                border-radius: 8px;
                font-family: 'Courier New', monospace;
                font-size: 0.9em;
            }
            
            .log-entry {
                margin: 5px 0;
                padding: 5px;
                border-left: 3px solid #667eea;
                padding-left: 10px;
            }
            
            .log-info {
                border-left-color: #3b82f6;
            }
            
            .log-warning {
                border-left-color: #f59e0b;
            }
            
            .log-error {
                border-left-color: #ef4444;
            }
            
            /* Стили для модального окна */
            .modal {
                display: none;
                position: fixed;
                z-index: 1000;
                left: 0;
                top: 0;
                width: 100%;
                height: 100%;
                background-color: rgba(0,0,0,0.5);
            }
            
            .modal-content {
                background-color: white;
                margin: 5% auto;
                padding: 20px;
                border-radius: 10px;
                width: 80%;
                max-width: 500px;
                position: relative;
            }
            
            .close {
                color: #aaa;
                float: right;
                font-size: 28px;
                font-weight: bold;
                cursor: pointer;
            }
            
            .close:hover {
                color: black;
            }
            
            .form-group {
                margin-bottom: 15px;
            }
            
            .form-group label {
                display: block;
                margin-bottom: 5px;
                font-weight: bold;
            }
            
            .form-group input,
            .form-group select {
                width: 100%;
                padding: 8px;
                border: 1px solid #ddd;
                border-radius: 4px;
                font-size: 14px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🚀 Trading System Dashboard</h1>
                <p class="subtitle">Интеллектуальная торговая система с нейронными сетями</p>
            </div>
            
            <div class="controls">
                <h2>Управление</h2>
                <button id="startBtn" onclick="startEngine()">▶️ Запустить</button>
                <button id="stopBtn" onclick="stopEngine()" disabled>⏹️ Остановить</button>
                <button onclick="getStatistics()">📊 Обновить статистику</button>
            </div>
            
            <div class="grid">
                <div class="card">
                    <h2>💰 Баланс</h2>
                    <div class="stat-item">
                        <span class="stat-label">Баланс:</span>
                        <span class="stat-value" id="balance">-</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Средства:</span>
                        <span class="stat-value" id="equity">-</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Общий P&L:</span>
                        <span class="stat-value" id="totalPnl">-</span>
                    </div>
                </div>
                
                <div class="card">
                    <h2>📈 Статистика</h2>
                    <div class="stat-item">
                        <span class="stat-label">Всего сделок:</span>
                        <span class="stat-value" id="totalTrades">-</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Прибыльных:</span>
                        <span class="stat-value positive" id="winningTrades">-</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Убыточных:</span>
                        <span class="stat-value negative" id="losingTrades">-</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Win Rate:</span>
                        <span class="stat-value" id="winRate">-</span>
                    </div>
                </div>
                
                <div class="card">
                    <h2>⚙️ Система</h2>
                    <div class="stat-item">
                        <span class="stat-label">Статус:</span>
                        <span class="stat-value">
                            <span class="status-indicator status-stopped"></span>
                            <span id="status">Остановлена</span>
                        </span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Режим:</span>
                        <span class="stat-value" id="mode">-</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Открытых позиций:</span>
                        <span class="stat-value" id="openPositions">-</span>
                    </div>
                </div>
            </div>
            
            <div class="card">
                <h2>📊 Открытые позиции</h2>
                <div id="positionsTable">
                    <table>
                        <thead>
                            <tr>
                                <th>Тикер</th>
                                <th>Количество</th>
                                <th>Цена входа</th>
                                <th>Текущая цена</th>
                                <th>P&L</th>
                                <th>Время входа</th>
                            </tr>
                        </thead>
                        <tbody id="positionsBody">
                            <tr><td colspan="6" style="text-align: center;">Нет открытых позиций</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>
            
            <div class="card">
                <h2>📜 История сделок</h2>
                <div id="historyTable">
                    <table>
                        <thead>
                            <tr>
                                <th>Тикер</th>
                                <th>Вход</th>
                                <th>Выход</th>
                                <th>Цена входа</th>
                                <th>Цена выхода</th>
                                <th>P&L</th>
                                <th>Причина</th>
                            </tr>
                        </thead>
                        <tbody id="historyBody">
                            <tr><td colspan="7" style="text-align: center;">Нет истории сделок</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>
            
            <div class="card">
                <h2>📝 Логи системы</h2>
                <div id="log-container">
                    <div class="log-entry log-info">Система инициализирована</div>
                </div>
            </div>
        </div>
        
        <!-- Новые функции -->
        <div class="grid">
            <div class="card">
                <h2>📊 Исторический анализ</h2>
                <p>Анализ исторических данных с техническими индикаторами</p>
                <button onclick="openHistoricalAnalysis()" class="btn btn-secondary">
                    Открыть анализ
                </button>
            </div>
            
            <div class="card">
                <h2>🔍 Слепое тестирование</h2>
                <p>Тестирование моделей на выбранных исторических периодах</p>
                <button onclick="openBlindTesting()" class="btn btn-secondary">
                    Запустить тест
                </button>
            </div>
            
            <div class="card">
                <h2>📈 Бэктестинг</h2>
                <p>Комплексное тестирование стратегий на исторических данных</p>
                <button onclick="openBacktesting()" class="btn btn-secondary">
                    Запустить бэктест
                </button>
            </div>
            
            <div class="card">
                <h2>🤖 Оценка моделей</h2>
                <p>Анализ качества прогнозов нейронных сетей</p>
                <button onclick="openModelEvaluation()" class="btn btn-secondary">
                    Оценить модели
                </button>
            </div>
        </div>
        
        <script>
            let ws = null;
            let updateInterval = null;
            
            // Подключение к WebSocket
            function connectWebSocket() {
                const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                ws = new WebSocket(`${protocol}//${window.location.host}/ws`);
                
                ws.onmessage = function(event) {
                    const data = JSON.parse(event.data);
                    updateDashboard(data);
                };
                
                ws.onerror = function(error) {
                    console.error('WebSocket error:', error);
                };
                
                ws.onclose = function() {
                    console.log('WebSocket closed');
                    setTimeout(connectWebSocket, 5000);
                };
            }
            
            // Обновление дашборда
            function updateDashboard(data) {
                if (data.type === 'statistics') {
                    document.getElementById('balance').textContent = data.balance.toFixed(2) + ' ₽';
                    document.getElementById('equity').textContent = data.equity.toFixed(2) + ' ₽';
                    document.getElementById('totalPnl').textContent = data.total_pnl.toFixed(2) + ' ₽';
                    document.getElementById('totalPnl').className = 'stat-value ' + (data.total_pnl >= 0 ? 'positive' : 'negative');
                    
                    document.getElementById('totalTrades').textContent = data.total_trades;
                    document.getElementById('winningTrades').textContent = data.winning_trades;
                    document.getElementById('losingTrades').textContent = data.losing_trades;
                    document.getElementById('winRate').textContent = (data.win_rate * 100).toFixed(2) + '%';
                    document.getElementById('openPositions').textContent = data.open_positions;
                    document.getElementById('mode').textContent = data.mode;
                }
                
                if (data.type === 'positions') {
                    updatePositions(data.positions);
                }
                
                if (data.type === 'history') {
                    updateHistory(data.history);
                }
                
                if (data.type === 'log') {
                    addLog(data.message, data.level);
                }
            }
            
            // Обновление позиций
            function updatePositions(positions) {
                const tbody = document.getElementById('positionsBody');
                
                if (positions.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="6" style="text-align: center;">Нет открытых позиций</td></tr>';
                    return;
                }
                
                tbody.innerHTML = positions.map(pos => `
                    <tr>
                        <td>${pos.ticker}</td>
                        <td>${pos.quantity}</td>
                        <td>${pos.entry_price.toFixed(2)} ₽</td>
                        <td>${pos.current_price.toFixed(2)} ₽</td>
                        <td class="${pos.unrealized_pnl >= 0 ? 'positive' : 'negative'}">${pos.unrealized_pnl.toFixed(2)} ₽</td>
                        <td>${new Date(pos.entry_time).toLocaleString('ru-RU')}</td>
                    </tr>
                `).join('');
            }
            
            // Обновление истории
            function updateHistory(history) {
                const tbody = document.getElementById('historyBody');
                
                if (history.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="7" style="text-align: center;">Нет истории сделок</td></tr>';
                    return;
                }
                
                tbody.innerHTML = history.map(trade => `
                    <tr>
                        <td>${trade.ticker}</td>
                        <td>${new Date(trade.entry_time).toLocaleString('ru-RU')}</td>
                        <td>${new Date(trade.exit_time).toLocaleString('ru-RU')}</td>
                        <td>${trade.entry_price.toFixed(2)} ₽</td>
                        <td>${trade.exit_price.toFixed(2)} ₽</td>
                        <td class="${trade.pnl >= 0 ? 'positive' : 'negative'}">${trade.pnl.toFixed(2)} ₽</td>
                        <td>${trade.reason}</td>
                    </tr>
                `).join('');
            }
            
            // Добавление лога
            function addLog(message, level) {
                const container = document.getElementById('log-container');
                const entry = document.createElement('div');
                entry.className = `log-entry log-${level}`;
                entry.textContent = `[${new Date().toLocaleTimeString('ru-RU')}] ${message}`;
                container.appendChild(entry);
                container.scrollTop = container.scrollHeight;
            }
            
            // Запуск движка
            async function startEngine() {
                try {
                    const response = await fetch('/api/start', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({
                            config: {
                                account_id: 'your_account_id',
                                mode: 'paper',
                                initial_balance: 100000
                            },
                            instruments: [
                                {figi: 'BBG004730N88', ticker: 'SBER', name: 'Сбербанк'},
                                {figi: 'BBG004730ZJ9', ticker: 'GAZP', name: 'Газпром'},
                                {figi: 'BBG0047315Y7', ticker: 'LKOH', name: 'Лукойл'},
                            ]
                        })
                    });
                    
                    const result = await response.json();
                    if (result.success) {
                        document.getElementById('startBtn').disabled = true;
                        document.getElementById('stopBtn').disabled = false;
                        document.getElementById('status').textContent = 'Работает';
                        document.querySelector('.status-indicator').className = 'status-indicator status-running';
                        addLog('Торговый движок запущен', 'info');
                    }
                } catch (error) {
                    addLog('Ошибка запуска: ' + error.message, 'error');
                }
            }
            
            // Остановка движка
            async function stopEngine() {
                try {
                    const response = await fetch('/api/stop', {method: 'POST'});
                    const result = await response.json();
                    
                    if (result.success) {
                        document.getElementById('startBtn').disabled = false;
                        document.getElementById('stopBtn').disabled = true;
                        document.getElementById('status').textContent = 'Остановлена';
                        document.querySelector('.status-indicator').className = 'status-indicator status-stopped';
                        addLog('Торговый движок остановлен', 'info');
                    }
                } catch (error) {
                    addLog('Ошибка остановки: ' + error.message, 'error');
                }
            }
            
            // Получение статистики
            async function getStatistics() {
                try {
                    const response = await fetch('/api/statistics');
                    const data = await response.json();
                    updateDashboard({type: 'statistics', ...data});
                } catch (error) {
                    addLog('Ошибка получения статистики: ' + error.message, 'error');
                }
            }
            
            // Новые функции для исторического анализа
            function openHistoricalAnalysis() {
                window.open('/historical', '_blank');
            }
            
            function openBlindTesting() {
                window.open('/historical', '_blank');
            }
            
            function openBacktesting() {
                // Создать модальное окно для бэктестинга
                const modal = document.createElement('div');
                modal.className = 'modal';
                modal.innerHTML = `
                    <div class="modal-content">
                        <span class="close">&times;</span>
                        <h2>📈 Бэктестинг</h2>
                        <form id="backtestForm">
                            <div class="form-group">
                                <label for="backtestTicker">Инструмент:</label>
                                <select id="backtestTicker" required>
                                    <option value="">Выберите инструмент...</option>
                                    <option value="SBER">SBER - Сбербанк</option>
                                    <option value="GAZP">GAZP - Газпром</option>
                                    <option value="LKOH">LKOH - Лукойл</option>
                                    <option value="GMKN">GMKN - ГМК Норникель</option>
                                    <option value="ROSN">ROSN - Роснефть</option>
                                </select>
                            </div>
                            <div class="form-group">
                                <label for="backtestStart">Дата начала:</label>
                                <input type="date" id="backtestStart" required>
                            </div>
                            <div class="form-group">
                                <label for="backtestEnd">Дата окончания:</label>
                                <input type="date" id="backtestEnd" required>
                            </div>
                            <div class="form-group">
                                <label for="backtestModel">Модель:</label>
                                <select id="backtestModel">
                                    <option value="ensemble">Ансамбль</option>
                                    <option value="lstm">LSTM</option>
                                    <option value="transformer">Transformer</option>
                                    <option value="hybrid">Hybrid</option>
                                </select>
                            </div>
                            <button type="submit" class="btn btn-primary">Запустить бэктест</button>
                        </form>
                    </div>
                `;
                
                document.body.appendChild(modal);
                
                // Обработчики
                modal.querySelector('.close').onclick = () => modal.remove();
                modal.onclick = (e) => {
                    if (e.target === modal) modal.remove();
                };
                
                // Установить даты по умолчанию
                const endDate = new Date();
                const startDate = new Date();
                startDate.setDate(startDate.getDate() - 90);
                
                document.getElementById('backtestEnd').value = endDate.toISOString().split('T')[0];
                document.getElementById('backtestStart').value = startDate.toISOString().split('T')[0];
                
                // Обработчик формы
                document.getElementById('backtestForm').onsubmit = async (e) => {
                    e.preventDefault();
                    
                    try {
                        const response = await fetch('/api/backtest', {
                            method: 'POST',
                            headers: {'Content-Type': 'application/json'},
                            body: JSON.stringify({
                                ticker: document.getElementById('backtestTicker').value,
                                start_date: document.getElementById('backtestStart').value,
                                end_date: document.getElementById('backtestEnd').value,
                                model_type: document.getElementById('backtestModel').value
                            })
                        });
                        
                        const result = await response.json();
                        
                        if (result.success) {
                            alert('Бэктест запущен! Результаты будут сохранены в папке results/');
                            modal.remove();
                        } else {
                            alert('Ошибка: ' + result.error);
                        }
                    } catch (error) {
                        alert('Ошибка: ' + error.message);
                    }
                };
            }
            
            function openModelEvaluation() {
                alert('Функция оценки моделей в разработке');
            }
            
            // Инициализация
            connectWebSocket();
            updateInterval = setInterval(getStatistics, 5000);
        </script>
    </body>
    </html>
    """
    return html_content


@app.post("/api/start")
async def start_trading(request: StartRequest):
    """Запустить торговый движок"""
    global trading_engine
    
    try:
        mode = TradeMode(request.config.mode)
        
        trading_engine = TradingEngine(
            account_id=request.config.account_id,
            mode=mode,
            initial_balance=request.config.initial_balance
        )
        
        instruments = [inst.dict() for inst in request.instruments]
        await trading_engine.initialize(instruments)
        
        # Запустить в фоне
        import asyncio
        asyncio.create_task(trading_engine.run())
        
        return {"success": True, "message": "Торговый движок запущен"}
    
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/api/stop")
async def stop_trading():
    """Остановить торговый движок"""
    global trading_engine
    
    if trading_engine:
        # Остановка будет обработана в методе run()
        trading_engine = None
        return {"success": True, "message": "Торговый движок остановлен"}
    
    return {"success": False, "error": "Движок не запущен"}


@app.get("/api/statistics")
async def get_statistics():
    """Получить статистику"""
    global trading_engine
    
    if not trading_engine:
        return {"error": "Движок не запущен"}
    
    stats = trading_engine.get_statistics()
    return stats


@app.get("/api/positions")
async def get_positions():
    """Получить открытые позиции"""
    global trading_engine
    
    if not trading_engine:
        return {"error": "Движок не запущен"}
    
    positions = trading_engine.get_positions()
    return {"positions": positions}


@app.get("/api/history")
async def get_history(limit: int = 100):
    """Получить историю сделок"""
    global trading_engine
    
    if not trading_engine:
        return {"error": "Движок не запущен"}
    
    history = trading_engine.get_trade_history(limit)
    return {"history": history}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint для real-time обновлений"""
    await manager.connect(websocket)
    
    try:
        while True:
            # Отправлять обновления каждые 5 секунд
            await asyncio.sleep(5)
            
            if trading_engine:
                stats = trading_engine.get_statistics()
                positions = trading_engine.get_positions()
                history = trading_engine.get_trade_history(10)
                
                await websocket.send_json({
                    "type": "statistics",
                    **stats
                })
                
                await websocket.send_json({
                    "type": "positions",
                    "positions": positions
                })
                
                await websocket.send_json({
                    "type": "history",
                    "history": history
                })
    
    except WebSocketDisconnect:
        manager.disconnect(websocket)


@app.post("/api/historical/analysis")
async def get_historical_analysis(request: HistoricalAnalysisRequest):
    """Получить исторический анализ с графиками"""
    try:
        logger.info(f"Запрос исторического анализа для {request.ticker}")
        
        # Загрузить данные
        df = await historical_analyzer.load_historical_data(
            figi=request.figi,
            days=request.days
        )
        
        # Создать график
        fig = historical_analyzer.create_price_chart(
            df=df,
            ticker=request.ticker,
            show_indicators=request.show_indicators
        )
        
        # Конвертировать в JSON
        chart_data = {
            'data': fig.data,
            'layout': fig.layout
        }
        
        return {
            'success': True,
            'chart_data': chart_data,
            'data_points': len(df)
        }
        
    except Exception as e:
        logger.error(f"Ошибка исторического анализа: {e}")
        return {
            'success': False,
            'error': str(e)
        }


@app.post("/api/blind-test")
async def run_blind_test(request: BlindTestRequest):
    """Запустить слепое тестирование модели"""
    try:
        logger.info(f"Запуск слепого тестирования для {request.ticker}")
        
        # Парсинг дат
        from datetime import datetime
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


@app.get("/api/model-evaluation")
async def get_model_evaluation():
    """Получить оценку качества моделей"""
    try:
        if not trading_engine:
            return {"error": "Торговый движок не запущен"}
        
        # Получить данные для оценки
        # Это упрощенная версия - в реальности нужно получить прогнозы и фактические значения
        return {
            'success': True,
            'message': 'Функция оценки моделей в разработке'
        }
        
    except Exception as e:
        logger.error(f"Ошибка оценки моделей: {e}")
        return {
            'success': False,
            'error': str(e)
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.web_host, port=settings.web_port)
