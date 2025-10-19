"""
Торговый движок с тестовым и реальным контурами
"""
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from loguru import logger

from api_client import api_client
from ml_models import ModelEnsemble, ModelFactory
from data_collector import data_collector
from config import settings


class TradeMode(Enum):
    """Режим торговли"""
    BACKTEST = "backtest"  # Тестирование на исторических данных
    PAPER = "paper"  # Бумажная торговля (без реальных денег)
    LIVE = "live"  # Реальная торговля


class OrderStatus(Enum):
    """Статус ордера"""
    PENDING = "pending"
    OPEN = "open"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class OrderType(Enum):
    """Тип ордера"""
    MARKET = "market"
    LIMIT = "limit"


class OperationType(Enum):
    """Тип операции"""
    BUY = "Buy"
    SELL = "Sell"


@dataclass
class Position:
    """Позиция"""
    figi: str
    ticker: str
    quantity: int
    entry_price: float
    current_price: float
    entry_time: datetime
    stop_loss: float
    take_profit: float
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    
    def update_pnl(self, current_price: float):
        """Обновить PnL"""
        self.current_price = current_price
        self.unrealized_pnl = (current_price - self.entry_price) * self.quantity
    
    def check_stop_loss(self) -> bool:
        """Проверить срабатывание стоп-лосса"""
        return self.current_price <= self.stop_loss
    
    def check_take_profit(self) -> bool:
        """Проверить срабатывание тейк-профита"""
        return self.current_price >= self.take_profit


@dataclass
class Order:
    """Ордер"""
    order_id: str
    figi: str
    ticker: str
    operation: OperationType
    quantity: int
    price: float
    order_type: OrderType
    status: OrderStatus
    timestamp: datetime
    filled_quantity: int = 0
    filled_price: float = 0.0


@dataclass
class TradingState:
    """Состояние торговой системы"""
    balance: float
    equity: float
    positions: Dict[str, Position] = field(default_factory=dict)
    orders: Dict[str, Order] = field(default_factory=dict)
    total_pnl: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0


class TradingEngine:
    """Торговый движок"""
    
    def __init__(
        self,
        account_id: str,
        mode: TradeMode = TradeMode.PAPER,
        initial_balance: float = 100000.0
    ):
        """
        Инициализация торгового движка
        
        Args:
            account_id: ID счета
            mode: Режим торговли
            initial_balance: Начальный баланс
        """
        self.account_id = account_id
        self.mode = mode
        self.state = TradingState(
            balance=initial_balance,
            equity=initial_balance
        )
        
        # ML модели
        self.model_ensemble = ModelEnsemble()
        self.prediction_interval = settings.prediction_interval
        
        # Риск-менеджмент
        self.max_position_size = settings.max_position_size
        self.risk_per_trade = settings.risk_per_trade
        self.stop_loss_percent = settings.stop_loss_percent
        self.take_profit_percent = settings.take_profit_percent
        
        # Торговые инструменты
        self.trading_instruments = []
        
        # История торговли
        self.trade_history = []
        
        logger.info(f"Торговый движок инициализирован в режиме {mode.value}")
    
    async def initialize(self, instruments: List[Dict]):
        """
        Инициализация движка
        
        Args:
            instruments: Список инструментов для торговли
        """
        self.trading_instruments = instruments
        
        # Загрузить модели
        await self._load_models()
        
        # Собрать исторические данные
        for instrument in instruments:
            figi = instrument['figi']
            await data_collector.collect_historical_data(figi, days=365)
        
        logger.info(f"Движок инициализирован для {len(instruments)} инструментов")
    
    async def _load_models(self):
        """Загрузить обученные модели"""
        try:
            # Создаем модели
            lstm_model = ModelFactory.create_model('lstm')
            transformer_model = ModelFactory.create_model('transformer')
            hybrid_model = ModelFactory.create_model('hybrid')
            
            # Загружаем веса (если есть)
            if os.path.exists('models/lstm_best.h5'):
                lstm_model.load('models/lstm_best.h5')
            
            if os.path.exists('models/transformer_best.h5'):
                transformer_model.load('models/transformer_best.h5')
            
            if os.path.exists('models/hybrid_best.h5'):
                hybrid_model.load('models/hybrid_best.h5')
            
            # Добавляем в ансамбль
            self.model_ensemble.add_model(lstm_model, weight=0.3)
            self.model_ensemble.add_model(transformer_model, weight=0.4)
            self.model_ensemble.add_model(hybrid_model, weight=0.3)
            
            logger.info("Модели загружены в ансамбль")
            
        except Exception as e:
            logger.error(f"Ошибка загрузки моделей: {e}")
    
    async def run(self):
        """Запустить торговый движок"""
        logger.info("Запуск торгового движка")
        
        while True:
            try:
                # Обновить состояние
                await self._update_state()
                
                # Получить прогнозы
                predictions = await self._get_predictions()
                
                # Принять торговые решения
                await self._make_trading_decisions(predictions)
                
                # Управление позициями
                await self._manage_positions()
                
                # Ожидание следующего цикла
                await asyncio.sleep(self.prediction_interval)
                
            except KeyboardInterrupt:
                logger.info("Остановка торгового движка")
                break
            except Exception as e:
                logger.error(f"Ошибка в торговом цикле: {e}")
                await asyncio.sleep(60)
    
    async def _update_state(self):
        """Обновить состояние системы"""
        # Обновить баланс и позиции
        if self.mode == TradeMode.LIVE:
            portfolio = await api_client.get_portfolio(self.account_id)
            self.state.balance = portfolio.get('total_amount_currencies', 0)
            
            # Обновить позиции
            for pos_data in portfolio.get('positions', []):
                figi = pos_data['figi']
                if figi in self.state.positions:
                    self.state.positions[figi].update_pnl(pos_data['current_price'])
        
        # Пересчитать equity
        self.state.equity = self.state.balance
        for position in self.state.positions.values():
            self.state.equity += position.unrealized_pnl
    
    async def _get_predictions(self) -> Dict[str, float]:
        """
        Получить прогнозы от моделей
        
        Returns:
            Словарь {figi: prediction}
        """
        predictions = {}
        
        for instrument in self.trading_instruments:
            figi = instrument['figi']
            
            # Получить последние данные
            df = data_collector.historical_data.get(figi)
            if df is None or len(df) < 60:
                continue
            
            # Подготовить признаки
            X, _ = data_collector.prepare_features(df, lookback=60)
            if X is None or len(X) == 0:
                continue
            
            # Получить прогноз от ансамбля
            try:
                prediction = self.model_ensemble.predict(X[-1:])
                predictions[figi] = float(prediction[0])
                
                logger.debug(f"Прогноз для {instrument['ticker']}: {prediction[0]:.4f}")
                
            except Exception as e:
                logger.error(f"Ошибка прогнозирования для {figi}: {e}")
        
        return predictions
    
    async def _make_trading_decisions(self, predictions: Dict[str, float]):
        """
        Принять торговые решения на основе прогнозов
        
        Args:
            predictions: Прогнозы изменения цены
        """
        for instrument in self.trading_instruments:
            figi = instrument['figi']
            ticker = instrument['ticker']
            
            if figi not in predictions:
                continue
            
            prediction = predictions[figi]
            
            # Если уже есть позиция, пропускаем
            if figi in self.state.positions:
                continue
            
            # Получить текущую цену
            current_data = await data_collector.get_real_time_data(figi)
            if not current_data:
                continue
            
            current_price = current_data['price']
            
            # Логика принятия решений
            # Покупаем, если прогноз роста > 1%
            if prediction > 0.01:
                await self._open_position(
                    figi=figi,
                    ticker=ticker,
                    operation=OperationType.BUY,
                    current_price=current_price
                )
            
            # Продаем, если прогноз падения < -1%
            elif prediction < -0.01:
                await self._open_position(
                    figi=figi,
                    ticker=ticker,
                    operation=OperationType.SELL,
                    current_price=current_price
                )
    
    async def _open_position(
        self,
        figi: str,
        ticker: str,
        operation: OperationType,
        current_price: float
    ):
        """
        Открыть позицию
        
        Args:
            figi: FIGI инструмента
            ticker: Тикер
            operation: Операция (BUY/SELL)
            current_price: Текущая цена
        """
        # Рассчитать размер позиции
        position_size = self._calculate_position_size(current_price)
        
        if position_size <= 0:
            logger.warning(f"Недостаточно средств для открытия позиции {ticker}")
            return
        
        # Рассчитать количество лотов
        quantity = int(position_size / current_price)
        
        if quantity <= 0:
            logger.warning(f"Количество лотов должно быть больше 0 для {ticker}")
            return
        
        # Рассчитать стоп-лосс и тейк-профит
        if operation == OperationType.BUY:
            stop_loss = current_price * (1 - self.stop_loss_percent)
            take_profit = current_price * (1 + self.take_profit_percent)
        else:  # SELL
            stop_loss = current_price * (1 + self.stop_loss_percent)
            take_profit = current_price * (1 - self.take_profit_percent)
        
        # Создать позицию
        position = Position(
            figi=figi,
            ticker=ticker,
            quantity=quantity,
            entry_price=current_price,
            current_price=current_price,
            entry_time=datetime.now(),
            stop_loss=stop_loss,
            take_profit=take_profit
        )
        
        # Разместить ордер
        if self.mode == TradeMode.LIVE:
            order_id = await api_client.place_market_order(
                account_id=self.account_id,
                figi=figi,
                lots=quantity,
                operation=operation
            )
            
            if order_id:
                order = Order(
                    order_id=order_id,
                    figi=figi,
                    ticker=ticker,
                    operation=operation,
                    quantity=quantity,
                    price=current_price,
                    order_type=OrderType.MARKET,
                    status=OrderStatus.OPEN,
                    timestamp=datetime.now()
                )
                self.state.orders[order_id] = order
        
        # Добавить позицию
        self.state.positions[figi] = position
        self.state.balance -= position_size
        
        logger.info(
            f"Открыта позиция {operation.value} {ticker}: "
            f"{quantity} лотов @ {current_price:.2f}, "
            f"SL: {stop_loss:.2f}, TP: {take_profit:.2f}"
        )
    
    def _calculate_position_size(self, price: float) -> float:
        """
        Рассчитать размер позиции на основе риск-менеджмента
        
        Args:
            price: Цена инструмента
            
        Returns:
            Размер позиции в рублях
        """
        # Риск на сделку = баланс * risk_per_trade
        risk_amount = self.state.equity * self.risk_per_trade
        
        # Размер позиции с учетом стоп-лосса
        position_size = risk_amount / self.stop_loss_percent
        
        # Ограничить максимальным размером
        position_size = min(position_size, self.max_position_size)
        
        # Ограничить доступным балансом
        position_size = min(position_size, self.state.balance * 0.95)
        
        return position_size
    
    async def _manage_positions(self):
        """Управление открытыми позициями"""
        positions_to_close = []
        
        for figi, position in self.state.positions.items():
            # Обновить текущую цену
            current_data = await data_collector.get_real_time_data(figi)
            if current_data:
                position.update_pnl(current_data['price'])
            
            # Проверить стоп-лосс
            if position.check_stop_loss():
                logger.info(f"Стоп-лосс сработал для {position.ticker}")
                positions_to_close.append((figi, "stop_loss"))
            
            # Проверить тейк-профит
            elif position.check_take_profit():
                logger.info(f"Тейк-профит сработал для {position.ticker}")
                positions_to_close.append((figi, "take_profit"))
        
        # Закрыть позиции
        for figi, reason in positions_to_close:
            await self._close_position(figi, reason)
    
    async def _close_position(self, figi: str, reason: str):
        """
        Закрыть позицию
        
        Args:
            figi: FIGI инструмента
            reason: Причина закрытия
        """
        if figi not in self.state.positions:
            return
        
        position = self.state.positions[figi]
        
        # Рассчитать PnL
        pnl = position.unrealized_pnl
        position.realized_pnl = pnl
        
        # Обновить статистику
        self.state.total_pnl += pnl
        self.state.total_trades += 1
        
        if pnl > 0:
            self.state.winning_trades += 1
        else:
            self.state.losing_trades += 1
        
        self.state.win_rate = (
            self.state.winning_trades / self.state.total_trades
            if self.state.total_trades > 0 else 0
        )
        
        # Обновить баланс
        self.state.balance += position.entry_price * position.quantity + pnl
        
        # Закрыть ордер (если в реальном режиме)
        if self.mode == TradeMode.LIVE:
            # Найти соответствующий ордер
            for order_id, order in self.state.orders.items():
                if order.figi == figi and order.status == OrderStatus.OPEN:
                    # Разместить встречный ордер
                    opposite_operation = (
                        OperationType.SELL if order.operation == OperationType.BUY
                        else OperationType.BUY
                    )
                    
                    await api_client.place_market_order(
                        account_id=self.account_id,
                        figi=figi,
                        lots=position.quantity,
                        operation=opposite_operation
                    )
                    
                    order.status = OrderStatus.FILLED
                    break
        
        # Добавить в историю
        self.trade_history.append({
            'ticker': position.ticker,
            'entry_time': position.entry_time,
            'exit_time': datetime.now(),
            'entry_price': position.entry_price,
            'exit_price': position.current_price,
            'quantity': position.quantity,
            'pnl': pnl,
            'reason': reason,
        })
        
        logger.info(
            f"Позиция закрыта {position.ticker}: "
            f"PnL: {pnl:.2f} руб., Причина: {reason}"
        )
        
        # Удалить позицию
        del self.state.positions[figi]
    
    def get_statistics(self) -> Dict:
        """Получить статистику торговли"""
        return {
            'balance': self.state.balance,
            'equity': self.state.equity,
            'total_pnl': self.state.total_pnl,
            'total_trades': self.state.total_trades,
            'winning_trades': self.state.winning_trades,
            'losing_trades': self.state.losing_trades,
            'win_rate': self.state.win_rate,
            'open_positions': len(self.state.positions),
            'mode': self.mode.value,
        }
    
    def get_positions(self) -> List[Dict]:
        """Получить информацию о позициях"""
        return [
            {
                'ticker': pos.ticker,
                'quantity': pos.quantity,
                'entry_price': pos.entry_price,
                'current_price': pos.current_price,
                'unrealized_pnl': pos.unrealized_pnl,
                'entry_time': pos.entry_time.isoformat(),
            }
            for pos in self.state.positions.values()
        ]
    
    def get_trade_history(self, limit: int = 100) -> List[Dict]:
        """Получить историю сделок"""
        return self.trade_history[-limit:]
