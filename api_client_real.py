"""
Реальный клиент для работы с Tinkoff Investments API
"""
import asyncio
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from loguru import logger

from tinkoff.invest import Client, AsyncClient
from tinkoff.invest.constants import INVEST_GRPC_API, INVEST_GRPC_API_SANDBOX
from tinkoff.invest.schemas import (
    CandleInterval,
    OrderDirection,
    OrderType as TinkoffOrderType,
    Quotation,
    OrderExecutionReportStatus,
)

from config import settings


class TinkoffAPIClient:
    """Клиент для работы с Tinkoff Investments API"""
    
    def __init__(self):
        """Инициализация API клиента"""
        self.token = settings.tinkoff_sandbox_token if settings.mode == "sandbox" else settings.tinkoff_token
        self.is_sandbox = settings.mode == "sandbox"
        
        # Выбор endpoint
        if self.is_sandbox:
            self.endpoint = INVEST_GRPC_API_SANDBOX
            logger.info("Работаем в режиме SANDBOX")
        else:
            self.endpoint = INVEST_GRPC_API
            logger.warning("⚠️  РАБОТАЕМ В РЕАЛЬНОМ РЕЖИМЕ С РЕАЛЬНЫМИ ДЕНЬГАМИ!")
        
        logger.info(f"API клиент инициализирован")
    
    async def get_accounts(self) -> List[Dict]:
        """Получить список счетов"""
        try:
            async with AsyncClient(self.token, target=self.endpoint) as client:
                accounts_response = await client.users.get_accounts()
                
                accounts = []
                for acc in accounts_response.accounts:
                    accounts.append({
                        "id": acc.id,
                        "type": acc.type.name,
                        "name": acc.name,
                        "status": acc.status.name,
                        "access_level": acc.access_level.name,
                    })
                
                return accounts
        except Exception as e:
            logger.error(f"Ошибка получения счетов: {e}")
            return []
    
    async def get_portfolio(self, account_id: str) -> Dict:
        """Получить портфель"""
        try:
            async with AsyncClient(self.token, target=self.endpoint) as client:
                portfolio_response = await client.operations.get_portfolio(account_id=account_id)
                
                positions = []
                for pos in portfolio_response.positions:
                    positions.append({
                        "figi": pos.figi,
                        "instrument_type": pos.instrument_type.name,
                        "quantity": self._quotation_to_float(pos.quantity),
                        "average_position_price": self._money_value_to_float(pos.average_position_price),
                        "expected_yield": self._quotation_to_float(pos.expected_yield),
                        "current_price": self._money_value_to_float(pos.current_price),
                        "current_nkd": self._money_value_to_float(pos.current_nkd) if pos.current_nkd else 0,
                    })
                
                return {
                    "total_amount_shares": self._money_value_to_float(portfolio_response.total_amount_shares),
                    "total_amount_bonds": self._money_value_to_float(portfolio_response.total_amount_bonds),
                    "total_amount_etf": self._money_value_to_float(portfolio_response.total_amount_etf),
                    "total_amount_currencies": self._money_value_to_float(portfolio_response.total_amount_currencies),
                    "total_amount_futures": self._money_value_to_float(portfolio_response.total_amount_futures),
                    "expected_yield": self._quotation_to_float(portfolio_response.expected_yield),
                    "positions": positions,
                }
        except Exception as e:
            logger.error(f"Ошибка получения портфеля: {e}")
            return {}
    
    async def get_market_stocks(self) -> List[Dict]:
        """Получить список акций"""
        try:
            async with AsyncClient(self.token, target=self.endpoint) as client:
                shares_response = await client.instruments.shares(instrument_status=1)  # 1 = INSTRUMENT_STATUS_BASE
                
                stocks = []
                for share in shares_response.instruments[:100]:  # Ограничиваем 100 акциями
                    stocks.append({
                        "figi": share.figi,
                        "ticker": share.ticker,
                        "isin": share.isin,
                        "name": share.name,
                        "currency": share.currency,
                        "lot": share.lot,
                        "min_price_increment": self._quotation_to_float(share.min_price_increment),
                    })
                
                return stocks
        except Exception as e:
            logger.error(f"Ошибка получения списка акций: {e}")
            return []
    
    async def get_candles(
        self,
        figi: str,
        from_date: datetime,
        to_date: datetime,
        interval: str = "hour"
    ) -> List[Dict]:
        """Получить свечи"""
        try:
            # Конвертация интервала
            interval_map = {
                "minute": CandleInterval.CANDLE_INTERVAL_1_MIN,
                "5min": CandleInterval.CANDLE_INTERVAL_5_MIN,
                "15min": CandleInterval.CANDLE_INTERVAL_15_MIN,
                "hour": CandleInterval.CANDLE_INTERVAL_HOUR,
                "day": CandleInterval.CANDLE_INTERVAL_DAY,
            }
            
            candle_interval = interval_map.get(interval, CandleInterval.CANDLE_INTERVAL_HOUR)
            
            async with AsyncClient(self.token, target=self.endpoint) as client:
                candles_response = await client.market_data.get_candles(
                    figi=figi,
                    from_=from_date,
                    to=to_date,
                    interval=candle_interval
                )
                
                result = []
                for candle in candles_response.candles:
                    result.append({
                        "time": candle.time,
                        "open": self._quotation_to_float(candle.open),
                        "high": self._quotation_to_float(candle.high),
                        "low": self._quotation_to_float(candle.low),
                        "close": self._quotation_to_float(candle.close),
                        "volume": candle.volume,
                    })
                
                return result
        except Exception as e:
            logger.error(f"Ошибка получения свечей для {figi}: {e}")
            return []
    
    async def get_last_prices(self, figis: List[str]) -> Dict[str, float]:
        """Получить последние цены"""
        try:
            async with AsyncClient(self.token, target=self.endpoint) as client:
                last_prices_response = await client.market_data.get_last_prices(figi=figis)
                
                prices = {}
                for price_info in last_prices_response.last_prices:
                    prices[price_info.figi] = self._quotation_to_float(price_info.price)
                
                return prices
        except Exception as e:
            logger.error(f"Ошибка получения цен: {e}")
            return {}
    
    async def place_limit_order(
        self,
        account_id: str,
        figi: str,
        lots: int,
        operation: str,
        price: float
    ) -> Optional[str]:
        """Разместить лимитную заявку"""
        try:
            # Конвертация направления
            direction = OrderDirection.ORDER_DIRECTION_BUY if operation == "Buy" else OrderDirection.ORDER_DIRECTION_SELL
            
            async with AsyncClient(self.token, target=self.endpoint) as client:
                order_response = await client.orders.post_order(
                    figi=figi,
                    quantity=lots,
                    price=self._float_to_quotation(price),
                    direction=direction,
                    account_id=account_id,
                    order_type=TinkoffOrderType.ORDER_TYPE_LIMIT,
                )
                
                if order_response.execution_report_status == OrderExecutionReportStatus.EXECUTION_REPORT_STATUS_NEW:
                    logger.info(f"Размещена лимитная заявка: {order_response.order_id}")
                    return order_response.order_id
                else:
                    logger.error(f"Ошибка размещения заявки: {order_response.message}")
                    return None
        except Exception as e:
            logger.error(f"Ошибка размещения лимитной заявки: {e}")
            return None
    
    async def place_market_order(
        self,
        account_id: str,
        figi: str,
        lots: int,
        operation: str
    ) -> Optional[str]:
        """Разместить рыночную заявку"""
        try:
            # Конвертация направления
            direction = OrderDirection.ORDER_DIRECTION_BUY if operation == "Buy" else OrderDirection.ORDER_DIRECTION_SELL
            
            async with AsyncClient(self.token, target=self.endpoint) as client:
                order_response = await client.orders.post_order(
                    figi=figi,
                    quantity=lots,
                    direction=direction,
                    account_id=account_id,
                    order_type=TinkoffOrderType.ORDER_TYPE_MARKET,
                )
                
                if order_response.execution_report_status == OrderExecutionReportStatus.EXECUTION_REPORT_STATUS_NEW:
                    logger.info(f"Размещена рыночная заявка: {order_response.order_id}")
                    return order_response.order_id
                else:
                    logger.error(f"Ошибка размещения заявки: {order_response.message}")
                    return None
        except Exception as e:
            logger.error(f"Ошибка размещения рыночной заявки: {e}")
            return None
    
    async def cancel_order(self, account_id: str, order_id: str) -> bool:
        """Отменить заявку"""
        try:
            async with AsyncClient(self.token, target=self.endpoint) as client:
                cancel_response = await client.orders.cancel_order(
                    account_id=account_id,
                    order_id=order_id
                )
                
                if cancel_response.execution_report_status == OrderExecutionReportStatus.EXECUTION_REPORT_STATUS_CANCELLED:
                    logger.info(f"Заявка {order_id} отменена")
                    return True
                else:
                    logger.error(f"Ошибка отмены заявки: {cancel_response.message}")
                    return False
        except Exception as e:
            logger.error(f"Ошибка отмены заявки: {e}")
            return False
    
    async def get_orders(self, account_id: str) -> List[Dict]:
        """Получить список активных заявок"""
        try:
            async with AsyncClient(self.token, target=self.endpoint) as client:
                orders_response = await client.orders.get_orders(account_id=account_id)
                
                orders = []
                for order in orders_response.orders:
                    orders.append({
                        "order_id": order.order_id,
                        "figi": order.figi,
                        "operation": order.direction.name,
                        "status": order.execution_report_status.name,
                        "requested_lots": order.lots_requested,
                        "executed_lots": order.lots_executed,
                        "price": self._quotation_to_float(order.initial_order_price) if order.initial_order_price else None,
                    })
                
                return orders
        except Exception as e:
            logger.error(f"Ошибка получения заявок: {e}")
            return []
    
    async def get_operations(
        self,
        account_id: str,
        from_date: datetime,
        to_date: datetime,
        figi: Optional[str] = None
    ) -> List[Dict]:
        """Получить операции"""
        try:
            async with AsyncClient(self.token, target=self.endpoint) as client:
                operations_response = await client.operations.get_operations(
                    account_id=account_id,
                    from_=from_date,
                    to=to_date,
                    figi=figi
                )
                
                operations = []
                for op in operations_response.operations:
                    operations.append({
                        "id": op.id,
                        "operation_type": op.operation_type.name,
                        "date": op.date,
                        "figi": op.figi,
                        "quantity": op.quantity,
                        "price": self._money_value_to_float(op.price) if op.price else None,
                        "payment": self._money_value_to_float(op.payment),
                        "commission": self._money_value_to_float(op.commission) if op.commission else 0,
                    })
                
                return operations
        except Exception as e:
            logger.error(f"Ошибка получения операций: {e}")
            return []
    
    # Вспомогательные методы для конвертации типов
    
    def _quotation_to_float(self, quotation: Quotation) -> float:
        """Конвертировать Quotation в float"""
        if quotation is None:
            return 0.0
        return quotation.units + quotation.nano / 1e9
    
    def _money_value_to_float(self, money_value) -> float:
        """Конвертировать MoneyValue в float"""
        if money_value is None:
            return 0.0
        return self._quotation_to_float(money_value.value)
    
    def _float_to_quotation(self, value: float) -> Quotation:
        """Конвертировать float в Quotation"""
        units = int(value)
        nano = int((value - units) * 1e9)
        return Quotation(units=units, nano=nano)


# Глобальный экземпляр клиента
api_client = TinkoffAPIClient()