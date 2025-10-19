"""
Mock клиент для демонстрации работы системы (без реального API)
"""
import asyncio
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from loguru import logger
import numpy as np

from config import settings


class TinkoffAPIClientMock:
    """Mock клиент для демонстрации"""
    
    def __init__(self):
        """Инициализация mock API клиента"""
        self.is_sandbox = settings.mode == "sandbox"
        logger.info("Используется MOCK API клиент (для демонстрации)")
    
    async def get_accounts(self) -> List[Dict]:
        """Получить список счетов (mock)"""
        return [
            {
                "id": "mock_account_1",
                "type": "Tinkoff",
                "name": "Брокерский счет",
                "status": "Open",
            }
        ]
    
    async def get_portfolio(self, account_id: str) -> Dict:
        """Получить портфель (mock)"""
        return {
            "total_amount_shares": 100000.0,
            "total_amount_bonds": 0.0,
            "total_amount_etf": 0.0,
            "total_amount_currencies": 50000.0,
            "total_amount_futures": 0.0,
            "expected_yield": 5000.0,
            "positions": [],
        }
    
    async def get_market_stocks(self) -> List[Dict]:
        """Получить список акций (mock)"""
        return [
            {
                "figi": "BBG004730N88",
                "ticker": "SBER",
                "isin": "RU0009029540",
                "name": "Сбербанк",
                "currency": "RUB",
                "lot": 10,
                "min_price_increment": 0.01,
            },
            {
                "figi": "BBG004730ZJ9",
                "ticker": "GAZP",
                "isin": "RU0007661625",
                "name": "Газпром",
                "currency": "RUB",
                "lot": 10,
                "min_price_increment": 0.01,
            },
            {
                "figi": "BBG0047315Y7",
                "ticker": "LKOH",
                "isin": "RU0009024277",
                "name": "Лукойл",
                "currency": "RUB",
                "lot": 1,
                "min_price_increment": 0.01,
            },
        ]
    
    async def get_candles(
        self,
        figi: str,
        from_date: datetime,
        to_date: datetime,
        interval: str = "hour"
    ) -> List[Dict]:
        """Получить свечи (mock - генерируем случайные данные)"""
        logger.info(f"Генерация mock данных для {figi}")
        
        # Генерируем случайные данные
        num_candles = int((to_date - from_date).total_seconds() / 3600)  # По часам
        
        base_price = 250.0 if "SBER" in figi else 150.0 if "GAZP" in figi else 7000.0
        
        candles = []
        current_price = base_price
        
        for i in range(num_candles):
            # Случайное изменение цены
            change = np.random.normal(0, 0.02)  # 2% волатильность
            current_price *= (1 + change)
            
            high = current_price * (1 + abs(np.random.normal(0, 0.01)))
            low = current_price * (1 - abs(np.random.normal(0, 0.01)))
            
            candles.append({
                "time": from_date + timedelta(hours=i),
                "open": current_price * 0.999,
                "high": high,
                "low": low,
                "close": current_price,
                "volume": int(np.random.uniform(1000000, 5000000)),
            })
        
        return candles
    
    async def get_last_prices(self, figis: List[str]) -> Dict[str, float]:
        """Получить последние цены (mock)"""
        prices = {}
        for figi in figis:
            if "SBER" in figi:
                prices[figi] = 250.0 + np.random.normal(0, 5)
            elif "GAZP" in figi:
                prices[figi] = 150.0 + np.random.normal(0, 3)
            elif "LKOH" in figi:
                prices[figi] = 7000.0 + np.random.normal(0, 100)
            else:
                prices[figi] = 100.0 + np.random.normal(0, 10)
        
        return prices
    
    async def place_limit_order(
        self,
        account_id: str,
        figi: str,
        lots: int,
        operation: str,
        price: float
    ) -> Optional[str]:
        """Разместить лимитную заявку (mock)"""
        logger.info(f"[MOCK] Размещена лимитная заявка: {operation} {lots} лотов @ {price:.2f}")
        return f"mock_order_{datetime.now().timestamp()}"
    
    async def place_market_order(
        self,
        account_id: str,
        figi: str,
        lots: int,
        operation: str
    ) -> Optional[str]:
        """Разместить рыночную заявку (mock)"""
        logger.info(f"[MOCK] Размещена рыночная заявка: {operation} {lots} лотов")
        return f"mock_order_{datetime.now().timestamp()}"
    
    async def cancel_order(self, account_id: str, order_id: str) -> bool:
        """Отменить заявку (mock)"""
        logger.info(f"[MOCK] Заявка {order_id} отменена")
        return True
    
    async def get_orders(self, account_id: str) -> List[Dict]:
        """Получить список активных заявок (mock)"""
        return []
    
    async def get_operations(
        self,
        account_id: str,
        from_date: datetime,
        to_date: datetime,
        figi: Optional[str] = None
    ) -> List[Dict]:
        """Получить операции (mock)"""
        return []


# Глобальный экземпляр клиента
api_client = TinkoffAPIClientMock()
