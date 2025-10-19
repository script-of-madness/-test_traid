"""
Главный файл для запуска торговой системы
"""
import asyncio
import sys
from loguru import logger
from datetime import datetime

from config import settings
from web_interface import app
import uvicorn


def setup_logging():
    """Настройка логирования"""
    logger.remove()
    
    # Консольный вывод
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=settings.log_level
    )
    
    # Файловый вывод
    logger.add(
        settings.log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=settings.log_level,
        rotation="100 MB",
        retention="30 days"
    )
    
    logger.info("Логирование настроено")


def print_banner():
    """Вывести баннер"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║         🚀 ТОРГОВАЯ СИСТЕМА С НЕЙРОННЫМИ СЕТЯМИ 🚀         ║
    ║                                                              ║
    ║              Интеллектуальный трейдинг на                     ║
    ║              российском фондовом рынке                        ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    
    📊 Режим: {mode}
    💰 Начальный баланс: {balance} ₽
    🎯 Риск на сделку: {risk}%
    🛡️  Стоп-лосс: {sl}%
    📈 Тейк-профит: {tp}%
    
    🌐 Веб-интерфейс: http://{host}:{port}
    
    ⚠️  ВНИМАНИЕ: Торговля на финансовых рынках сопряжена с рисками!
    ⚠️  Используйте только средства, потеря которых не критична!
    
    """.format(
        mode=settings.mode.upper(),
        balance=100000,
        risk=settings.risk_per_trade * 100,
        sl=settings.stop_loss_percent * 100,
        tp=settings.take_profit_percent * 100,
        host=settings.web_host,
        port=settings.web_port
    )
    
    print(banner)


async def main():
    """Главная функция"""
    setup_logging()
    print_banner()
    
    logger.info("Запуск торговой системы")
    logger.info(f"Режим: {settings.mode}")
    logger.info(f"Токен: {'***' + settings.tinkoff_token[-4:]}")
    
    if settings.mode == "production":
        logger.warning("⚠️  ВНИМАНИЕ: Запуск в РЕАЛЬНОМ режиме с РЕАЛЬНЫМИ деньгами!")
        response = input("Вы уверены? (yes/no): ")
        if response.lower() != "yes":
            logger.info("Запуск отменен пользователем")
            return
    
    # Запустить веб-сервер
    logger.info(f"Запуск веб-сервера на http://{settings.web_host}:{settings.web_port}")
    
    config = uvicorn.Config(
        app,
        host=settings.web_host,
        port=settings.web_port,
        log_level="info"
    )
    server = uvicorn.Server(config)
    
    await server.serve()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Остановка системы")
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}")
        sys.exit(1)
