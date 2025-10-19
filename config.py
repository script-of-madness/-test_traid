"""
Конфигурация торговой системы
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Literal


class Settings(BaseSettings):
    """Настройки приложения"""
    
    # Tinkoff API
    tinkoff_token: str = Field(..., env="TINKOFF_TOKEN")
    tinkoff_sandbox_token: str = Field(..., env="TINKOFF_SANDBOX_TOKEN")
    
    # Режим работы
    mode: Literal["sandbox", "production"] = Field("sandbox", env="MODE")
    
    # Торговые параметры
    max_position_size: float = Field(100000, env="MAX_POSITION_SIZE")
    risk_per_trade: float = Field(0.02, env="RISK_PER_TRADE")
    stop_loss_percent: float = Field(0.02, env="STOP_LOSS_PERCENT")
    take_profit_percent: float = Field(0.04, env="TAKE_PROFIT_PERCENT")
    
    # База данных
    database_url: str = Field("sqlite:///./trading.db", env="DATABASE_URL")
    
    # Логирование
    log_level: str = Field("INFO", env="LOG_LEVEL")
    log_file: str = Field("logs/trading.log", env="LOG_FILE")
    
    # ML параметры
    model_update_interval: int = Field(3600, env="MODEL_UPDATE_INTERVAL")
    prediction_interval: int = Field(300, env="PREDICTION_INTERVAL")
    
    # Веб-сервер
    web_host: str = Field("0.0.0.0", env="WEB_HOST")
    web_port: int = Field(8000, env="WEB_PORT")
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Глобальный экземпляр настроек
settings = Settings()
