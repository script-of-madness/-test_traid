"""
Нейронные модели для прогнозирования цен
"""
import os
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Tuple, Optional, Dict, List
from loguru import logger

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, BatchNormalization,
    Input, Conv1D, MaxPooling1D, Flatten,
    MultiHeadAttention, LayerNormalization,
    GlobalAveragePooling1D, Concatenate
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split


class LSTMModel:
    """LSTM модель для прогнозирования временных рядов"""
    
    def __init__(self, lookback: int = 60, features: int = 24):
        """
        Инициализация LSTM модели
        
        Args:
            lookback: Количество временных шагов для анализа
            features: Количество признаков
        """
        self.lookback = lookback
        self.features = features
        self.model = None
        self.scaler = MinMaxScaler()
        self.history = None
        
    def build_model(self) -> Model:
        """Построить архитектуру модели"""
        model = Sequential([
            # Первый LSTM слой с возвратом последовательностей
            LSTM(128, return_sequences=True, input_shape=(self.lookback, self.features)),
            Dropout(0.2),
            BatchNormalization(),
            
            # Второй LSTM слой
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            BatchNormalization(),
            
            # Третий LSTM слой
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            BatchNormalization(),
            
            # Полносвязные слои
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='linear')  # Линейная активация для регрессии
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae', 'mape']
        )
        
        self.model = model
        logger.info("LSTM модель построена")
        return model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32
    ) -> Dict:
        """
        Обучить модель
        
        Args:
            X_train: Обучающие данные
            y_train: Обучающие метки
            X_val: Валидационные данные
            y_val: Валидационные метки
            epochs: Количество эпох
            batch_size: Размер батча
            
        Returns:
            История обучения
        """
        if self.model is None:
            self.build_model()
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'models/lstm_best.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        logger.info(f"Начало обучения LSTM модели на {len(X_train)} образцах")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Обучение LSTM модели завершено")
        
        return {
            'loss': self.history.history['loss'],
            'val_loss': self.history.history['val_loss'],
            'mae': self.history.history['mae'],
            'val_mae': self.history.history['val_mae'],
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказать значения"""
        if self.model is None:
            raise ValueError("Модель не обучена")
        
        predictions = self.model.predict(X, verbose=0)
        return predictions.flatten()
    
    def save(self, filepath: str):
        """Сохранить модель"""
        if self.model is not None:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            self.model.save(filepath)
            logger.info(f"Модель сохранена: {filepath}")
    
    def load(self, filepath: str):
        """Загрузить модель"""
        self.model = keras.models.load_model(filepath)
        logger.info(f"Модель загружена: {filepath}")


class TransformerModel:
    """Transformer модель для прогнозирования временных рядов"""
    
    def __init__(self, lookback: int = 60, features: int = 24, d_model: int = 128):
        """
        Инициализация Transformer модели
        
        Args:
            lookback: Количество временных шагов
            features: Количество признаков
            d_model: Размерность модели
        """
        self.lookback = lookback
        self.features = features
        self.d_model = d_model
        self.model = None
        self.scaler = StandardScaler()
        
    def build_model(self) -> Model:
        """Построить архитектуру Transformer"""
        
        # Входной слой
        inputs = Input(shape=(self.lookback, self.features))
        
        # Проекция признаков в d_model
        x = Dense(self.d_model)(inputs)
        
        # Multi-Head Attention
        attention_output = MultiHeadAttention(
            num_heads=8,
            key_dim=self.d_model // 8
        )(x, x)
        
        # Add & Norm
        x = LayerNormalization()(attention_output + x)
        
        # Feed Forward
        ff_output = Dense(self.d_model * 4, activation='relu')(x)
        ff_output = Dense(self.d_model)(ff_output)
        
        # Add & Norm
        x = LayerNormalization()(ff_output + x)
        
        # Global Average Pooling
        x = GlobalAveragePooling1D()(x)
        
        # Classification head
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.2)(x)
        x = Dense(32, activation='relu')(x)
        outputs = Dense(1, activation='linear')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=Adam(learning_rate=0.0001),
            loss='huber',  # Устойчива к выбросам
            metrics=['mae', 'mape']
        )
        
        self.model = model
        logger.info("Transformer модель построена")
        return model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32
    ) -> Dict:
        """Обучить модель"""
        if self.model is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=20,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=8,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'models/transformer_best.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        logger.info(f"Начало обучения Transformer модели на {len(X_train)} образцах")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Обучение Transformer модели завершено")
        
        return {
            'loss': self.history.history['loss'],
            'val_loss': self.history.history['val_loss'],
            'mae': self.history.history['mae'],
            'val_mae': self.history.history['val_mae'],
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказать значения"""
        if self.model is None:
            raise ValueError("Модель не обучена")
        
        predictions = self.model.predict(X, verbose=0)
        return predictions.flatten()
    
    def save(self, filepath: str):
        """Сохранить модель"""
        if self.model is not None:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            self.model.save(filepath)
            logger.info(f"Модель сохранена: {filepath}")
    
    def load(self, filepath: str):
        """Загрузить модель"""
        self.model = keras.models.load_model(filepath)
        logger.info(f"Модель загружена: {filepath}")


class HybridModel:
    """Гибридная модель (LSTM + Transformer)"""
    
    def __init__(self, lookback: int = 60, features: int = 24):
        self.lookback = lookback
        self.features = features
        self.model = None
        
    def build_model(self) -> Model:
        """Построить гибридную архитектуру"""
        inputs = Input(shape=(self.lookback, self.features))
        
        # LSTM ветка
        lstm_branch = LSTM(64, return_sequences=True)(inputs)
        lstm_branch = LSTM(32, return_sequences=False)(lstm_branch)
        lstm_branch = Dense(16, activation='relu')(lstm_branch)
        
        # Transformer ветка
        x = Dense(128)(inputs)
        attention = MultiHeadAttention(num_heads=8, key_dim=16)(x, x)
        attention = LayerNormalization()(attention + x)
        transformer_branch = GlobalAveragePooling1D()(attention)
        transformer_branch = Dense(32, activation='relu')(transformer_branch)
        
        # Объединение
        combined = Concatenate()([lstm_branch, transformer_branch])
        combined = Dense(32, activation='relu')(combined)
        combined = Dropout(0.3)(combined)
        outputs = Dense(1, activation='linear')(combined)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=Adam(learning_rate=0.0005),
            loss='mse',
            metrics=['mae']
        )
        
        self.model = model
        logger.info("Гибридная модель построена")
        return model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32
    ) -> Dict:
        """Обучить модель"""
        if self.model is None:
            self.build_model()
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                verbose=1
            ),
            ModelCheckpoint(
                'models/hybrid_best.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        logger.info(f"Начало обучения гибридной модели")
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Обучение гибридной модели завершено")
        
        return {
            'loss': self.history.history['loss'],
            'val_loss': self.history.history['val_loss'],
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказать значения"""
        if self.model is None:
            raise ValueError("Модель не обучена")
        
        predictions = self.model.predict(X, verbose=0)
        return predictions.flatten()
    
    def save(self, filepath: str):
        """Сохранить модель"""
        if self.model is not None:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            self.model.save(filepath)
            logger.info(f"Модель сохранена: {filepath}")
    
    def load(self, filepath: str):
        """Загрузить модель"""
        self.model = keras.models.load_model(filepath)
        logger.info(f"Модель загружена: {filepath}")


class ModelEnsemble:
    """Ансамбль моделей для улучшения прогнозов"""
    
    def __init__(self):
        self.models = []
        self.weights = []
        
    def add_model(self, model, weight: float = 1.0):
        """Добавить модель в ансамбль"""
        self.models.append(model)
        self.weights.append(weight)
        logger.info(f"Модель добавлена в ансамбль с весом {weight}")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказать с помощью ансамбля"""
        if not self.models:
            raise ValueError("Ансамбль пуст")
        
        predictions = []
        for model in self.models:
            pred = model.predict(X)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        weights = np.array(self.weights)
        weights = weights / weights.sum()  # Нормализация весов
        
        # Взвешенное среднее
        ensemble_pred = np.average(predictions, axis=0, weights=weights)
        
        return ensemble_pred
    
    def set_weights(self, weights: List[float]):
        """Установить веса моделей"""
        if len(weights) != len(self.models):
            raise ValueError("Количество весов не совпадает с количеством моделей")
        
        self.weights = weights
        logger.info(f"Веса ансамбля обновлены: {weights}")


# Фабрика моделей
class ModelFactory:
    """Фабрика для создания моделей"""
    
    @staticmethod
    def create_model(model_type: str, lookback: int = 60, features: int = 24):
        """
        Создать модель по типу
        
        Args:
            model_type: Тип модели ('lstm', 'transformer', 'hybrid')
            lookback: Количество временных шагов
            features: Количество признаков
            
        Returns:
            Экземпляр модели
        """
        if model_type.lower() == 'lstm':
            return LSTMModel(lookback=lookback, features=features)
        elif model_type.lower() == 'transformer':
            return TransformerModel(lookback=lookback, features=features)
        elif model_type.lower() == 'hybrid':
            return HybridModel(lookback=lookback, features=features)
        else:
            raise ValueError(f"Неизвестный тип модели: {model_type}")
