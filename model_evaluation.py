"""
Модуль для оценки качества прогнозов нейронных моделей
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from loguru import logger
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error, explained_variance_score
)
from scipy import stats
import os


class ModelEvaluator:
    """Класс для оценки качества прогнозов моделей"""
    
    def __init__(self):
        self.metrics_history = {}
    
    def calculate_prediction_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray,
        model_name: str = "model"
    ) -> Dict[str, float]:
        """Рассчитать метрики качества прогнозов"""
        
        # Основные метрики
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100
        r2 = r2_score(y_true, y_pred)
        evs = explained_variance_score(y_true, y_pred)
        
        # Дополнительные метрики
        mape_robust = self._calculate_robust_mape(y_true, y_pred)
        directional_accuracy = self._calculate_directional_accuracy(y_true, y_pred)
        theil_u = self._calculate_theil_u(y_true, y_pred)
        
        # Статистические тесты
        correlation = np.corrcoef(y_true, y_pred)[0, 1]
        spearman_corr = stats.spearmanr(y_true, y_pred)[0]
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape,
            'mape_robust': mape_robust,
            'r2': r2,
            'explained_variance': evs,
            'directional_accuracy': directional_accuracy,
            'theil_u': theil_u,
            'correlation': correlation,
            'spearman_correlation': spearman_corr
        }
        
        # Сохранить в историю
        self.metrics_history[model_name] = metrics
        
        logger.info(f"Метрики для {model_name}:")
        logger.info(f"  MAE: {mae:.4f}")
        logger.info(f"  RMSE: {rmse:.4f}")
        logger.info(f"  MAPE: {mape:.2f}%")
        logger.info(f"  R²: {r2:.4f}")
        logger.info(f"  Направленная точность: {directional_accuracy:.2f}%")
        
        return metrics
    
    def _calculate_robust_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Рассчитать робастный MAPE (исключает деление на ноль)"""
        mask = y_true != 0
        if np.sum(mask) == 0:
            return float('inf')
        
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def _calculate_directional_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Рассчитать точность направления движения"""
        if len(y_true) < 2:
            return 0.0
        
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        
        return np.mean(true_direction == pred_direction) * 100
    
    def _calculate_theil_u(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Рассчитать коэффициент Тейла U"""
        numerator = np.sqrt(np.mean((y_true - y_pred) ** 2))
        denominator = np.sqrt(np.mean(y_true ** 2)) + np.sqrt(np.mean(y_pred ** 2))
        
        if denominator == 0:
            return float('inf')
        
        return numerator / denominator
    
    def create_prediction_analysis_chart(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        dates: Optional[List] = None,
        model_name: str = "Model",
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Создать график анализа прогнозов"""
        
        if dates is None:
            dates = list(range(len(y_true)))
        
        # Создать подграфики
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'Фактические vs Прогнозируемые значения',
                'Ошибки прогнозирования',
                'Q-Q график остатков',
                'Гистограмма остатков',
                'Кумулятивные ошибки',
                'Метрики качества'
            ],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # График 1: Фактические vs Прогнозируемые
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=y_true,
                name='Фактические',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=y_pred,
                name='Прогнозируемые',
                line=dict(color='red', width=2, dash='dash')
            ),
            row=1, col=1
        )
        
        # Линия идеального прогноза
        min_val = min(np.min(y_true), np.min(y_pred))
        max_val = max(np.max(y_true), np.max(y_pred))
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                name='Идеальный прогноз',
                line=dict(color='green', width=1, dash='dot'),
                mode='lines'
            ),
            row=1, col=1
        )
        
        # График 2: Ошибки
        errors = y_true - y_pred
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=errors,
                name='Ошибки',
                line=dict(color='purple', width=1)
            ),
            row=1, col=2
        )
        fig.add_hline(y=0, line_dash="dash", line_color="black", row=1, col=2)
        
        # График 3: Q-Q график
        from scipy.stats import probplot
        qq_data = probplot(errors, dist="norm")
        fig.add_trace(
            go.Scatter(
                x=qq_data[0][0],
                y=qq_data[0][1],
                mode='markers',
                name='Q-Q точки',
                marker=dict(size=4)
            ),
            row=2, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=qq_data[0][0],
                y=qq_data[1][1] + qq_data[1][0] * qq_data[0][0],
                name='Теоретическая линия',
                line=dict(color='red', width=2)
            ),
            row=2, col=1
        )
        
        # График 4: Гистограмма остатков
        fig.add_trace(
            go.Histogram(
                x=errors,
                name='Распределение ошибок',
                nbinsx=30,
                marker_color='lightblue'
            ),
            row=2, col=2
        )
        
        # График 5: Кумулятивные ошибки
        cumulative_errors = np.cumsum(np.abs(errors))
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=cumulative_errors,
                name='Кумулятивные ошибки',
                line=dict(color='orange', width=2)
            ),
            row=3, col=1
        )
        
        # График 6: Метрики (в виде текста)
        metrics = self.calculate_prediction_metrics(y_true, y_pred, model_name)
        metrics_text = f"""
        MAE: {metrics['mae']:.4f}
        RMSE: {metrics['rmse']:.4f}
        MAPE: {metrics['mape']:.2f}%
        R²: {metrics['r2']:.4f}
        Направленная точность: {metrics['directional_accuracy']:.2f}%
        Корреляция: {metrics['correlation']:.4f}
        """
        
        fig.add_annotation(
            text=metrics_text,
            xref="x6", yref="y6",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=12),
            row=3, col=2
        )
        
        # Настройка макета
        fig.update_layout(
            title=f'Анализ качества прогнозов: {model_name}',
            height=1200,
            showlegend=True,
            template='plotly_white'
        )
        
        # Настройка осей
        fig.update_xaxes(title_text="Время", row=1, col=1)
        fig.update_yaxes(title_text="Значение", row=1, col=1)
        fig.update_xaxes(title_text="Время", row=1, col=2)
        fig.update_yaxes(title_text="Ошибка", row=1, col=2)
        fig.update_xaxes(title_text="Теоретические квантили", row=2, col=1)
        fig.update_yaxes(title_text="Выборочные квантили", row=2, col=1)
        fig.update_xaxes(title_text="Ошибка", row=2, col=2)
        fig.update_yaxes(title_text="Частота", row=2, col=2)
        fig.update_xaxes(title_text="Время", row=3, col=1)
        fig.update_yaxes(title_text="Кумулятивная ошибка", row=3, col=1)
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"График анализа сохранен: {save_path}")
        
        return fig
    
    def compare_models(
        self,
        models_results: Dict[str, Dict[str, np.ndarray]],
        dates: Optional[List] = None,
        save_path: Optional[str] = None
    ) -> go.Figure:
        """Сравнить несколько моделей"""
        
        if dates is None:
            dates = list(range(len(list(models_results.values())[0]['y_true'])))
        
        # Создать подграфики
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Сравнение прогнозов',
                'Ошибки моделей',
                'Метрики качества',
                'Корреляционная матрица'
            ]
        )
        
        colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
        
        # График 1: Сравнение прогнозов
        for i, (model_name, results) in enumerate(models_results.items()):
            y_true = results['y_true']
            y_pred = results['y_pred']
            color = colors[i % len(colors)]
            
            if i == 0:  # Показать фактические значения только один раз
                fig.add_trace(
                    go.Scatter(
                        x=dates,
                        y=y_true,
                        name='Фактические',
                        line=dict(color='black', width=3)
                    ),
                    row=1, col=1
                )
            
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=y_pred,
                    name=f'{model_name}',
                    line=dict(color=color, width=2)
                ),
                row=1, col=1
            )
        
        # График 2: Ошибки
        for i, (model_name, results) in enumerate(models_results.items()):
            y_true = results['y_true']
            y_pred = results['y_pred']
            errors = y_true - y_pred
            color = colors[i % len(colors)]
            
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=errors,
                    name=f'{model_name} ошибки',
                    line=dict(color=color, width=1)
                ),
                row=1, col=2
            )
        
        # График 3: Метрики
        model_names = list(models_results.keys())
        metrics_data = {}
        
        for model_name, results in models_results.items():
            metrics = self.calculate_prediction_metrics(
                results['y_true'], 
                results['y_pred'], 
                model_name
            )
            metrics_data[model_name] = metrics
        
        # Подготовить данные для графика метрик
        metric_names = ['MAE', 'RMSE', 'MAPE', 'R²', 'Направленная точность']
        metric_keys = ['mae', 'rmse', 'mape', 'r2', 'directional_accuracy']
        
        for i, (metric_name, metric_key) in enumerate(zip(metric_names, metric_keys)):
            values = [metrics_data[model][metric_key] for model in model_names]
            
            # Нормализация для отображения (кроме R² и направленной точности)
            if metric_key not in ['r2', 'directional_accuracy']:
                max_val = max(values)
                values = [v / max_val for v in values]
            
            fig.add_trace(
                go.Bar(
                    x=model_names,
                    y=values,
                    name=metric_name,
                    marker_color=colors[i % len(colors)]
                ),
                row=2, col=1
            )
        
        # График 4: Корреляционная матрица
        predictions_matrix = []
        for model_name, results in models_results.items():
            predictions_matrix.append(results['y_pred'])
        
        predictions_matrix = np.array(predictions_matrix)
        correlation_matrix = np.corrcoef(predictions_matrix)
        
        fig.add_trace(
            go.Heatmap(
                z=correlation_matrix,
                x=model_names,
                y=model_names,
                colorscale='RdBu',
                zmid=0,
                name='Корреляция'
            ),
            row=2, col=2
        )
        
        # Настройка макета
        fig.update_layout(
            title='Сравнение качества моделей',
            height=800,
            showlegend=True,
            template='plotly_white'
        )
        
        if save_path:
            fig.write_html(save_path)
            logger.info(f"График сравнения сохранен: {save_path}")
        
        return fig
    
    def create_model_ranking(self, models_results: Dict[str, Dict]) -> pd.DataFrame:
        """Создать рейтинг моделей"""
        
        rankings = []
        
        for model_name, results in models_results.items():
            metrics = self.calculate_prediction_metrics(
                results['y_true'], 
                results['y_pred'], 
                model_name
            )
            
            # Рассчитать общий балл (чем меньше ошибки, тем лучше)
            # Нормализовать метрики и взвесить их
            score = (
                (1 - metrics['mae'] / np.mean(results['y_true'])) * 0.3 +
                (1 - metrics['rmse'] / np.mean(results['y_true'])) * 0.3 +
                (1 - metrics['mape'] / 100) * 0.2 +
                metrics['r2'] * 0.1 +
                metrics['directional_accuracy'] / 100 * 0.1
            )
            
            rankings.append({
                'Модель': model_name,
                'MAE': metrics['mae'],
                'RMSE': metrics['rmse'],
                'MAPE': f"{metrics['mape']:.2f}%",
                'R²': metrics['r2'],
                'Направленная точность': f"{metrics['directional_accuracy']:.2f}%",
                'Корреляция': metrics['correlation'],
                'Общий балл': score
            })
        
        df = pd.DataFrame(rankings)
        df = df.sort_values('Общий балл', ascending=False)
        df['Ранг'] = range(1, len(df) + 1)
        
        return df
    
    def save_evaluation_report(
        self,
        models_results: Dict[str, Dict],
        output_dir: str = "evaluation_reports"
    ) -> str:
        """Сохранить отчет об оценке моделей"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Создать рейтинг
        ranking_df = self.create_model_ranking(models_results)
        
        # Сохранить рейтинг в CSV
        ranking_path = f"{output_dir}/model_ranking_{timestamp}.csv"
        ranking_df.to_csv(ranking_path, index=False, encoding='utf-8')
        
        # Создать график сравнения
        comparison_chart = self.compare_models(models_results)
        chart_path = f"{output_dir}/model_comparison_{timestamp}.html"
        comparison_chart.write_html(chart_path)
        
        # Создать детальные графики для каждой модели
        for model_name, results in models_results.items():
            detail_chart = self.create_prediction_analysis_chart(
                results['y_true'],
                results['y_pred'],
                model_name=model_name
            )
            detail_path = f"{output_dir}/{model_name}_analysis_{timestamp}.html"
            detail_chart.write_html(detail_path)
        
        # Создать текстовый отчет
        report_path = f"{output_dir}/evaluation_report_{timestamp}.txt"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("ОТЧЕТ ОБ ОЦЕНКЕ КАЧЕСТВА МОДЕЛЕЙ\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Дата создания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Количество моделей: {len(models_results)}\n\n")
            
            f.write("РЕЙТИНГ МОДЕЛЕЙ:\n")
            f.write("-" * 30 + "\n")
            f.write(ranking_df.to_string(index=False))
            f.write("\n\n")
            
            f.write("ДЕТАЛЬНЫЕ МЕТРИКИ:\n")
            f.write("-" * 30 + "\n")
            for model_name, results in models_results.items():
                metrics = self.calculate_prediction_metrics(
                    results['y_true'], 
                    results['y_pred'], 
                    model_name
                )
                f.write(f"\n{model_name}:\n")
                for metric, value in metrics.items():
                    f.write(f"  {metric}: {value:.4f}\n")
        
        logger.info(f"Отчет об оценке сохранен в {output_dir}")
        logger.info(f"Рейтинг: {ranking_path}")
        logger.info(f"Сравнение: {chart_path}")
        logger.info(f"Детальный отчет: {report_path}")
        
        return output_dir


# Глобальный экземпляр оценщика
model_evaluator = ModelEvaluator()