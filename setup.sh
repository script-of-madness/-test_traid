#!/bin/bash

echo "🚀 Установка торговой системы с нейронными сетями"
echo "================================================"
echo ""

# Проверка Python
echo "📦 Проверка Python..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 не найден. Установите Python 3.9+"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
echo "✅ Python $PYTHON_VERSION найден"
echo ""

# Создание виртуального окружения
echo "🔧 Создание виртуального окружения..."
python3 -m venv venv
echo "✅ Виртуальное окружение создано"
echo ""

# Активация виртуального окружения
echo "🔌 Активация виртуального окружения..."
source venv/bin/activate
echo "✅ Виртуальное окружение активировано"
echo ""

# Обновление pip
echo "⬆️  Обновление pip..."
pip install --upgrade pip
echo "✅ pip обновлен"
echo ""

# Установка зависимостей
echo "📚 Установка зависимостей..."
pip install -r requirements.txt
echo "✅ Зависимости установлены"
echo ""

# Создание директорий
echo "📁 Создание директорий..."
mkdir -p models logs data
echo "✅ Директории созданы"
echo ""

# Создание .env файла
if [ ! -f .env ]; then
    echo "⚙️  Создание .env файла..."
    cp .env.example .env
    echo "✅ .env файл создан"
    echo ""
    echo "⚠️  ВАЖНО: Отредактируйте .env файл и добавьте ваш API токен!"
    echo "   nano .env"
    echo ""
else
    echo "✅ .env файл уже существует"
    echo ""
fi

echo "================================================"
echo "✅ Установка завершена!"
echo ""
echo "📝 Следующие шаги:"
echo "1. Отредактируйте .env файл и добавьте API токен"
echo "2. Обучите модели: python train_models.py"
echo "3. Запустите систему: python main.py"
echo ""
echo "📖 Документация: README.md"
echo "📖 Руководство: GUIDE.md"
echo ""
echo "Удачи в торговле! 🚀"
