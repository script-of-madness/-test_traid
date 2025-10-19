# 🔌 Настройка реального API Tinkoff Investments

## Получение токена

### 1. Регистрация в Tinkoff Investments

1. Зарегистрируйтесь на [Tinkoff Investments](https://www.tinkoff.ru/invest/)
2. Откройте [Личный кабинет](https://www.tinkoff.ru/invest/settings/)

### 2. Получение токена

#### Для Sandbox (тестовый режим):
1. Откройте [API настройки](https://www.tinkoff.ru/invest/settings/api/)
2. Нажмите "Создать токен"
3. Выберите "Sandbox токен"
4. Скопируйте токен

#### Для Production (реальный режим):
1. Откройте [API настройки](https://www.tinkoff.ru/invest/settings/api/)
2. Нажмите "Создать токен"
3. Выберите "Production токен"
4. **⚠️ ВНИМАНИЕ:** Production токен работает с реальными деньгами!
5. Скопируйте токен

### 3. Настройка .env файла

Откройте файл `.env` и добавьте токены:

```env
# Sandbox токен (для тестирования)
TINKOFF_SANDBOX_TOKEN=your_sandbox_token_here

# Production токен (для реальной торговли)
TINKOFF_TOKEN=your_production_token_here

# Режим работы
MODE=sandbox  # или production
```

## Переключение между режимами

### Sandbox режим (рекомендуется для начала)

```env
MODE=sandbox
```

**Преимущества:**
- Виртуальные деньги
- Реальные цены
- Без риска потери денег
- Идеально для тестирования

### Production режим (только для опытных!)

```env
MODE=production
```

**⚠️ КРИТИЧЕСКИ ВАЖНО:**
- Работа с реальными деньгами
- Все сделки реальные
- Риск потери капитала
- Требуется тщательное тестирование

## Проверка подключения

### Тест 1: Проверка счетов

```bash
python -c "
import asyncio
from api_client import api_client

async def test():
    accounts = await api_client.get_accounts()
    print(f'Найдено счетов: {len(accounts)}')
    for acc in accounts:
        print(f'  - {acc[\"name\"]}: {acc[\"id\"]}')

asyncio.run(test())
"
```

### Тест 2: Проверка портфеля

```bash
python -c "
import asyncio
from api_client import api_client

async def test():
    accounts = await api_client.get_accounts()
    if accounts:
        portfolio = await api_client.get_portfolio(accounts[0]['id'])
        print(f'Баланс: {portfolio[\"total_amount_currencies\"]:.2f} ₽')
        print(f'Позиций: {len(portfolio[\"positions\"])}')

asyncio.run(test())
"
```

### Тест 3: Получение данных

```bash
python -c "
import asyncio
from api_client import api_client
from datetime import datetime, timedelta

async def test():
    figi = 'BBG004730N88'  # SBER
    from_date = datetime.now() - timedelta(days=7)
    to_date = datetime.now()
    
    candles = await api_client.get_candles(figi, from_date, to_date)
    print(f'Получено свечей: {len(candles)}')
    if candles:
        print(f'Последняя цена: {candles[-1][\"close\"]:.2f} ₽')

asyncio.run(test())
"
```

## Решение проблем

### Ошибка: "Invalid token"

**Причина:** Неверный токен

**Решение:**
1. Проверьте, что токен скопирован полностью
2. Убедитесь, что используете правильный токен (Sandbox/Production)
3. Создайте новый токен в настройках API

### Ошибка: "Permission denied"

**Причина:** Недостаточно прав у токена

**Решение:**
1. Убедитесь, что токен имеет права на торговлю
2. Проверьте настройки токена в личном кабинете
3. Создайте новый токен с полными правами

### Ошибка: "Account not found"

**Причина:** Неверный ID счета

**Решение:**
1. Получите список счетов: `await api_client.get_accounts()`
2. Используйте правильный ID счета
3. Проверьте, что счет активен

### Ошибка: "Insufficient funds"

**Причина:** Недостаточно средств на счете

**Решение:**
1. Проверьте баланс счета
2. Пополните счет (для Sandbox это виртуальные деньги)
3. Уменьшите размер позиций в настройках

## Безопасность

### ⚠️ Важные правила:

1. **НЕ ДЕЛИТЕСЬ токеном** с кем-либо
2. **НЕ ПУБЛИКУЙТЕ** токен в публичных репозиториях
3. **ИСПОЛЬЗУЙТЕ** `.env` файл для хранения токена
4. **ДОБАВЬТЕ** `.env` в `.gitignore`
5. **РЕГУЛЯРНО** проверяйте историю операций

### Хранение токена:

```bash
# ✅ ПРАВИЛЬНО
# В .env файле (не коммитится в git)
TINKOFF_TOKEN=your_token_here

# ❌ НЕПРАВИЛЬНО
# В коде (коммитится в git)
TOKEN = "your_token_here"  # ОПАСНО!
```

## Переключение между Sandbox и Production

### Быстрое переключение:

```bash
# Переключиться на Sandbox
sed -i '' 's/MODE=production/MODE=sandbox/' .env

# Переключиться на Production
sed -i '' 's/MODE=sandbox/MODE=production/' .env
```

### Или вручную:

```bash
nano .env
# Измените MODE=sandbox на MODE=production
```

## Лимиты API

### Sandbox:
- Без ограничений
- Виртуальные деньги
- Идеально для тестирования

### Production:
- **Rate Limit:** ~100 запросов в секунду
- **Максимум свечей:** 10,000 за запрос
- **Лимит операций:** Зависит от тарифа

## Поддержка

### Документация Tinkoff API:
- [Официальная документация](https://tinkoff.github.io/investAPI/)
- [Python SDK](https://pypi.org/project/tinkoff-investments/)
- [Примеры использования](https://github.com/Tinkoff/investAPI-python-sdk)

### Контакты поддержки:
- Email: api@tinkoff.ru
- Telegram: @tinkoff_invest_bot

## Чек-лист перед запуском в Production

- [ ] Система протестирована в Sandbox минимум 1 месяц
- [ ] Все модели обучены и протестированы
- [ ] Бэктест показывает положительные результаты
- [ ] Настроены стоп-лоссы и лимиты
- [ ] Понятны риски торговли
- [ ] Есть план на случай убытков
- [ ] Production токен получен и добавлен в .env
- [ ] MODE установлен в production
- [ ] Проверено подключение к API
- [ ] Начальный капитал определен
- [ ] Лимиты на размер позиций установлены

## ⚠️ ФИНАЛЬНОЕ ПРЕДУПРЕЖДЕНИЕ

**Перед переходом в Production:**

1. **ТЕСТИРУЙТЕ** в Sandbox минимум 1 месяц
2. **НАЧНИТЕ** с минимального капитала
3. **ИСПОЛЬЗУЙТЕ** только средства, потеря которых не критична
4. **СЛЕДИТЕ** за системой постоянно
5. **ПОНИМАЙТЕ** риски торговли

**Торгуйте ответственно!**

---

## Быстрый старт

```bash
# 1. Получите токен (см. выше)
# 2. Добавьте в .env
echo "TINKOFF_SANDBOX_TOKEN=your_token" >> .env
echo "MODE=sandbox" >> .env

# 3. Проверьте подключение
python -c "import asyncio; from api_client import api_client; \
asyncio.run(api_client.get_accounts())"

# 4. Запустите систему
python main.py
```

**Готово! Система подключена к реальному API! 🚀**
