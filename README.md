# Поиск по базе знаний

[Презентация проекта](https://docs.google.com/presentation/d/1SXrIdbBTjkEZEy5Zt6w-w1wO81BzZq9gW486RVR5d_s/edit)

RAG-сервис для поиска по DOCX и ответов с проверяемыми цитатами. Использует TF-IDF, BGE-M3 и Qwen3. Поддерживает русскую Википедию, короткий и подробный ответы, скачивание исходных документов и отказ при недостатке данных.

При сбое BGE-M3 сохраняется результат TF-IDF. При недоступности Википедии продолжается локальный поиск.

## Запуск

Проверено на Windows с Python 3.14 и Ollama. Для локальной Qwen3 рекомендуются 16 ГБ ОЗУ и GPU с 8 ГБ свободной видеопамяти. Для работы без GPU доступен CPU-режим ниже.

Установите и запустите [Ollama](https://ollama.com/), затем выполните в PowerShell из папки проекта:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
ollama pull qwen3:8b
.\.venv\Scripts\python.exe setup_bge.py
```

Разместите DOCX в папке документов и настройте `.env`:

```dotenv
DATA_DIR=./Dataset_A/documents
INDEX_DIR=./index/A
PORT=8000
LLM_BACKEND=openai
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=qwen3:8b
LLM_REASONING_EFFORT=none
EMBEDDINGS_ENABLED=true
EXTERNAL_ENABLED=true
EXTERNAL_BASE_URL=https://ru.wikipedia.org/w/api.php
EXTERNAL_TIMEOUT_SEC=5
WIKIMEDIA_CONTACT=https://github.com/your-profile
```

В `WIKIMEDIA_CONTACT` укажите свой публичный профиль или email. Локальные документы, веса моделей и `.env` в репозиторий не включены.

Запустите сервер:

```powershell
.\.venv\Scripts\python.exe app.py
```

В другом терминале создайте индекс:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/index
```

Откройте [интерфейс](http://127.0.0.1:8000/) или [Swagger](http://127.0.0.1:8000/docs). Для нового корпуса измените `DATA_DIR` и `INDEX_DIR`, перезапустите сервис и повторите индексацию.

## API

| Запрос | Назначение |
|---|---|
| `GET /health` | Готовность индекса и состояние моделей |
| `POST /index` | Индексация DOCX из `DATA_DIR` или переданного `data_dir` |
| `POST /ask` | Ответ, цитаты и найденные документы |

Пример запроса к `/ask`:

```json
{"question":"Какие условия указаны в регламенте?","mode":"local_only","top_k":5}
```

Режим `local_plus_external` разрешает поиск публичной темы в Википедии. Содержимое локальных документов во внешний источник не передаётся. При нехватке подтверждений возвращается `insufficient_evidence`, при техническом сбое основного генератора — `error`.

## CPU-режим

Для Qwen2.5-0.5B без Ollama установите дополнительные зависимости и загрузите веса:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe setup_cpu.py --models-dir ./models/hf
```

В `.env` задайте `LLM_BACKEND=cpu_selector`, `MODELS_DIR=./models/hf` и `EMBEDDINGS_ENABLED=false`. Затем запустите `app.py` и выполните `POST /index`. Рекомендуется от 8 ГБ ОЗУ и 4 ГБ свободного диска. Ревизии моделей указаны в [конфигурации](configs/model_revisions.json).

## Проверка

```powershell
.\.venv\Scripts\python.exe -m unittest discover
```

Для оценки на Dataset A запустите сервис и выполните `POST /index` с документами этого набора. Распакуйте `eval_questions_A.jsonl` из архива `1-Вопросы-.zip` из материалов задания. Положите файл в корень проекта или укажите путь к нему первым аргументом команды.

```powershell
.\.venv\Scripts\python.exe evaluate.py .\eval_questions_A.jsonl --strategy both --output evaluation/A
```

Если сервер запущен на другом порту, добавьте `--url` с адресом сервера, например `--url http://127.0.0.1:8014`.

Для демонстрации на подготовленном Dataset C доступен `start_demo.cmd`.

[Результаты проверки](reports/three_versions.md) · [Сценарий демонстрации](reports/demo.md)
