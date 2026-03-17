# Minimal Local RAG Server

Небольшой учебный Python-проект локального RAG-сервера без LangChain и тяжелой orchestration-логики. Проект показывает прозрачный pipeline: загрузка документов, chunking, embeddings через Ollama, построение FAISS-индекса, metadata и сравнение двух стратегий chunking.

## Что покрывает проект

- Загрузка документов из `documents/`
- Поддержка `.txt`, `.md`, `.py`, `.swift`, `.json`, `.yaml`, `.yml`
- Две стратегии chunking:
  - `fixed`: фиксированный размер чанка с overlap
  - `structured`: markdown по заголовкам, обычные файлы по секциям/частям
- Embeddings через Ollama HTTP API
- Векторный индекс на FAISS
- Metadata для каждого chunk:
  - `source`
  - `title`
  - `section`
  - `chunk_id`
  - `strategy`
- HTTP API на FastAPI:
  - `GET /health`
  - `POST /build-index`
  - `GET /compare`
  - `POST /search`

## Структура проекта

```text
rag/
  app/
    __init__.py
    main.py
    config.py
    models.py
    loaders.py
    chunking.py
    embeddings.py
    index_store.py
    search.py
    comparison.py
  documents/
    .gitkeep
  index/
    .gitkeep
  scripts/
    sample_data.py
  requirements.txt
  README.md
```

## Требования

- Python 3.10+ 
- Локально установленный [Ollama](https://ollama.com/)

## Установка зависимостей

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Запуск через uv

Если вы используете `uv`, можно поднять окружение так:

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Или без активации окружения:

```bash
uv venv
uv pip install -r requirements.txt
uv run python scripts/sample_data.py
uv run uvicorn app.main:app --reload --port 8001
```

## Установка и запуск Ollama

1. Установите Ollama с официального сайта: [https://ollama.com/download](https://ollama.com/download)
2. Запустите Ollama локально
3. Скачайте embedding-модель:

```bash
ollama pull nomic-embed-text
```

По умолчанию проект ожидает Ollama на `http://localhost:11434`.

## Подготовка документов

Быстрый способ заполнить `documents/` тестовыми файлами:

```bash
python scripts/sample_data.py
```

Для учебного задания этого достаточно только для smoke test. Для реального выполнения задания положите в `documents/` свой набор текстов минимум на 20-30 страниц или эквивалентный объем кода.

## Запуск сервера

```bash
uvicorn app.main:app --reload --port 8001
```

После запуска сервер будет доступен на [http://localhost:8001](http://localhost:8001).

## API примеры

### Проверка состояния

```bash
curl http://localhost:8001/health
```

### Сравнение стратегий chunking

```bash
curl http://localhost:8001/compare
```

Пример ответа:

```json
{
  "fixed": {
    "docs_count": 5,
    "chunks_count": 7,
    "avg_chunk_chars": 512.0,
    "min_chunk_chars": 141,
    "max_chunk_chars": 800,
    "avg_chunk_words": 78.2
  },
  "structured": {
    "docs_count": 5,
    "chunks_count": 6,
    "avg_chunk_chars": 430.5,
    "min_chunk_chars": 120,
    "max_chunk_chars": 760,
    "avg_chunk_words": 67.4
  }
}
```

### Построение индекса

Для fixed-size:

```bash
curl -X POST http://localhost:8001/build-index \
  -H "Content-Type: application/json" \
  -d '{"strategy":"fixed"}'
```

Для structured:

```bash
curl -X POST http://localhost:8001/build-index \
  -H "Content-Type: application/json" \
  -d '{"strategy":"structured"}'
```

После этого в папке `index/` появятся:

- `fixed.faiss` или `structured.faiss`
- `fixed_metadata.json` или `structured_metadata.json`

Важно: порядок записей в `metadata.json` соответствует порядку векторов в FAISS-индексе.

### Поиск

По текущему сохраненному индексу:

```bash
curl -X POST http://localhost:8001/search \
  -H "Content-Type: application/json" \
  -d '{"query":"how does vector search work?","top_k":5}'
```

По конкретной стратегии:

```bash
curl -X POST http://localhost:8001/search \
  -H "Content-Type: application/json" \
  -d '{"query":"what is structured chunking?","top_k":5,"strategy":"structured"}'
```

## Как работают стратегии chunking

### 1. Fixed-size chunking

- Делит текст на куски фиксированного размера
- Использует overlap для сохранения контекста между соседними chunk
- По умолчанию:
  - `chunk_size = 800`
  - `overlap = 120`

### 2. Structured chunking

- Для markdown делит документ по заголовкам `#`, `##`, `###`
- Для остальных файлов использует файл целиком как section
- Если section слишком длинная, дополнительно разбивает ее на fixed-size subchunks

## Соответствие заданию

- Индексация документов: реализована в `POST /build-index`
- Embeddings: через Ollama HTTP API в `app/embeddings.py`
- Metadata: типизирована и хранится вместе с текстом chunk в JSON
- FAISS: используется `IndexFlatIP` с L2 normalization для cosine similarity
- Сравнение 2 стратегий: доступно через `GET /compare`

## Ограничения текущего baseline

- PDF пока не поддерживается, чтобы не усложнять проект
- Нет reranking и оценки качества retrieval
- Нет инкрементального обновления индекса
- Конфигурация задается в `app/config.py`, без `.env`

## Что можно улучшить потом

- Добавить optional PDF loader
- Добавить CLI-команду для индексации без API
- Добавить простые тесты
- Добавить benchmark на ручном наборе вопросов
- Добавить выбор embedding-модели через конфиг
