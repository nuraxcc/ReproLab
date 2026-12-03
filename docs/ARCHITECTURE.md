# ReproLab — Architecture & Plan (v0.1, согласованный план)

> Autonomous ML Research Reproduction: статья + репозиторий → среда → запуск → сравнение с заявленными результатами → отчёт о воспроизводимости.

> [!NOTE]
> Это исходный план (ноябрь 2026). Реализация 0.1.0 отличается от него в следующем:
>
> | План | Реализация 0.1.0 |
> |---|---|
> | Paper Parser: PDF, PyMuPDF, LLM | claims из JSON-файла пользователя или списка бенчмарка, название — из arXiv; извлечение из LaTeX — только в опциональном LLM-слое ([LLM.md](LLM.md)) |
> | Env Builder чинит ошибки через LLM | ремонт детерминированными правилами; LLM-фиксер — опциональная последняя попытка |
> | Трекинг W&B / MLflow | нет: метрики берутся из stdout, события — в `trace.jsonl` |
> | UI на FastAPI | `reprolab serve` на стандартной библиотеке (`http.server`) + статическое демо на GitHub Pages |
> | пакет `tracing/`, папки `experiments/`, `reports/` | модуль `tracing.py`; результаты бенчмарка — в `results/`, отчёты прогонов — в `runs/<run_id>/` |
> | ReproLab-Mini на 15–20 репозиториев | пилот на 5 (`benchmarks/reprolab-mini.yaml`), основная выборка M4 — 30 (`benchmarks/reprolab-30.yaml`, ещё не запускалась) |
> | Baseline — тот же LLM с промптом «следуй README» | baseline — режим `--mode naive`: установка строго по README, без ремонта и без LLM |
>
> Актуальное устройство кода — в [README](../README.md), [SECURITY.md](SECURITY.md) и [CONTRACT-v2.md](CONTRACT-v2.md).

## 1. Исследовательский вопрос

**RQ1.** Повышает ли система специализированных агентов долю ML-репозиториев, дошедших до каждого уровня «пирамиды воспроизводимости», по сравнению с baseline-агентом, который просто следует README?

**RQ2.** Насколько точно система находит *расхождения* между заявлениями статьи (claims) и полученными числами — и умеет ли честно отличить «не воспроизводится» от «не хватило бюджета»?

**RQ3 (опционально).** Насколько можно доверять уменьшенному по бюджету запуску (scaled-down schedule) как прокси полного воспроизведения?

### Метрика: Reproducibility Pyramid (L0–L5)

| Уровень | Проверка | Как проверяем |
|---|---|---|
| L0 | Репозиторий получен и проанализирован | clone + найден entrypoint |
| L1 | Зависимости разрешены | `uv pip install` без ошибок |
| L2 | Импорты работают | `python -c "import <pkg>"` для всех модулей entrypoint |
| L3 | Entrypoint стартует | smoke-run 1–2 шага, exit code 0 |
| L4 | Эксперимент завершается | полный или scaled прогон, метрики записаны |
| L5 | Метрики в допуске | |Δ| ≤ tolerance для каждого claim |

**Reproducibility Score** = 0.25·env + 0.25·exec + 0.5·claims (веса — гиперпараметр, фиксируем в ADR).
claims = среднее по claim: pass = 1, partial (не хватило бюджета) = 0.5, fail = 0.

## 2. Позиционирование (что уже есть)

| Работа | Что делает | Наше отличие |
|---|---|---|
| ResearchEnvBench (IJCAI-26) | только сборка среды для research-кода, 44 репо, пирамида runtime-проверок | мы идём дальше среды: запуск + сравнение с claims из статьи |
| CORE-Bench (2024) | воспроизвести результаты по коду репо, 270 задач | у нас явное извлечение claims из статьи и отчёт о расхождениях |
| PaperBench (OpenAI, 2025) | реплицировать статью **с нуля** | мы не пишем код с нуля, а запускаем авторский — дешевле, практичнее |
| EnvBench (2025) | сборка окружений, статическая проверка | у нас runtime-проверки |

**Ниша:** claim-level discrepancy report + бюджетно-осознанное воспроизведение + открытый, дешёвый пайплайн, который реально запускается на одной GPU.

## 3. Архитектура

```
                    ┌──────────────────────────────┐
                    │  Orchestrator (state machine)│  ← RunState (Pydantic), retries, budget
                    └──────────────┬───────────────┘
   ┌───────────┬──────────────┬────┴─────────┬──────────────┬───────────────┐
   ▼           ▼              ▼              ▼              ▼               ▼
Paper      Repository     Environment    Experiment     Results        Reproducibility
Parser  →  Analyzer    →  Builder     →  Runner      →  Validator   →  Scorer
(claims)   (entrypoint,   (Docker+uv,    (sandbox,      (claim ↔       (pyramid,
           deps, configs) retry loop)    budget scale)  metric diff)   score, report)
                                    │
                        Sandbox: Docker container, no network after install,
                        лимиты CPU/GPU/RAM/время
```

### Агенты: вход → выход

| Агент | Вход | Выход (Pydantic-схема) | Инструменты |
|---|---|---|---|
| Paper Parser | arXiv id / PDF | `PaperSpec`: claims[], datasets, hyperparams, metrics, tables | arXiv LaTeX source (точнее PDF), PyMuPDF fallback, LLM extraction |
| Repo Analyzer | git URL | `RepoSpec`: entrypoints, framework, deps, configs, data loaders, claim→command mapping | git, AST/tree-sitter, чтение README/requirements/setup |
| Env Builder | RepoSpec | `EnvSpec`: Dockerfile, lockfile, attempts[] | Docker, uv, pip, LLM для починки ошибок (не меняя исходники авторов) |
| Experiment Runner | EnvSpec + mapping | `RunResult`: logs, metrics, exit codes, compute used | docker exec, парсинг логов, MLflow/W&B |
| Results Validator | PaperSpec + RunResult | `ClaimCheck[]`: paper, reproduced, Δ, tolerance, status, причина | детерминированное сравнение + LLM для объяснения |
| Reproducibility Scorer | всё выше | `ReproReport` (JSON + Markdown + HTML) | без LLM — чистая формула |

### Принципы
1. **Каждый агент — функция `State → State` с типизированным выходом.** Можно тестировать по отдельности и подменять LLM моками.
2. **LLM решает, код проверяет.** Числа сравнивает код, не модель. Модель только извлекает и объясняет.
3. **Исходники авторов не трогаем** (как в ResearchEnvBench) — только вспомогательные файлы. Иначе «воспроизвели» станет нечестным.
4. **Бюджет явный.** Если запуск урезан — claim получает `partial`, а не `fail`.
5. **Всё логируется** в trace (JSONL) → его же проигрывает демо-UI.

## 4. Стек

| Слой | Выбор | Почему |
|---|---|---|
| Язык | Python 3.12+ | экосистема ML |
| LLM | Claude API (Anthropic SDK), tool use | агентные задачи, длинный контекст статей |
| Оркестрация | свой лёгкий state machine (LangGraph — как опция) | меньше магии, проще объяснять на собеседовании |
| Схемы | Pydantic v2 | валидация выходов агентов |
| Песочница | Docker (+ NVIDIA Container Toolkit для GPU) | изоляция чужого кода — обязательно |
| Пакеты | uv | быстрый resolve, удобно для retry-циклов |
| Трекинг | W&B или MLflow | красивые графики для демо, как на скрине |
| CLI | Typer | `reprolab run --arxiv 1512.03385 --repo ...` |
| UI демо | FastAPI + статический фронт (как `demo/index.html`) | проигрывает trace реального прогона |
| Тесты | pytest, ruff, mypy | CI на GitHub Actions |

## 5. Структура репозитория

```
ReproLab/
├── src/reprolab/
│   ├── cli.py                 # Typer CLI
│   ├── orchestrator.py        # state machine, retries, budget
│   ├── state.py               # RunState
│   ├── schemas/               # PaperSpec, RepoSpec, EnvSpec, RunResult, ClaimCheck, ReproReport
│   ├── agents/                # 5 агентов
│   ├── scoring/               # пирамида + формула score
│   ├── sandbox/               # Docker-обёртка
│   ├── llm/                   # клиент, промпты, кэш ответов
│   └── tracing/               # JSONL trace для UI
├── benchmarks/
│   └── reprolab-mini.yaml     # 15–20 репозиториев + claims
├── experiments/               # baseline vs agents, ноутбуки анализа
├── reports/                   # сгенерированные отчёты
├── demo/                      # веб-демо (визуализация агентов)
├── tests/
└── docs/                      # архитектура, ADR, paper draft
```

## 6. Датасет для эксперимента — ReproLab-Mini

- 15–20 репозиториев, которые реально запускаются на одной GPU / CPU за ≤ 2 GPU-часа (CIFAR-10, MNIST, small GLUE, tabular).
- Часть пересекается с ResearchEnvBench / CORE-Bench → можно сравниться с опубликованными цифрами.
- Для каждого: вручную размеченные claims (ground truth) — это и есть ценный вклад.
- Baseline: тот же LLM, один агент, промпт «следуй README». Сравнение по уровням пирамиды.

## 7. Роадмап

| Этап | Срок | Результат | Демо-материал |
|---|---|---|---|
| M0 Foundation | 1 нед | скелет, схемы, CLI, trace, визуализация | этот макет |
| M1 Env | 2 нед | Repo Analyzer + Env Builder в Docker, 5 репо до L2 | гифка «retry чинит зависимости» |
| M2 Paper | 1–2 нед | Paper Parser, claims из LaTeX | скрин извлечённых claims |
| M3 End-to-end | 2 нед | Runner + Validator + Scorer, 1 статья до L5 | **главное видео** |
| M4 Experiment | 2 нед | ReproLab-Mini, baseline vs agents, таблица результатов | график пирамиды |
| M5 Publish | 1–2 нед | веб-UI на реальном trace, README, блог, workshop/arXiv draft | LinkedIn пост + видео 60–90 с |

## 8. Показ (LinkedIn / GitHub)

- **Видео 60–90 с:** вставляем arXiv id → агенты загораются по очереди → Env Builder падает и сам чинится → кривая обучения рядом с пунктиром из статьи → таблица расхождений → score. Запись: OBS, 1080p, UI проигрывает *реальный* trace.
- **GitHub:** README с гифкой сверху, бейджи CI, `quickstart` в 3 команды, таблица результатов ReproLab-Mini.
- **Пост:** проблема (кризис воспроизводимости) → одно число из эксперимента → видео → ссылка.

## 9. Риски

| Риск | Митигация |
|---|---|
| Сильная конкуренция (PaperBench, CORE-Bench) | узкая ниша: claim-level отчёт + бюджет; честное сравнение с ними |
| Нет мощной GPU | бюджетный scaled-run + облако по часам только для финальных прогонов |
| Стоимость LLM | кэш ответов, дешёвая модель для рутинных шагов |
| Чужой код опасен | только Docker, без сети после установки, без секретов в контейнере |
| Датасеты скачиваются долго / недоступны | выбирать репо с публичными небольшими датасетами |
