# Car Damage Detection Dataset

Проект по созданию унифицированного датасета для детекции повреждений автомобилей с аугментацией, учитывающей bounding boxes.

## 📊 Исследованные датасеты

| Датасет | Изображений | Аннотаций | Классы | Использование |
|---------|-------------|-----------|--------|---------------|
| **CarDD** | 4,000 | 9,000+ | 6 типов повреждений | ✅ Основной |
| **Humans-in-the-Loop** | 814 | 9,084 | 8 типов повреждений | ✅ Дополнительный |
| **COCO Kaggle** | 80 | 140 | damage | ❌ Слишком маленький |
| **Roboflow** | ~1,500 | - | minor/moderate/severe | 🔄 Для классификации серьёзности |
| **Binary Detection** | 2,300 | - | damage/whole | 🔄 Для настройки порогов |

## 🏗️ Структура проекта

```
CarDatasetCreation/
├── car_damage_dataset.py     # Финальный модуль с классами датасетов
├── download_datasets.ipynb   # Jupyter notebook с EDA и разработкой
├── requirements.txt          # Зависимости
├── CarDD_release/            # CarDD датасет (скачивается автоматически)
└── car-parts-and-car-damages/# Kaggle датасет (скачивается автоматически)
```

## 📈 Результаты анализа

### Распределение классов в объединённом датасете

| Класс | Количество аннотаций |
|-------|---------------------|
| scratch | 6,837 |
| dent | 4,207 |
| car part damage | 3,765 |
| crack | 974 |
| lamp broken | 704 |
| glass shatter | 681 |
| tire flat | 319 |

**Итого:** 4,814 изображений, 17,487 аннотаций

### Статистика bounding boxes

- **Средняя площадь bbox:** ~116,535 px²
- **Средние размеры:** 340×250 px
- **Соотношение сторон:** ~1.7 (ширина/высота)
- **Проблема:** много мелких bbox (царапины), 10-й перцентиль площади ~80 px²

### Маски (CarDD SOD)

- **Покрытие маски:** среднее 25.4% изображения
- **Размер масок:** ~979×705 px

## 🔄 Объединение классов

Классы из разных датасетов были сопоставлены в единую таксономию:

| Финальный класс | CarDD | Humans-in-the-Loop |
|-----------------|-------|-------------------|
| **dent** | dent | Dent |
| **scratch** | scratch | Scratch |
| **crack** | crack | Cracked |
| **glass shatter** | glass shatter | - |
| **lamp broken** | lamp broken | - |
| **tire flat** | tire flat | - |
| **car part damage** | - | Broken part, Paint chip, Missing part, Corrosion |

> **Примечание:** класс "Flaking" из Humans-in-the-Loop был исключён из-за низкого качества аннотаций.

## 🎨 Стратегия аугментации

Реализована bbox-aware аугментация с учётом проблемы мелких объектов:

### Глобальные аугментации
- Горизонтальное отражение (p=0.5)
- Сдвиг/масштаб/поворот (shift=0.15, scale=0.20, rotate=15°)
- Color jitter (p=0.4)
- Gaussian blur (p=0.2)
- Яркость/контраст (p=0.4)
- Random gamma (p=0.3)

### Специальная обработка мелких bbox
С вероятностью 30% применяется `RandomSizedBBoxSafeCrop` — вырезание области с гарантией сохранения хотя бы одного bbox.

### Фильтрация bbox после аугментации
- Минимальная площадь: 80 px²
- Минимальная видимость: 40%

## ⚖️ Балансировка классов

Используется `WeightedRandomSampler` с весами изображений:

```
weight(image) = Σ (1 / freq(class)) для каждого bbox
```

Веса ограничены диапазоном [1, 10] для предотвращения чрезмерного влияния редких классов.

## 🚀 Быстрый старт

### Установка зависимостей

```bash
pip install torch torchvision albumentations pillow kagglehub gdown numpy matplotlib tqdm
```

### Использование

```python
from car_damage_dataset import (
    UnifiedCarDamageDataset,
    create_data_splits,
    create_bbox_validator
)

# Создание датасета
dataset = UnifiedCarDamageDataset(
    cardd_root="CarDD_release",
    human_root="car-parts-and-car-damages",
    human_subset="Car damages dataset",
    seed=42,
    filter_fn=create_bbox_validator(min_width=1, min_height=1, min_area=1)
)

# Создание train/val/test splits с аугментацией
splits = create_data_splits(
    dataset,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=42,
    batch_size=16,
    num_workers=4,
    picture_size=224,
)

train_loader = splits["train_loader"]
val_loader = splits["val_loader"]
test_loader = splits["test_loader"]
```

### Автоматическое скачивание датасетов

При запуске `car_damage_dataset.py` как скрипта, датасеты скачиваются автоматически:

```bash
python car_damage_dataset.py
```

## 📦 Основные классы

| Класс | Описание |
|-------|----------|
| `CarDDDataset` | Загрузчик CarDD (COCO + SOD маски) |
| `HumansInTheLoopKaggleDataset` | Загрузчик Kaggle датасета |
| `UnifiedCarDamageDataset` | Объединённый датасет (torch.Dataset) |
| `CarDamageAugmentor` | Bbox-aware аугментация |
| `TrainUnifiedDataset` | Обёртка для обучения с аугментацией |
| `EvalUnifiedDataset` | Обёртка для валидации/теста |

## 📐 Финальные размеры splits

| Split | Изображений |
|-------|-------------|
| Train | 3,851 (80%) |
| Val | 481 (10%) |
| Test | 482 (10%) |

## 🔗 Источники данных

- **CarDD:** [CarDD Dataset](https://cardd-ustc.github.io/) — [Paper](https://www.researchgate.net/publication/369458280_CarDD_A_New_Dataset_for_Vision-Based_Car_Damage_Detection)
- **Humans-in-the-Loop:** [Kaggle](https://www.kaggle.com/datasets/humansintheloop/car-parts-and-car-damages)

## 📝 Лицензия

Датасеты используются в соответствии с их оригинальными лицензиями. Код проекта — MIT.

