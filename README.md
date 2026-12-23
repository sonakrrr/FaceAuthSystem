# FaceAuthSystem

Локальна система біометричної автентифікації за обличчям на Python. Програма отримує відео зі звичайної вебкамери, будує сітку обличчя, перетворює її на вектор із 20 пропорцій і порівнює з еталоном, збереженим під час реєстрації. Перед порівнянням вона перевіряє, що перед камерою жива людина.

Усі обчислення виконуються на комп'ютері користувача: без хмари, без відеокарти й без збереження фотографій.

## Зміст

1. [Навіщо це](#навіщо-це)
2. [Можливості](#можливості)
3. [Технології](#технології)
4. [Архітектура](#архітектура)
5. [Як працює розпізнавання](#як-працює-розпізнавання)
6. [Перевірка живості](#перевірка-живості)
7. [Дані та безпека](#дані-та-безпека)
8. [Встановлення і запуск](#встановлення-і-запуск)
9. [Як користуватися](#як-користуватися)
10. [Результати тестування](#результати-тестування)
11. [Обмеження](#обмеження)
12. [Розвиток до сервісної архітектури](#розвиток-до-сервісної-архітектури)

## Навіщо це

Паролі забувають, передають іншим і крадуть. Обличчя завжди з людиною, але готові рішення мають свою ціну: Face ID потребує спеціального сенсора глибини, а хмарні сервіси отримують біометричні дані користувача.

Мета проєкту: показати, що базову біометричну автентифікацію можна зробити **на звичайній вебкамері, локально і в реальному часі**, а кожне рішення системи пояснити конкретними числами.

Де це може стати в пригоді: вхід на робочу станцію, доступ до приміщення, облік робочого часу, додатковий фактор до пароля.

## Можливості

- Реєстрація профілю з усередненням 30 кадрів.
- Автентифікація в режимі «один до одного»: користувач вводить ім'я, система перевіряє саме цей профіль.
- Дві перевірки живості: аналіз текстури й кольору та послідовність дій.
- Зміна порогів чутливості повзунками без перезапуску.
- Журнал спроб входу в локальній базі.

## Технології

| Технологія | Роль у проєкті | Чому саме вона |
|---|---|---|
| Python | основна мова | одна екосистема для комп'ютерного зору, математики та інтерфейсу |
| MediaPipe Face Landmarker | ключові точки обличчя | готова модель (близько 4 МБ), працює на процесорі |
| OpenCV | камера, обробка кадру | стандарт для роботи з відео |
| NumPy | вектори та метрики | порівняння займає менше 1 мс |
| PySide6 (Qt) | інтерфейс і потоки | сигнали та слоти для обміну між потоками |
| SQLite | профілі та журнал | один файл, не потрібен окремий сервер |

## Архітектура

Застосунок є модульним монолітом із трьох пакетів. Кожен відповідає за своє:

- `gui` показує інтерфейс і керує процесом;
- `core` містить алгоритми й нічого не знає про інтерфейс та базу даних;
- `database` зберігає профілі та журнал.

### Структурна схема

```mermaid
flowchart TB
    main["main.py"] --> MW

    subgraph GUI["gui: представлення та оркестрація"]
        MW["MainWindow<br/>вікно, кнопки, повзунки"]
        VT["VideoThread<br/>цикл обробки відео"]
        MW -- "команди" --> VT
        VT -. "сигнали Qt" .-> MW
    end

    subgraph CORE["core: обчислювальне ядро"]
        FM["FaceMeshExtractor"]
        IP["ImagePreprocessor"]
        AA["AnthropometryAnalyzer"]
        TL["TextureLivenessDetector"]
        LD["LivenessDetector"]
        BM["BiometricMatcher"]
        SM["SecurityManager"]
        FM ~~~ AA ~~~ BM
        IP ~~~ TL ~~~ SM
        LD
    end

    subgraph DATA["database: зберігання"]
        DM["DatabaseManager"]
        DB[("SQLite<br/>face_auth.db")]
        DM --> DB
    end

    VT --> CORE
    VT --> DM
    MW --> DM
    DM --> SM
```

### Структура репозиторію

```text
FaceAuthSystem/
├── main.py                    точка входу
├── requirements.txt           залежності
├── core/
│   ├── face_mesh.py           ключові точки обличчя
│   ├── preprocessor.py        вирівнювання та освітлення
│   ├── anthropometry.py       вектор із 20 ознак
│   ├── matcher.py             порівняння векторів
│   ├── texture_liveness.py    перевірка текстури й кольору
│   ├── liveness_detector.py   кліпання та повороти голови
│   └── security.py            гешування
├── database/
│   └── db_manager.py          робота з SQLite
├── gui/
│   ├── main_window.py         головне вікно
│   └── video_thread.py        фоновий потік обробки
└── README.md
```

### Діаграма класів

```mermaid
classDiagram
    direction LR
    class MainWindow {
        +db
        +video_thread
        -_on_register_clicked()
        -_on_auth_clicked()
        -_handle_auth_result()
    }
    class VideoThread {
        +mode
        +current_user
        +run()
        +start_registration(username)
        +start_auth(username)
        +set_idle()
        +update_thresholds(euclidean, cosine)
        +stop()
    }
    class FaceMeshExtractor {
        +process_frame(frame)
        +draw_landmarks(frame, landmarks)
        +release()
    }
    class ImagePreprocessor {
        +process(frame, landmarks)
        -_face_alignment()
        -_apply_clahe()
    }
    class AnthropometryAnalyzer {
        +LANDMARK_PAIRS
        +extract_embedding(landmarks)
    }
    class TextureLivenessDetector {
        +laplacian_threshold
        +check_texture(frame, landmarks)
    }
    class LivenessDetector {
        +CHALLENGE_SEQUENCE
        +check(landmarks)
        +reset()
    }
    class BiometricMatcher {
        +euclidean_threshold
        +cosine_threshold
        +verify(current, saved)
        +update_thresholds()
    }
    class DatabaseManager {
        +save_user(name, embedding)
        +get_user(name)
        +delete_user(name)
        +log_auth_attempt()
        +get_auth_log()
    }
    class SecurityManager {
        +hash_username(name)
        +hash_password(password)
        +verify_password(password, hash)
    }

    MainWindow *-- VideoThread
    MainWindow *-- DatabaseManager
    VideoThread --> DatabaseManager
    VideoThread *-- FaceMeshExtractor
    VideoThread *-- ImagePreprocessor
    VideoThread *-- AnthropometryAnalyzer
    VideoThread *-- TextureLivenessDetector
    VideoThread *-- LivenessDetector
    VideoThread *-- BiometricMatcher
    DatabaseManager *-- SecurityManager
```

### Ключові архітектурні рішення

| Рішення | Що дає | Ціна |
|---|---|---|
| Обробка відео в окремому `QThread` | вікно не зависає під час обчислень | потрібен обмін між потоками |
| Результати передаються сигналами Qt | віджети змінює лише головний потік | логіка потоку прив'язана до Qt |
| `core` не залежить від `gui` і `database` | ядро можна запускати окремо або винести в сервіс | потрібен окремий оркестратор |
| SQLite замість серверної СУБД | нуль налаштувань, автономна робота | не розрахована на багато клієнтів |
| 20 пояснюваних пропорцій замість нейромережевого ембедингу | рішення прозоре, шаблон дуже малий | нижча розрізнювальна здатність |

### Режими роботи

`VideoThread` є простим скінченним автоматом.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> REGISTER: Register Profile
    IDLE --> AUTH: Authenticate Identity
    REGISTER --> IDLE: зібрано 30 кадрів
    REGISTER --> IDLE: Cancel Operation
    AUTH --> AUTH: перевірка кожного кадру
    AUTH --> IDLE: Cancel Operation
```

## Як працює розпізнавання

### Шлях одного кадру

```mermaid
flowchart TD
    A["Кадр із вебкамери"] --> B["Дзеркальне відображення"]
    B --> C["MediaPipe: ключові точки"]
    C --> D["Вирівнювання та CLAHE<br/>для показу й аналізу текстури"]
    C --> E{"Обличчя<br/>знайдено?"}
    E -- "ні" --> X["Face Not Found"]
    E -- "так" --> F["Вектор із 20 пропорцій"]
    D --> G{"Текстура й колір<br/>у нормі?"}
    F --> G
    G -- "ні" --> Y["Spoof Detected"]
    G -- "так" --> H{"Усі 4 дії<br/>виконано?"}
    H -- "ні" --> Z["Підказка: наступна дія"]
    H -- "так" --> I{"Режим"}
    I -- "REGISTER" --> J["Накопичити 30 векторів,<br/>усереднити, зберегти"]
    I -- "AUTH" --> K["Порівняти з еталоном"]
    K --> L{"D ≤ 0.35<br/>і S ≥ 0.92?"}
    L -- "так" --> M["ACCESS GRANTED"]
    L -- "ні" --> N["ACCESS DENIED"]
```

### Від точок до вектора

MediaPipe повертає тривимірні координати точок обличчя. Базова сітка має 468 точок, з них система використовує **20 пар**: ширину й висоту очей, ніс, рот, висоту та ширину обличчя, відстань між бровами тощо.

Щоб результат не залежав від відстані до камери, кожна відстань ділиться на базову, тобто на відстань між внутрішніми куточками очей:

$$f_k = \frac{d(P_i, P_j)}{d_{base}}$$

Отже, замість 1404 координат (468 × 3) система працює з 20 числами.

### Порівняння

Поточний вектор $U$ порівнюється з еталоном $V$ за двома метриками:

$$D(U,V) = \sqrt{\sum_{k=1}^{20}(u_k - v_k)^2} \qquad S(U,V) = \frac{U \cdot V}{\lVert U \rVert \, \lVert V \rVert}$$

Доступ надається, лише коли виконано **обидві** умови: $D \le 0.35$ і $S \ge 0.92$. Це значення за замовчуванням, їх можна змінити в інтерфейсі.

### Сценарій автентифікації

```mermaid
sequenceDiagram
    actor U as Користувач
    participant W as MainWindow
    participant T as VideoThread
    participant C as core
    participant D as DatabaseManager

    U->>W: ім'я + Authenticate Identity
    W->>D: user_exists(name)
    D-->>W: так
    W->>T: start_auth(name)
    loop кожен кадр
        T->>C: точки, вектор, перевірка живості
        alt перевірку ще не пройдено
            T-->>W: liveness_status(підказка)
        else людина жива
            T->>D: get_user(name)
            D-->>T: еталонний вектор
            T->>C: verify(поточний, еталон)
            C-->>T: рішення, D, S
            T-->>W: auth_result(рішення, D, S)
            opt перший успіх
                T->>D: log_auth_attempt(success)
            end
        end
        T-->>W: frame_ready(кадр)
    end
```

## Перевірка живості

Захист від фото й відео складається з двох рівнів.

**1. Пасивний: текстура й колір.** `TextureLivenessDetector` рахує дисперсію Лапласіана (різкість дрібних деталей) і середній колір шкіри в просторі YCrCb.

**2. Активний: послідовність дій.** `LivenessDetector` просить виконати чотири кроки:

```mermaid
flowchart LR
    A["Кліпнути"] --> B["Голова ліворуч"] --> C["Голова праворуч"] --> D["Кліпнути"] --> E["Живу людину підтверджено"]
```

- Кліпання визначається за EAR, відношенням висоти ока до його ширини. Око вважається заплющеним, коли EAR < 0.23.
- Поворот визначається за відношенням відстаней від кінчика носа до лівого та правого країв обличчя: менше 0.92 або більше 1.10.

## Дані та безпека

```mermaid
erDiagram
    Users {
        INTEGER id PK
        TEXT username UK "SHA-256 від імені"
        TEXT display_name "ім'я для показу"
        BLOB embedding "вектор із 20 чисел"
        TIMESTAMP created_at
    }
    AuthLog {
        INTEGER id PK
        TEXT display_name
        INTEGER success
        REAL euclidean
        REAL cosine
        TIMESTAMP attempted_at
    }
    Users ||..o{ AuthLog : "за display_name, без зовнішнього ключа"
```

- **Фото й відео не зберігаються**, у базі лише вектор пропорцій.
- **Мережа потрібна один раз**, щоб завантажити модель під час першого запуску.
- **SQL-запити параметризовані**, тому ім'я користувача не може змінити запит.
- `SecurityManager` також уміє гешувати паролі з випадковою сіллю та порівнювати їх за сталий час. Це заготовка для другого фактора, в інтерфейсі вона ще не використовується.

`face_auth.db` містить біометричні шаблони, тому її не слід публікувати. Файл створюється автоматично під час першого запуску.

## Встановлення і запуск

**Потрібно:** Python 3.10 або новіший, вебкамера, інтернет для першого запуску. Відеокарта не потрібна.

```bash
git clone https://github.com/sonakrrr/FaceAuthSystem.git
cd FaceAuthSystem
python -m venv .venv
```

Активувати середовище:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

Встановити залежності та запустити з кореня проєкту:

```bash
pip install PySide6 "opencv-python>=4.9.0" "mediapipe>=0.10.14" "numpy>=1.26.4"
python main.py
```

Пакети вказано явно, бо `requirements.txt` містить ще `python-qt5` і `PyQt5`. Програма їх не використовує, а `python-qt5` не встановлюється на Linux.

Під час першого запуску програма завантажить модель `face_landmarker.task` і створить базу `face_auth.db`.

| Проблема | Що зробити |
|---|---|
| `Unable to open camera` | закрити інші програми з камерою, перевірити дозвіл на камеру в системі |
| `libEGL.so.1` або `libGLESv2.so.2` не знайдено (Linux) | `sudo apt install libegl1 libgles2` |
| Модель не завантажується | перевірити інтернет, видалити неповний `face_landmarker.task` і запустити знову |

Окремі модулі можна перевірити без інтерфейсу, наприклад `python core/security.py`, `python database/db_manager.py` або `python core/matcher.py` (останній використовує камеру).

## Як користуватися

**Реєстрація:** ввести ім'я → *Register Profile* → виконати чотири дії з підказок → дивитися в камеру, доки не збереться 30 кадрів.

**Вхід:** ввести те саме ім'я → *Authenticate Identity* → виконати дії → побачити `ACCESS GRANTED` або `ACCESS DENIED` разом зі значеннями метрик.

**Завершення:** *Cancel Operation* повертає програму в режим очікування.

## Результати тестування

Точність перевірено на невеликій локальній вибірці з порогом евклідової відстані **0.45**:

| Умови | Спроб | Розпізнано | Помилки |
|---|---:|---:|---:|
| Свій користувач, хороше світло | 50 | 49 | FRR 2% |
| Свій користувач, слабке світло | 50 | 45 | FRR 10% |
| Свій користувач в окулярах | 30 | 28 | FRR 6,7% |
| Стороння особа | 50 | 0 | FAR 0% |

*FRR* показує, як часто система відмовляє своєму, *FAR* показує, як часто пропускає чужого. Нуль помилок на 50 спробах не означає, що їх не буде на більшій вибірці. У коді стоїть суворіший поріг 0.35, тож відмов своїм може бути більше.

Швидкодія на звичайному процесорі без дискретної відеокарти:

| Етап | Час |
|---|---:|
| Захоплення кадру | 5–8 мс |
| Пошук точок обличчя | 15–20 мс |
| Побудова та порівняння векторів | < 1 мс |
| **Весь кадр** | **25–30 мс, близько 30 FPS** |

Роздруковане фото відхилялося приблизно у 80% спроб, тому захист від підробки поки що базовий.

## Ліцензія

MIT, див. [LICENSE](LICENSE).

**Авторка:** Софія Крицька, [@sonakrrr](https://github.com/sonakrrr)
