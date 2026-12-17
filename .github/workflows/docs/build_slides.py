"""Сборка PDF для защиты из сохранённых результатов трёх экспериментов."""
import json
from pathlib import Path

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
MAIN_DIR = ROOT / "results"
PAS_DIR = ROOT / "secondary_pas/results"
NIR_DIR = ROOT / "tertiary_nir/results"
MAIN_DATA = "https://doi.org/10.17632/dtd2fggpyp.5"
TASTY_QC = "https://shop.tastycoffee.ru/how-to-choose-coffee-for-coffeeshop"
TASTY_SITE = "https://shop.tastycoffee.ru/online-sales-coffee-leader"


def read_metrics(folder):
    return json.loads((folder / "metrics.json").read_text(encoding="utf-8"))


main, pas, nir = map(read_metrics, (MAIN_DIR, PAS_DIR, NIR_DIR))
selected = next(m for m in main["holdout"] if m["model"] == main["selected_model"])
pas_main = next(m for m in pas["holdout"] if m["model"] == pas["selected_model"])
pas_base = next(m for m in pas["holdout"] if m["model"] == "median")
nir_main = {m["stage"]: m for m in nir["holdout"] if m["model"] == nir["selected_spectral_model"]}
nir_base = next(m for m in nir["holdout"] if m["model"] == "median")

font_dir = Path("/usr/share/fonts/truetype/artifacts/ibm-plex-sans")
for weight, candidate, fallback in (("Regular", "IBMPlexSans_400Regular.ttf", "DejaVuSans.ttf"),
                                    ("Bold", "IBMPlexSans_700Bold.ttf", "DejaVuSans-Bold.ttf")):
    path = font_dir / candidate
    if not path.exists():
        path = Path("/usr/share/fonts/truetype/dejavu") / fallback
    pdfmetrics.registerFont(TTFont(weight, str(path)))

W, H = 960, 540
LEFT, RIGHT = 61, 899
INK = "#1c2724"
MUTED = "#4e5e58"
GREEN = "#155c4b"
LINE = "#ced8d2"
PALE = "#eef5f1"
WHITE = "#ffffff"
C = canvas.Canvas(str(ROOT / "docs/coffee_ftir_defense.pdf"), pagesize=(W, H), pageCompression=1)
C.setTitle("Распознавание дефектов кофейных зёрен по ИК-спектрам")
C.setAuthor("Дитковский Александр Романович, группа 4392")
C.setSubject("Индивидуальный проект по машинному обучению")


def decimal(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def percent(value, digits=1):
    return f"{decimal(100 * value, digits)}%"


def text(value, x, y, size=18, color=INK, bold=False, right=False):
    value = str(value)
    family = "Bold" if bold else "Regular"
    width = pdfmetrics.stringWidth(value, family, size)
    start = x - width if right else x
    if start < 0 or start + width > W or not 0 <= y <= H:
        raise ValueError(f"Текст за пределами страницы: {value}")
    C.setFont(family, size)
    C.setFillColor(HexColor(color))
    C.drawString(start, H - y, value)
    return width


def paragraph(value, x, y, width, size=18, leading=24, color=INK, bold=False):
    family = "Bold" if bold else "Regular"
    line = ""
    for word in value.split():
        candidate = f"{line} {word}".strip()
        if line and pdfmetrics.stringWidth(candidate, family, size) > width:
            text(line, x, y, size, color, bold)
            line = word
            y += leading
        else:
            line = candidate
    if line:
        text(line, x, y, size, color, bold)
    return y + leading


def rule(x1, y1, x2, y2, color=LINE, width=0.85):
    C.setStrokeColor(HexColor(color))
    C.setLineWidth(width)
    C.line(x1, H - y1, x2, H - y2)


def rect(x, y, width, height, color):
    C.setFillColor(HexColor(color))
    C.rect(x, H - y - height, width, height, fill=1, stroke=0)


def link(label, url, x, y, size=13):
    width = text(label, x, y, size, GREEN, True)
    C.linkURL(url, (x, H - y - 3, x + width, H - y + size), relative=0, thickness=0)


def page(number, title, lead=None):
    rect(0, 0, W, H, WHITE)
    text(title, LEFT, 69, 37, INK, True)
    if lead:
        paragraph(lead, LEFT, 105, RIGHT - LEFT, 17, 22, MUTED)
    rule(LEFT, 500, RIGHT, 500)
    text("А. Р. Дитковский  /  СПбГЭТУ «ЛЭТИ»", LEFT, 520, 10.5, MUTED)
    text(str(number), RIGHT, 520, 10.5, MUTED, right=True)


def chart(file, x, y, w, h):
    with Image.open(file) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    iw, ih = iw * scale, ih * scale
    C.drawImage(str(file), x + (w - iw) / 2, H - y - (h + ih) / 2, iw, ih)


def item(heading, detail, x, y, width, size=18):
    text(heading, x, y, 22, INK, True)
    return paragraph(detail, x, y + 30, width, size, size + 6, MUTED)


# 1. Титульная страница
rect(0, 0, W, H, WHITE)
text("СПбГЭТУ «ЛЭТИ»", LEFT, 73, 21, GREEN, True)
rule(LEFT, 94, RIGHT, 94)
text("Индивидуальный проект по машинному обучению", LEFT, 129, 18, MUTED)
text("Распознавание дефектов", LEFT, 225, 57, INK, True)
text("кофейных зёрен", LEFT, 292, 57, INK, True)
text("по инфракрасным спектрам", LEFT, 353, 47, GREEN, True)
rule(LEFT, 422, RIGHT, 422)
text("Александр Романович Дитковский", LEFT, 454, 20, INK, True)
text("Группа 4392", LEFT, 481, 17, MUTED)
text("2026", RIGHT, 481, 17, MUTED, right=True)
C.showPage()

# 2. Задача и производственный контекст
page(2, "Что проверяет модель", "Пример применения — входной контроль зелёного зерна в лаборатории обжарщика.")
text("Есть ли признаки дефекта в пробе?", LEFT, 193, 35, GREEN, True)
paragraph("В лаборатории берут пробу из поступившего лота. Если у неё есть признаки дефекта, технологу нужно повторно проверить пробу и решить, как поступить с поставкой.", LEFT, 236, 760, 23, 31)
rule(LEFT, 342, RIGHT, 342)
item("Вход", "Один спектр подготовленной пробы, измеренный в режиме ATR-FTIR.", LEFT, 378, 373, 17)
item("Выход", "Один из двух классов: «дефект» или «без дефекта». Результат получает лаборант.", 498, 378, 385, 17)
C.showPage()

# 3. Состав работы
page(3, "На каких данных что проверяли", "На первом наборе обучили классификатор. Два других набора использовали для отдельных проверок.")
xs = (61, 284, 631)
for x, heading in zip(xs, ("Набор и размер", "Что проверяли", "Обучение и тест"), strict=True):
    text(heading, x, 159, 16, MUTED, True)
rule(LEFT, 176, RIGHT, 176)
for y, name, size, role, question, fit, test in (
    (206, "ATR-FTIR", "50 партий, 100 спектров", "Основная модель", "Есть ли дефект в пробе?", "Обучение на 30 партиях", "Финальный тест на 20 партиях"),
    (296, "FTIR-PAS", "148 смесей в анализе", "Дополнительная проверка", "Какова массовая доля дефектов?", "118 смесей для разработки", "30 смесей из 5 групп в тесте"),
    (386, "FT-NIR", "64 образца кофе", "Дополнительная проверка", "Каков балл дегустации?", "48 образцов для разработки", "Тест: 16 образцов для обеих стадий"),
):
    text(name, xs[0], y, 21, GREEN, True)
    text(size, xs[0], y + 26, 15, MUTED)
    text(role, xs[1], y, 17, INK, True)
    text(question, xs[1], y + 26, 17, INK)
    text(fit, xs[2], y, 16, INK)
    text(test, xs[2], y + 26, 15, MUTED)
    rule(LEFT, y + 45, RIGHT, y + 45)
text("У двух дополнительных задач свои модели и свои отложенные тесты.", LEFT, 469, 17, GREEN, True)
C.showPage()

# 4. Исходные данные классификации
page(4, "Первый набор: 50 партий кофе", "Каждую партию измеряли до и после обжарки. Измерения одной партии связаны между собой.")
chart(MAIN_DIR / "figures/mean_spectra.png", 57, 134, 613, 279)
text("25 + 25", 702, 187, 39, GREEN, True)
paragraph("Партий без дефекта и с дефектом.", 703, 217, 193, 16, 21, MUTED)
text("900", 702, 300, 41, GREEN, True)
paragraph("Точек на спектр, примерно 649–3 999 см⁻¹.", 703, 332, 195, 16, 21, MUTED)
paragraph("Средние и межквартильные полосы показаны для части разработки. Пропусков и точных дубликатов спектров в таблице не обнаружено.", LEFT, 443, 835, 16, 22, MUTED)
link("Collazos-Escobar и др. · Mendeley Data, 2026", MAIN_DATA, LEFT, 482, 11.5)
C.showPage()

# 5. Конвейер основной модели
page(5, "Как модель получает прогноз", "На входе весь спектр. В признаки идут только измеренные интенсивности.")
for y, tag, heading, detail in (
    (175, "SNV", "Нормализация", "Вычитаем среднее интенсивности данного спектра и делим на её стандартное отклонение."),
    (269, "PCA", "Восемь компонент", "Сжимаем 900 значений. Компоненты вычисляем на обучающих спектрах."),
    (363, "Класс", "Логистическая регрессия", "По компонентам рассчитываем значение решающей функции. Порог 0 отделяет два класса."),
):
    text(tag, LEFT, y, 29, GREEN, True)
    text(heading, 240, y, 22, INK, True)
    paragraph(detail, 240, y + 28, 637, 17, 23, MUTED)
    rule(LEFT, y + 64, RIGHT, y + 64)
text("Для сравнения взяли частый класс, модель без SNV и SVM.", LEFT, 461, 17, MUTED)
C.showPage()

# 6. Протокол
page(6, "Разделение по партиям", "Спектры до и после обжарки для одной партии всегда остаются в одной части.")
rule(482, 153, 482, 371)
text("30 партий", LEFT, 205, 47, GREEN, True)
text("Разработка · 60 спектров", LEFT, 238, 21, INK, True)
paragraph("Три фолда по партиям. В каждом PCA и классификатор обучаются заново. По средней сбалансированной точности выбрали модель.", LEFT, 278, 365, 18, 26, MUTED)
text("20 партий", 526, 205, 47, GREEN, True)
text("Финальный тест · 40 спектров", 526, 238, 21, INK, True)
paragraph("Эти партии отложили до выбора модели. В тесте по 20 спектров каждого класса.", 526, 278, 360, 18, 26, MUTED)
rule(LEFT, 381, RIGHT, 381)
paragraph("Основная метрика — сбалансированная точность. Она усредняет полноту двух классов. Дополнительно посчитали F1 и построили матрицу ошибок.", LEFT, 423, 825, 19, 26)
C.showPage()

# 7. Итоги первого эксперимента
page(7, f'{percent(selected["balanced_accuracy"])} на финальном тесте', "Сбалансированная точность основной модели на 40 спектрах от 20 отложенных партий.")
cols = (61, 405, 508)
for i, (x, heading) in enumerate(zip(cols, ("Модель", "Фолды", "Тест"), strict=True)):
    text(heading, x, 158, 16, MUTED, True, i != 0)
rule(LEFT, 174, 520, 174)
names = {"majority": "Частый класс", "raw_logistic": "PCA + логистическая регрессия",
         "snv_logistic": "SNV + PCA + логистическая", "snv_svm": "SNV + PCA + SVM"}
for i, row in enumerate(main["holdout"]):
    y = 201 + i * 41
    is_main = row is selected
    if is_main:
        rect(55, y - 22, 465, 33, PALE)
    text(names[row["model"]], cols[0], y, 16, GREEN if is_main else INK, is_main)
    text(percent(row["cv_balanced_accuracy"]), cols[1], y, 15, INK, is_main, True)
    text(percent(row["balanced_accuracy"]), cols[2], y, 15, INK, is_main, True)
    rule(LEFT, y + 12, 520, y + 12)
chart(MAIN_DIR / "figures/confusion.png", 548, 132, 350, 246)
paragraph("На тесте модель отметила 20 из 20 дефектных спектров. Три ложные тревоги пришлись на партии 6, 10 и 24. SVM дал более высокий результат на тесте. Модель выбрали заранее по фолдам разработки.", LEFT, 414, 837, 17, 22)
lo, hi = main["selected_bootstrap_ci"]
text(f'F1 {decimal(selected["f1"], 3)}   /   95%-й бутстрэп-интервал точности {percent(lo, 0)}–{percent(hi, 0)}', LEFT, 482, 13, MUTED)
C.showPage()

# 8. Смена стадии измерения
page(8, "Обжарка влияет на результат", "Дополнительная проверка внутри ATR-FTIR. Обучение и тест по-прежнему разделены по партиям.")
chart(MAIN_DIR / "figures/stage_transfer.png", 56, 125, 480, 345)
text("50%", 567, 214, 52, GREEN, True)
paragraph("Сбалансированная точность при смене стадии в обоих направлениях. При исходном пороге модель относит все измерения к одному классу.", 568, 255, 325, 19, 26)
paragraph("На практике нужно закрепить одну стадию измерения и проверить порог именно для неё.", 568, 399, 325, 17, 23, MUTED)
C.showPage()

# 9. Дополнительные эксперименты
page(9, "Что показали второй и третий наборы", "В обоих экспериментах модель проверена на образцах, отложенных до обучения.")
rule(481, 146, 481, 446)
text("FTIR-PAS", LEFT, 169, 25, GREEN, True)
text("Доля дефектов в смеси", LEFT, 203, 24, INK, True)
text(f'{decimal(pas_main["mae_pp"])} п.п.', LEFT, 259, 38, INK, True)
paragraph(f'Ошибка PLS против {decimal(pas_base["mae_pp"])} п.п. у медианы. На чистых контролях модель завышала долю дефектов.', LEFT, 297, 381, 18, 26)
text("Тест: 30 смесей из пяти групп.", LEFT, 426, 16, MUTED)
text("FT-NIR", 526, 169, 25, GREEN, True)
text("Дегустационный балл", 526, 203, 24, INK, True)
for i, (label, score) in enumerate((("Зелёный кофе", nir_main["green"]["mae_points"]),
                                    ("Обжаренный кофе", nir_main["roasted"]["mae_points"]),
                                    ("Медиана", nir_base["mae_points"]))):
    y = 252 + i * 43
    text(label, 527, y, 17, INK)
    text(decimal(score), RIGHT, y, 22, GREEN if i == 2 else INK, True, True)
    rule(526, y + 12, RIGHT, y + 12)
paragraph("Средняя абсолютная ошибка в баллах. Тест: 16 одних и тех же образцов для обеих стадий.", 526, 392, 371, 16, 22, MUTED)
link("Источник FTIR-PAS", pas["source"], LEFT, 477, 12)
link("Источник FT-NIR", nir["source"], 526, 477, 12)
C.showPage()

# 10. Демонстрация
page(10, "Запуск модели на одном спектре", "CSV содержит волновое число и интенсивность в каждой точке. Модель читает файл локально.")
chart(MAIN_DIR / "figures/demo_spectrum.png", 57, 139, 516, 255)
text(f'Зелёный образец из партии {main["demo"]["lot"]}, которая была в тесте.', LEFT, 421, 15, MUTED)
rule(583, 154, 583, 429)
item("Корректный файл", "Результат «дефект» совпал с разметкой образца.", 606, 184, 275, 17)
rule(606, 278, RIGHT, 278)
item("Файл без интенсивности", "Программа останавливает расчёт и указывает отсутствующий столбец.", 606, 322, 281, 17)
text("python -m coffee_ftir predict examples/heldout_spectrum.csv", LEFT, 474, 14, GREEN, True)
C.showPage()

# 11. Источники и воспроизведение
page(11, "Как повторить расчёты", "В папке проекта есть исходные данные, программы, сохранённые модели и отчёты по всем трём наборам.")
for i, (name, command, source) in enumerate((
    ("Классификация дефектов", "python -m coffee_ftir train", MAIN_DATA),
    ("Оценка доли дефектов", "python -m secondary_pas", pas["source"]),
    ("Прогноз балла дегустации", "python -m tertiary_nir", nir["source"]),
)):
    y = 174 + i * 82
    text(name, LEFT, y, 21, INK, True)
    text(command, 475, y, 17, GREEN, True)
    link("Источник данных", source, LEFT, y + 27, 13)
    rule(LEFT, y + 41, RIGHT, y + 41)
paragraph("Среда Python 3.12. Команды установки и запуска приведены в README. По каждому тесту можно открыть исходные прогнозы и посмотреть ошибки.", LEFT, 449, 832, 17, 23, MUTED)
C.showPage()

# 12. Применение и границы текущего решения
page(12, "Пилот на входном контроле кофе", "Потенциальный заказчик — служба качества обжарщика Tasty Coffee, Ижевск.")
text("Сейчас там проверяют влажность, плотность и водную активность зелёного зерна.", LEFT, 136, 16, MUTED)
for x, heading, detail in (
    (61, "На приёмке", "Лаборант берёт пробу зелёного зерна из поставки и снимает спектр ATR-FTIR по единому протоколу."),
    (351, "Действие технолога", "При сигнале модели технолог назначает повторную ручную проверку пробы и фиксирует её итог."),
    (640, "Как оценить пилот", "На новых поставках считаем пропуски дефектов, лишние проверки и время работы на пробу."),
):
    item(heading, detail, x, 179, 253, 17)
rule(LEFT, 316, RIGHT, 316)
text("Что нужно перед эксплуатацией", LEFT, 354, 22, GREEN, True)
paragraph("Нужны ATR-FTIR-спектрометр и размеченные пробы от разных поставщиков. Пилот проводят параллельно штатному контролю. Решение о приёмке партии принимает технолог.", LEFT, 389, 827, 18, 25)
link("Как устроен входной контроль Tasty Coffee", TASTY_QC, LEFT, 477, 12)
link("Производство в Ижевске", TASTY_SITE, 494, 477, 12)
C.showPage()
C.save()
