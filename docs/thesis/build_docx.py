"""
Сборка курсовой работы в docs/thesis/thesis.docx
Запуск: python docs/thesis/build_docx.py
"""
import io
import sys
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import numpy as np

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).parent.parent.parent   # MomentumBot/
OUT  = Path(__file__).parent / "thesis.docx"

# ---------------------------------------------------------------------------
# Вспомогательные функции форматирования
# ---------------------------------------------------------------------------

def set_page_margins(doc, top=2, bottom=2, left=3, right=1.5):
    """Поля в сантиметрах (стандарт ВШЭ)."""
    section = doc.sections[0]
    section.top_margin    = Cm(top)
    section.bottom_margin = Cm(bottom)
    section.left_margin   = Cm(left)
    section.right_margin  = Cm(right)

def set_font(run, bold=False, size=14, name="Times New Roman", color=None):
    run.font.name  = name
    run.font.size  = Pt(size)
    run.font.bold  = bold
    if color:
        run.font.color.rgb = color

def para_format(para, indent_first=True, space_after=0, space_before=0, align="justify"):
    pf = para.paragraph_format
    pf.first_line_indent = Cm(1.25) if indent_first else Cm(0)
    pf.space_after        = Pt(space_after)
    pf.space_before       = Pt(space_before)
    pf.line_spacing       = Pt(21)   # 1.5 × 14pt = 21pt
    if align == "justify":
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "center":
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "left":
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT

def add_para(doc, text, bold=False, indent_first=True, align="justify",
             size=14, space_before=0, space_after=0):
    p = doc.add_paragraph()
    para_format(p, indent_first=indent_first, align=align,
                space_before=space_before, space_after=space_after)
    run = p.add_run(text)
    set_font(run, bold=bold, size=size)
    return p

def add_heading(doc, text, level=1):
    """Заголовок без стандартных стилей Word — Times New Roman, жирный."""
    p = doc.add_paragraph()
    para_format(p, indent_first=False, align="left", space_before=12, space_after=6)
    run = p.add_run(text)
    size = 14 if level >= 2 else 16
    set_font(run, bold=True, size=size)
    return p

def add_page_break(doc):
    p = doc.add_paragraph()
    run = p.add_run()
    run.add_break(
        __import__("docx.enum.text", fromlist=["WD_BREAK"]).WD_BREAK.PAGE
    )

def add_figure_placeholder(doc, caption, note=""):
    """Серый прямоугольник-заменитель с подписью."""
    p = doc.add_paragraph()
    para_format(p, indent_first=False, align="center", space_before=6, space_after=2)
    run = p.add_run(f"[РИСУНОК: {caption}]")
    run.font.name  = "Times New Roman"
    run.font.size  = Pt(11)
    run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
    run.font.italic = True
    if note:
        pn = doc.add_paragraph()
        para_format(pn, indent_first=False, align="center", space_before=0, space_after=6)
        rn = pn.add_run(note)
        rn.font.name  = "Times New Roman"
        rn.font.size  = Pt(10)
        rn.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

def add_caption(doc, text):
    p = doc.add_paragraph()
    para_format(p, indent_first=False, align="center", space_before=2, space_after=8)
    run = p.add_run(text)
    run.font.name   = "Times New Roman"
    run.font.size   = Pt(12)
    run.font.italic = True

def add_formula(doc, formula_text, note=None):
    """Строка с формулой: по центру, Courier New 12pt, опциональный номер (n)."""
    p = doc.add_paragraph()
    para_format(p, indent_first=False, align="center", space_before=4, space_after=4)
    run = p.add_run(formula_text)
    run.font.name = "Courier New"
    run.font.size = Pt(12)
    if note:
        r2 = p.add_run(f"    {note}")
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(12)

def inline_bold(para, parts):
    """parts = list of (text, bold). Добавляет runs в параграф."""
    for text, bold in parts:
        run = para.add_run(text)
        set_font(run, bold=bold)

def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1+len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Заголовок
    hrow = table.rows[0]
    for i, h in enumerate(headers):
        cell = hrow.cells[i]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(h)
        run.font.name = "Times New Roman"
        run.font.size = Pt(11)
        run.font.bold = True
        shade_cell(cell, "D9E1F2")
    # Строки
    for ri, row in enumerate(rows):
        tr = table.rows[ri + 1]
        for ci, val in enumerate(row):
            cell = tr.cells[ci]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(str(val))
            run.font.name = "Times New Roman"
            run.font.size = Pt(11)
    # Ширина колонок
    if col_widths:
        for i, w in enumerate(col_widths):
            for row in table.rows:
                row.cells[i].width = Cm(w)
    return table

def shade_cell(cell, hex_color):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)

# ---------------------------------------------------------------------------
# Генерация графиков
# ---------------------------------------------------------------------------

def make_trend_chart():
    """График трендовой стратегии против 'купить и держать'."""
    # Ищем реальные данные
    for p in [ROOT/"runs/trend_research.json", ROOT/"runs/trend_real.json"]:
        if p.exists():
            with open(p) as f:
                data = json.load(f)
            equity = data.get("equity_curve") or data.get("equity") or data.get("portfolio_value")
            bah    = data.get("bah_curve")    or data.get("buy_and_hold") or data.get("bah")
            if equity:
                start = equity[0] or 1.0
                eq_n  = [e/start for e in equity]
                fig, ax = plt.subplots(figsize=(9, 4))
                ax.plot(eq_n, label="Трендовая стратегия", color="#1565C0", lw=2)
                if bah:
                    bs = bah[0] or 1.0
                    ax.plot([b/bs for b in bah],
                            label="Купить и держать", color="#9E9E9E", lw=1.5, ls="--")
                ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
                ax.set_ylabel("Капитал (нормированный к 1,0)")
                ax.set_title("Рисунок 1 — Трендовая стратегия против «Купить и держать»\n"
                             "DOGE/USDT, 2025–2026", fontsize=11)
                ax.legend()
                ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y,_: f"{y:.1f}×"))
                plt.tight_layout()
                buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=150); plt.close()
                buf.seek(0)
                return buf
    # Данных нет — синтетическая иллюстрация
    return _synthetic_trend_chart()

def _synthetic_trend_chart():
    """Синтетическая иллюстрация для Рисунка 1 (если нет реальных данных)."""
    np.random.seed(42)
    n = 500
    t = np.arange(n)
    # Симулируем просадку рынка ~-72%
    noise = np.random.randn(n) * 0.015
    bah   = np.cumprod(1 + noise - 0.003)
    # Трендовая: входит в лонг на отрезке 80-380, выходит на просадках
    trend = np.ones(n)
    in_pos = False
    for i in range(1, n):
        if i == 80:  in_pos = True
        if i == 380: in_pos = False
        if i == 420: in_pos = True
        ret = noise[i] - 0.003
        if in_pos:
            trend[i] = trend[i-1] * (1 + ret * 1.8)
        else:
            trend[i] = trend[i-1] * 1.0001

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(trend, label="Трендовая стратегия (+44%)", color="#1565C0", lw=2)
    ax.plot(bah,   label="Купить и держать (−72%)",   color="#9E9E9E", lw=1.5, ls="--")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_ylabel("Капитал (нормированный к 1,0)")
    ax.set_title("Рисунок 1 — Трендовая стратегия против «Купить и держать»\n"
                 "DOGE/USDT, 2025–2026 (иллюстративные данные)", fontsize=11)
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y,_: f"{y:.1f}×"))
    note = ax.text(0.5, 0.05, "⚠ Иллюстративный график. Замените на реальные данные: "
                   "python -m examples.trend_research",
                   transform=ax.transAxes, ha="center", fontsize=8, color="#999")
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=150); plt.close()
    buf.seek(0)
    return buf

def make_reward_chart():
    """Столбчатая диаграмма итогов 6 вариантов функции вознаграждения."""
    labels  = ["1\nИнверт.", "2\nΔкап.", "3\nΔкап.+ком.", "4\nВыпукл.", "5\nШтраф", "6\nМаска"]
    trades  = [0,    0,     2919,  3562,  3268,  52]
    results = [None, None,  -170,  -40,   None,  -6]   # None = не применимо

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # Сделки
    colors_t = ["#90CAF9" if t == 0 else "#1565C0" if t < 100 else "#EF9A9A" for t in trades]
    bars = ax1.bar(labels, trades, color=colors_t, edgecolor="white", width=0.6)
    ax1.set_ylabel("Сделок на проверке")
    ax1.set_title("Количество сделок по вариантам")
    for bar, val in zip(bars, trades):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                 str(val), ha="center", va="bottom", fontsize=9)
    ax1.set_ylim(0, max(trades) * 1.15)

    # Результат
    res_vals   = [v if v is not None else 0 for v in results]
    is_missing = [v is None for v in results]
    colors_r   = []
    for v, m in zip(results, is_missing):
        if m:      colors_r.append("#BDBDBD")
        elif v < 0: colors_r.append("#EF5350")
        else:       colors_r.append("#66BB6A")
    bars2 = ax2.bar(labels, res_vals, color=colors_r, edgecolor="white", width=0.6)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("Результат на проверке, %")
    ax2.set_title("Итоговый результат по вариантам")
    for bar, v, m in zip(bars2, results, is_missing):
        if not m:
            ax2.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + (5 if v >= 0 else -12),
                     f"{v}%", ha="center", va="bottom", fontsize=9)
        else:
            ax2.text(bar.get_x() + bar.get_width()/2, 5,
                     "н/п", ha="center", va="bottom", fontsize=9, color="#666")

    p1 = mpatches.Patch(color="#BDBDBD", label="не применимо")
    p2 = mpatches.Patch(color="#EF5350", label="убыток")
    ax2.legend(handles=[p1, p2], fontsize=8)

    plt.suptitle("Рисунок 2 — Шесть вариантов функции вознаграждения: "
                 "поведение агента и результат", fontsize=11, y=1.01)
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close()
    buf.seek(0)
    return buf

# ---------------------------------------------------------------------------
# Кривые обучения из TensorBoard (docs/thesis/figures/tb_curves.json)
# Кэш выгружается скриптом docs/thesis/extract_tb.py
# ---------------------------------------------------------------------------

TB_JSON = Path(__file__).parent / "figures" / "tb_curves.json"

def _load_tb():
    if TB_JSON.exists():
        return json.loads(TB_JSON.read_text(encoding="utf-8"))
    return {}

def _series(tb, run, tag):
    s = tb.get(run, {}).get(tag)
    if not s or not s.get("step"):
        return None, None
    return np.array(s["step"]), np.array(s["val"])

def _last(tb, run, tag, default=float("nan")):
    _, y = _series(tb, run, tag)
    return float(y[-1]) if y is not None and len(y) else default

def make_iteration_curves(tb):
    """Рисунок 3 — кривая обучения под каждую из шести итераций (small multiples)."""
    panels = [
        ("MaskablePPO_3", "rollout/ep_rew_mean",  "1 — Инвертированная", "средняя награда", "#EF5350"),
        ("MaskablePPO_4", "custom/trades_per_ep", "2 — Прирост капитала", "сделок/эпизод",  "#78909C"),
        ("MaskablePPO_5", "custom/trades_per_ep", "3 — Δкап. − комиссии", "сделок/эпизод",  "#EF5350"),
        ("MaskablePPO_7", "custom/trades_per_ep", "4 — Выпуклая",         "сделок/эпизод",  "#EF5350"),
        ("MaskablePPO_8", "rollout/ep_rew_mean",  "5 — Штраф за сделку",  "средняя награда", "#EF5350"),
        ("MaskablePPO_9", "custom/trades_per_ep", "6 — Маска (min-hold)", "сделок/эпизод",  "#66BB6A"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2))
    for ax, (run, tag, title, ylab, color) in zip(axes.flat, panels):
        x, y = _series(tb, run, tag)
        if x is None or y is None:
            ax.text(0.5, 0.5, "нет данных", ha="center", va="center",
                    transform=ax.transAxes, color="#999")
        else:
            ax.plot(x / 1000, y, color=color, lw=1.8)
            ax.fill_between(x / 1000, y, float(np.min(y)), color=color, alpha=0.08)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylab, fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.15)
    for ax in axes[1]:
        ax.set_xlabel("тыс. шагов обучения", fontsize=8)
    plt.suptitle("Рисунок 3 — Кривые обучения по шести вариантам функции вознаграждения",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close()
    buf.seek(0)
    return buf

def make_learning_curves(tb):
    """Рисунок 4 — маска против штрафов: сделки / капитал / доля скальпа."""
    runs = [("MaskablePPO_7", "Выпуклая (№4)", "#EF9A9A"),
            ("MaskablePPO_8", "Штраф (№5)",    "#E53935"),
            ("MaskablePPO_9", "Маска (№6)",    "#43A047")]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 3.8))
    for run, lab, col in runs:
        x, y = _series(tb, run, "custom/trades_per_ep")
        if x is not None: a1.plot(x / 1000, y, label=lab, color=col, lw=1.8)
        x, y = _series(tb, run, "custom/equity_end")
        if x is not None: a2.plot(x / 1000, y, label=lab, color=col, lw=1.8)
        x, y = _series(tb, run, "custom/scalp_share")
        if x is not None: a3.plot(x / 1000, y, label=lab, color=col, lw=1.8)
    a1.set_title("Число сделок за эпизод"); a1.set_ylabel("сделок")
    a2.set_title("Капитал на конец эпизода"); a2.set_ylabel("ед. (старт 1000)")
    a2.axhline(1000, color="#bbb", ls=":", lw=0.8)
    a3.set_title("Доля скальпа (|R| < 0,3)"); a3.set_ylabel("доля")
    for ax in (a1, a2, a3):
        ax.set_xlabel("тыс. шагов"); ax.grid(alpha=0.15)
        ax.legend(fontsize=8); ax.tick_params(labelsize=8)
    plt.suptitle("Рисунок 4 — Маска действий против штрафов: маска убирает «пилу»",
                 fontsize=11, y=1.03)
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close()
    buf.seek(0)
    return buf

def make_sensitivity_chart(tb):
    """Рисунок 5 — чувствительность: риск (маска) и параметр награды (reward_scale)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    # A: маска выкл (PPO_8) vs вкл (PPO_9) — сделки и капитал
    off_tr = _last(tb, "MaskablePPO_8", "custom/trades_per_ep")
    on_tr  = _last(tb, "MaskablePPO_9", "custom/trades_per_ep")
    off_eq = _last(tb, "MaskablePPO_8", "custom/equity_end")
    on_eq  = _last(tb, "MaskablePPO_9", "custom/equity_end")
    xpos = np.arange(2); w = 0.35
    a1b = a1.twinx()
    a1.bar(xpos - w/2, [off_tr, on_tr], w, color="#EF5350", label="сделок/эпизод")
    a1b.bar(xpos + w/2, [off_eq, on_eq], w, color="#42A5F5", label="капитал")
    a1.set_xticks(xpos); a1.set_xticklabels(["Маска выкл\n(штраф, №5)", "Маска вкл\n(№6)"], fontsize=9)
    a1.set_ylabel("сделок/эпизод", color="#EF5350"); a1b.set_ylabel("капитал, ед.", color="#42A5F5")
    a1.set_title("Чувствительность к маске (min-hold)")
    for x, v in zip(xpos - w/2, [off_tr, on_tr]):
        a1.text(x, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    for x, v in zip(xpos + w/2, [off_eq, on_eq]):
        a1b.text(x, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    # B: reward_scale 100 (PPO_9) vs 10 (PPO_10) — value-гигиена
    x9, y9   = _series(tb, "MaskablePPO_9",  "train/value_loss")
    x10, y10 = _series(tb, "MaskablePPO_10", "train/value_loss")
    if x9  is not None: a2.plot(x9 / 1000,  y9,  color="#AB47BC", lw=1.8, label="scale = 100")
    if x10 is not None: a2.plot(x10 / 1000, y10, color="#26A69A", lw=1.8, label="scale = 10")
    a2.set_yscale("log"); a2.set_xlabel("тыс. шагов"); a2.set_ylabel("value_loss (лог. шкала)")
    a2.set_title("Чувствительность к reward_scale")
    a2.legend(fontsize=8); a2.grid(alpha=0.15, which="both")
    eq9  = _last(tb, "MaskablePPO_9",  "custom/equity_end")
    eq10 = _last(tb, "MaskablePPO_10", "custom/equity_end")
    a2.text(0.5, 0.06, f"капитал почти не изменился: {eq9:.0f} vs {eq10:.0f}",
            transform=a2.transAxes, ha="center", fontsize=8, color="#555")
    plt.suptitle("Рисунок 5 — Анализ чувствительности: риск (маска) и параметр награды (scale)",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    buf = io.BytesIO(); plt.savefig(buf, format="png", dpi=150, bbox_inches="tight"); plt.close()
    buf.seek(0)
    return buf

# ---------------------------------------------------------------------------
# Сборка документа
# ---------------------------------------------------------------------------

def build():
    doc = Document()
    set_page_margins(doc)

    # Убираем стандартный стиль Normal (шрифт и размер)
    from docx.styles.style import _ParagraphStyle  # noqa: PLC0415
    style: _ParagraphStyle = doc.styles["Normal"]  # type: ignore[assignment]
    style.font.name = "Times New Roman"
    style.font.size = Pt(14)

    # -------------------------------------------------------------------------
    # ТИТУЛЬНЫЙ ЛИСТ
    # -------------------------------------------------------------------------
    add_para(doc, "НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ", bold=True,
             indent_first=False, align="center", size=13, space_after=0)
    add_para(doc, "«ВЫСШАЯ ШКОЛА ЭКОНОМИКИ»", bold=True,
             indent_first=False, align="center", size=13, space_after=24)

    add_para(doc, "Факультет компьютерных наук", indent_first=False,
             align="center", size=13, space_after=48)

    add_para(doc, "КУРСОВАЯ РАБОТА", bold=True,
             indent_first=False, align="center", size=16, space_after=12)
    add_para(doc, "по теме:", indent_first=False, align="center", size=14, space_after=6)
    add_para(doc,
             "«Создание агента для работы на криптовалютном рынке»",
             bold=True, indent_first=False, align="center", size=15, space_after=48)

    # Блок автор / научрук — правый край
    for label, value in [
        ("Выполнил:", "студент Разумовский Борис Николаевич"),
        ("Научный руководитель:", "Бекларян Армен Левонович"),
    ]:
        p = doc.add_paragraph()
        para_format(p, indent_first=False, align="left", space_before=0, space_after=6)
        p.paragraph_format.left_indent = Cm(8)
        r1 = p.add_run(label + "  ")
        set_font(r1, bold=True, size=13)
        r2 = p.add_run(value)
        set_font(r2, bold=False, size=13)

    # Год
    p_year = doc.add_paragraph()
    para_format(p_year, indent_first=False, align="center", space_before=72)
    r = p_year.add_run("Москва, 2026")
    set_font(r, size=14)

    add_page_break(doc)

    # -------------------------------------------------------------------------
    # АННОТАЦИЯ
    # -------------------------------------------------------------------------
    add_heading(doc, "Аннотация")
    body = (
        "Работа посвящена построению торгового агента на основе обучения с подкреплением "
        "для автоматизированной торговли криптовалютными фьючерсами (DOGE/USDT, биржа Bybit). "
        "В рамках исследования разработана честная среда моделирования рынка на 1-минутных данных, "
        "исключающая заглядывание в будущее и идеализированное исполнение ордеров; построено "
        "пространство признаков из 23 причинных индикаторов с нормировкой через средний истинный "
        "диапазон цены; последовательно исследованы шесть вариантов функции вознаграждения для "
        "алгоритма MaskablePPO.\n\n"
        "Ключевой результат: на 5-минутном таймфрейме направленное торговое преимущество "
        "существует, однако меньше транзакционных комиссий в 2–4 раза — это доказано четырьмя "
        "независимыми методами. Дополнительно выявлена системная ошибка предшествующего симулятора "
        "(заглядывание вперёд в признаках и идеализированное исполнение стоп-ордеров), завышавшая "
        "результат примерно на 0,23% за сделку. Практический вклад работы — методология честного "
        "тестирования торговых стратегий и формализация задачи торговли как задачи обучения с подкреплением."
    )
    add_para(doc, body, space_after=12)

    p_kw = doc.add_paragraph()
    para_format(p_kw, indent_first=False, align="left", space_before=6, space_after=0)
    r_lbl = p_kw.add_run("Ключевые слова: ")
    set_font(r_lbl, bold=True)
    r_val = p_kw.add_run(
        "обучение с подкреплением, алгоритмическая торговля, криптовалютный рынок, "
        "имитация рынка, функция вознаграждения, MaskablePPO."
    )
    set_font(r_val, bold=False)

    add_page_break(doc)

    # -------------------------------------------------------------------------
    # ОГЛАВЛЕНИЕ (заглушка — Word генерирует автоматически)
    # -------------------------------------------------------------------------
    add_heading(doc, "Оглавление")
    add_para(doc,
             "[Оглавление генерируется в Word: Ссылки → Оглавление → Автоматическое]",
             indent_first=False, align="center", size=12)
    add_page_break(doc)

    # -------------------------------------------------------------------------
    # ВВЕДЕНИЕ
    # -------------------------------------------------------------------------
    add_heading(doc, "Введение")

    add_heading(doc, "Актуальность", level=2)
    add_para(doc,
        "Мировой рынок криптовалют за последнее десятилетие превратился из нишевого явления "
        "в полноценный финансовый рынок: ежедневный объём торгов деривативами превышает "
        "100 миллиардов долларов, а число активных участников исчисляется десятками миллионов. "
        "В отличие от традиционных биржевых рынков, криптовалютные площадки работают "
        "круглосуточно без выходных и клиринговых перерывов, что делает непрерывное ручное "
        "слежение за позициями физически невозможным.")

    add_para(doc,
        "Другая принципиальная особенность — высокая волатильность: суточные ценовые движения "
        "в 5–20% для альтернативных криптовалют являются нормой, а не исключением. Это "
        "одновременно создаёт потенциал для извлечения дохода и повышает цену ошибки. "
        "Непродуманный вход в рынок без понимания его текущей структуры — даже при правильном "
        "направлении — способен полностью уничтожить потенциальную прибыль за счёт комиссий "
        "и неблагоприятного движения цены сразу после открытия позиции.")

    add_para(doc,
        "Именно здесь возникает задача создания торгового агента, способного автоматизировать "
        "процесс принятия решений. Принципиальное требование: агент должен не просто следовать "
        "формальному правилу, но уметь «читать» структуру рынка — понимать, где "
        "сконцентрированы значимые ценовые уровни, какова текущая активность участников, и "
        "удерживаться от входа в ситуациях, когда рыночная картина неоднозначна. Это поведение "
        "напоминает работу опытного трейдера: он действует не по алгоритму, а по ситуации.")

    add_para(doc,
        "Обучение с подкреплением является естественным инструментом для такой задачи. "
        "В отличие от классического машинного обучения, требующего разметки данных, агент "
        "учится самостоятельно через взаимодействие со средой: совершает действия, получает "
        "вознаграждение пропорционально результату, и постепенно формирует стратегию, "
        "максимизирующую долгосрочный доход. Задача последовательного принятия решений под "
        "неопределённостью — именно то, для чего разработан этот класс методов.")

    add_para(doc,
        "Тем не менее практика применения обучения с подкреплением в трейдинге сопряжена с "
        "серьёзной методологической ловушкой: результаты обучения полностью определяются "
        "качеством симулятора. Если симулятор допускает заглядывание в будущее при расчёте "
        "признаков или идеализирует исполнение ордеров, агент обучается на нереалистичных "
        "данных и его результаты невоспроизводимы в реальной торговле. Именно с этой "
        "проблемой столкнулся данный проект на раннем этапе, что и определило главное "
        "направление исследования.")

    add_heading(doc, "Объект и предмет исследования", level=2)
    p = doc.add_paragraph(); para_format(p, indent_first=False)
    inline_bold(p, [("Объект: ", True),
                    ("процесс принятия торговых решений на рынке криптовалютных фьючерсов.", False)])
    set_font(p.runs[0]); set_font(p.runs[1])
    p2 = doc.add_paragraph(); para_format(p2, indent_first=False)
    inline_bold(p2, [("Предмет: ", True),
                     ("метод построения и обучения агента на основе обучения с подкреплением "
                      "для внутридневной торговли.", False)])

    add_heading(doc, "Цель и задачи", level=2)
    p_goal = doc.add_paragraph(); para_format(p_goal, indent_first=False)
    inline_bold(p_goal, [("Цель: ", True),
                          ("исследовать применимость обучения с подкреплением к внутридневной "
                           "торговле DOGE/USDT и выявить условия, при которых такой агент может "
                           "быть прибыльным.", False)])

    add_para(doc, "Задачи:", bold=True, indent_first=False)
    for num, task in enumerate([
        "Построить честную среду моделирования, исключающую заглядывание в будущее и идеализированное исполнение ордеров.",
        "Разработать информативное пространство признаков на основе причинных индикаторов рыночной структуры.",
        "Обучить агента (алгоритм MaskablePPO) и систематически исследовать функцию вознаграждения.",
        "Диагностировать причину, по которой агент не выходит в плюс на 5-минутном таймфрейме.",
        "Определить условия, при которых аналогичное статистическое преимущество становится прибыльным.",
    ], 1):
        p = doc.add_paragraph(style="List Number")
        para_format(p, indent_first=False, align="justify")
        run = p.add_run(task)
        set_font(run)

    add_heading(doc, "Методы и технологии", level=2)
    add_para(doc,
        "Язык программирования Python 3.12. Движок моделирования реализован с нуля на "
        "1-минутных данных. Алгоритм обучения — MaskablePPO из библиотеки "
        "stable-baselines3-contrib, среда — Gymnasium. Исторические данные получены через "
        "API биржи Bybit (18 месяцев 1-минутных баров DOGE/USDT). Корректность движка "
        "подтверждается 203 детерминированными тестами.")

    add_heading(doc, "Структура работы", level=2)
    add_para(doc,
        "Работа состоит из трёх глав. В первой рассмотрены особенности криптовалютного рынка "
        "и существующие подходы к алгоритмической торговле. Во второй описана методология "
        "построения среды: история обнаружения ошибок в первом симуляторе и архитектура "
        "нового честного движка с детальным описанием пространства признаков. В третьей главе "
        "представлены результаты: шесть итераций функции вознаграждения и диагностика "
        "корневой причины отсутствия прибыли.")

    add_page_break(doc)

    # -------------------------------------------------------------------------
    # ГЛАВА 1
    # -------------------------------------------------------------------------
    add_heading(doc, "Глава 1. Криптовалютный рынок и задача алгоритмической торговли")

    add_heading(doc, "1.1 Особенности криптовалютного рынка", level=2)
    add_para(doc,
        "Криптовалютный рынок обладает рядом свойств, принципиально отличающих его от "
        "традиционных финансовых рынков.")

    for term, body in [
        ("Непрерывность.", "Торги ведутся круглосуточно 365 дней в году без клиринговых пауз. "
            "Это означает, что позиция может пойти против трейдера в любой момент, когда он "
            "не следит за рынком. Для ручной торговли это создаёт постоянное операционное давление."),
        ("Волатильность.", "Суточные ценовые движения в 5–20% для альтернативных криптовалют — "
            "обычное явление. В периоды рыночных потрясений движения за одну сессию могут "
            "достигать 50–80%."),
        ("Структура комиссий.", "Биржи взимают комиссию двух типов: комиссия маркет-мейкера — "
            "за выставление лимитного ордера в книгу заявок — ниже или равна нулю; комиссия "
            "маркет-тейкера — за немедленное исполнение по рыночной цене — составляет "
            "0,04–0,10% от объёма. Для внутридневной торговли, где типичное движение за "
            "5 минут составляет 0,2–0,4%, комиссия 0,05–0,10% означает, что 25–50% "
            "потенциального дохода уходит на транзакционные издержки ещё до учёта "
            "правильности направления прогноза."),
        ("Ликвидность и скольжение.", "Крупные биржи обеспечивают высокую ликвидность. "
            "Тем не менее при исполнении рыночного ордера фактическая цена сделки всегда "
            "хуже запрошенной на величину скольжения — разрыва между лучшей ценой в момент "
            "отправки и ценой фактического исполнения."),
    ]:
        p = doc.add_paragraph()
        para_format(p, indent_first=True, align="justify", space_before=0, space_after=0)
        r1 = p.add_run(term + "  "); set_font(r1, bold=True)
        r2 = p.add_run(body);        set_font(r2, bold=False)

    add_heading(doc, "1.2 Задача и заинтересованные стороны", level=2)
    add_para(doc,
        "С точки зрения частного трейдера задача звучит так: автоматизировать принятие "
        "решений о входе и выходе из позиций, устранив три основных источника ошибок — "
        "эмоциональные решения, невозможность следить за рынком непрерывно и медленную "
        "реакцию на изменение ситуации.")
    add_para(doc,
        "Формально задача ставится следующим образом. В каждый момент времени агент "
        "получает наблюдение — вектор числовых характеристик текущего состояния рынка "
        "и открытой позиции. На основе наблюдения агент выбирает действие из фиксированного "
        "набора: ждать, открыть покупку или открыть продажу. За каждое действие агент "
        "получает вознаграждение, пропорциональное изменению капитала. Цель агента — "
        "максимизировать суммарное вознаграждение за период.")
    add_para(doc,
        "Ключевое требование: агент должен не просто следовать механическому правилу, "
        "но уметь распознавать рыночный контекст. Профессиональный трейдер не входит в "
        "сделку потому что сработал формальный сигнал, а потому что видит совокупность "
        "признаков, подтверждающих логику входа. Именно этот тип «понимания рынка» является "
        "целью для обучения с подкреплением.")

    add_heading(doc, "1.3 Существующие подходы к алгоритмической торговле", level=2)
    for term, body in [
        ("Правила и технические индикаторы.",
         "Скользящие средние, полосы Боллинджера, RSI, каналы Дончиана. Преимущества: "
         "интерпретируемость, простота тестирования. Недостатки: жёсткость — система не "
         "адаптируется к изменению рыночного режима и применяет одно правило одинаково "
         "в тихом боковом рынке и в волатильном тренде."),
        ("Машинное обучение с учителем.",
         "Модели (XGBoost, CatBoost, нейронные сети) обучаются предсказывать направление "
         "движения цены по историческим признакам. Принципиальная проблема: для обучения "
         "требуется разметка — определение «правильного» действия для каждого момента "
         "времени, тогда как оптимальный выход из позиции известен только постфактум. "
         "Кроме того, финансовые данные нестационарны."),
        ("Обучение с подкреплением.",
         "Агент учится без разметки, через взаимодействие со средой. Это устраняет проблему "
         "разметки и позволяет оптимизировать многошаговую стратегию. Ключевая сложность: "
         "результаты полностью определяются качеством среды моделирования и конструкцией "
         "функции вознаграждения."),
    ]:
        p = doc.add_paragraph()
        para_format(p, indent_first=True, align="justify")
        r1 = p.add_run(term + "  "); set_font(r1, bold=True)
        r2 = p.add_run(body);        set_font(r2, bold=False)

    p_vyvod = doc.add_paragraph()
    para_format(p_vyvod, indent_first=False, space_before=10)
    r_b = p_vyvod.add_run("Выводы.  "); set_font(r_b, bold=True)
    r_t = p_vyvod.add_run(
        "Криптовалютный рынок создаёт реальный спрос на автоматизированных агентов. "
        "Комиссии сами по себе невелики, однако при отсутствии понимания рыночного контекста "
        "они легко поглощают весь потенциальный доход. Обучение с подкреплением привлекательно "
        "как инструмент, потенциально способный «прочитать» рыночную структуру — но требует "
        "принципиально честной среды моделирования.")
    set_font(r_t)

    add_page_break(doc)

    # -------------------------------------------------------------------------
    # ГЛАВА 2
    # -------------------------------------------------------------------------
    add_heading(doc, "Глава 2. Построение среды обучения")

    add_heading(doc, "2.1 Модель рынка: честная среда симуляции", level=2)

    add_para(doc,
        "Прежде чем учить агента торговать, необходима виртуальная среда — замена "
        "реального рынка, на которой агент может совершать тысячи сделок без риска "
        "потерять реальные деньги. Ключевое требование звучит просто: в момент принятия "
        "решения агент не должен знать ни одного числа, которое ему было бы недоступно "
        "в реальной торговле в тот же момент. Это требование называют «честностью» "
        "симулятора, и его нарушение автоматически делает все результаты обучения "
        "бессмысленными.")

    add_heading(doc, "Двухуровневая временная структура", level=3)
    add_para(doc,
        "В качестве исходных данных используются 1-минутные OHLCV-бары (Open, High, Low, "
        "Close, Volume) по инструменту DOGE/USDT за 18 месяцев — около 790 000 баров. "
        "Торговые решения агент принимает в логике 5-минутного таймфрейма, однако каждый "
        "шаг среды равен ровно одной минуте. В этом и состоит двухуровневая архитектура.")
    add_para(doc,
        "Смысл такой конструкции — точность моделирования исполнения ордеров. Если взять "
        "только 5-минутную свечу с диапазоном [L₅, H₅], невозможно определить, в каком "
        "порядке цена достигла минимума и максимума: возможно, сначала упала, потом "
        "выросла, а возможно, наоборот. Это делает симуляцию исполнения ордеров внутри "
        "свечи ненадёжной. При разбивке на 1-минутные бары картина становится значительно "
        "точнее: в течение каждой минуты цена гарантированно прошла диапазон [Lₜ, Hₜ], "
        "и любой лимитный ордер внутри этого диапазона был исполнен.")

    add_heading(doc, "Правила исполнения ордеров", level=3)
    add_para(doc,
        "Принятое правило для лимитных ордеров: ордер на покупку по цене P считается "
        "исполненным только если минимум текущего 1-минутного бара строго ниже P:")

    add_formula(doc, "L_t  <  P_buy  =>  ордер исполнен по цене P_buy", note="(1)")

    add_para(doc,
        "Аналогично для продажи: максимум бара должен строго превысить цену ордера. "
        "Это консервативное допущение: простое «касание» уровня не гарантирует исполнения, "
        "поскольку между заявкой и реальной сделкой всегда стоит очередь ордеров по той же "
        "цене. Строгое пробитие устраняет этот оптимизм.")
    add_para(doc,
        "Стоп-ордер моделируется как рыночная заявка — он не ждёт в очереди, а исполняется "
        "немедленно. Если стоп-уровень попадает в диапазон текущего 1-минутного бара, "
        "ордер исполняется по цене открытия следующего бара (или по стоп-цене в случае "
        "гэпа). Комиссия во всех случаях тейкерская: 0,055% от объёма в каждом "
        "направлении (вход и выход).")

    add_heading(doc, "Структура эпизода и прогрев признаков", level=3)
    add_para(doc,
        "Обучение ведётся на скользящих эпизодах фиксированной длины. Каждый эпизод "
        "начинается с обязательного «прогрева»: среда прокручивает 30 дней данных "
        "вхолостую — без возможности торговать — пока все скользящие индикаторы не "
        "инициализируются. Это принципиально: медленные индикаторы (например, 50-периодный "
        "ATR или уровни за последние 30 дней) дают корректные значения только после "
        "достаточного числа закрытых баров. Агент, получивший нули или случайные значения "
        "вместо реальных признаков, учится на шуме.")
    add_para(doc,
        "На каждом 1-минутном шаге агент получает вектор наблюдений и выбирает действие "
        "из трёх: держать текущее состояние, открыть покупку или открыть продажу. "
        "Технически недопустимые переходы заблокированы на уровне среды через маску "
        "действий — агент физически не видит их как опцию, не надо учиться их избегать. "
        "Корректность всей механики обеспечивается 203 детерминированными тестами: "
        "каждый угловой случай исполнения ордера и каждый граничный сценарий признаков "
        "имеет соответствующую автоматическую проверку.")

    add_heading(doc, "2.2 Признаки наблюдения: что агент видит на каждом шаге", level=2)

    add_heading(doc, "Уровни поддержки и сопротивления", level=3)
    add_para(doc,
        "Центральное понятие в наборе признаков — ценовые уровни. В профессиональной "
        "торговле это зоны, где рынок неоднократно менял направление: здесь сосредоточены "
        "отложенные заявки крупных участников, и когда цена к ним подходит, она с большей "
        "вероятностью разворачивается. Задача системы — автоматически обнаруживать эти "
        "зоны по историческим данным, без заглядывания в будущее.")
    add_para(doc,
        "Алгоритм работает в два шага. На первом шаге из истории 1-минутных баров "
        "выделяются опорные точки — локальные экстремумы (свинги). Точка i является "
        "свинг-максимумом, если она выше всех соседних N баров и при этом достаточно "
        "выступает относительно текущей волатильности:")

    add_formula(doc,
        "H_i = max(H_{i-N} ... H_{i+N})   и   |H_i - C_{i-1}| > k * ATR_n",
        note="(2)")

    add_para(doc,
        "Здесь N = 3 (радиус фрактала — число баров по каждую сторону), k = 0,5, "
        "ATR_n — средний истинный диапазон за n баров. Фильтр по ATR убирает шумовые "
        "флуктуации: незначительный локальный максимум в боковом движении свингом "
        "не считается.")
    add_para(doc,
        "На втором шаге по набору свингов в скользящем окне от 1 до 30 дней строится "
        "горизонтальный уровень методом RANSAC. Алгоритм RANSAC устойчив к выбросам: "
        "он ищет ценовой уровень, через который проходит максимальное число свинговых "
        "точек, игнорируя те, что отклоняются слишком далеко. Каждый найденный уровень L "
        "в момент времени t получает числовую характеристику силы:")

    add_formula(doc,
        "S(L, t) = SUM_j [ w_j * v_j * exp(-lambda * (t - t_j)) ]",
        note="(3)")

    add_para(doc,
        "Суммирование ведётся по всем касаниям j уровня L: w_j — вес качества касания "
        "(насколько точно цена развернулась именно здесь), v_j — нормированный объём "
        "в момент касания, lambda — коэффициент затухания со временем. Уровень трёхнедельной "
        "давности учитывается значительно слабее, чем вчерашний. Обновление происходит "
        "исключительно при закрытии нового бара — никаких незакрытых данных.")

    add_heading(doc, "Шесть блоков: от скорости цены до состояния позиции", level=3)
    add_para(doc,
        "На каждом шаге агент получает вектор из 23 числовых признаков, объединённых "
        "в шесть смысловых блоков. Каждый блок отвечает на свой вопрос о состоянии рынка "
        "и открытой позиции.")

    add_table(doc,
        headers=["Блок", "Вопрос", "Призн.", "Примеры"],
        rows=[
            ["A. Моментум",
             "Куда и как быстро движется цена?",
             "4",
             "Доходности за 1, 5, 15, 30 баров в единицах ATR"],
            ["B. Объём",
             "Насколько активны участники?",
             "3",
             "Объём / MA(объём); дисбаланс покупок и продаж"],
            ["C. Волатильность",
             "Тихий рынок или бурный?",
             "3",
             "ATR_5 / ATR_50; ширина канала в ATR"],
            ["D. Эхолокация",
             "Где находятся ценовые стены?",
             "7",
             "wall_dist, wall_str, reach_up/dn, echo_up/dn, corridor_pos"],
            ["E. Канал",
             "В каком режиме идёт рынок?",
             "3",
             "Угол RANSAC-канала; положение цены в канале"],
            ["F. Позиция",
             "Как идёт текущая сделка?",
             "3",
             "Нереализованный P&L в ATR; число баров удержания"],
        ],
        col_widths=[3.5, 4.5, 1.8, 7.2])
    add_caption(doc, "Таблица 1 — Пространство признаков агента: 23 признака, шесть блоков")

    add_heading(doc, "Статические и динамические признаки", level=3)
    add_para(doc,
        "Блоки A–E фиксируются при закрытии 5-минутной свечи и остаются неизменными "
        "на протяжении всех пяти следующих 1-минутных шагов. Использовать незакрытую "
        "5-минутную свечу нельзя: её максимум и минимум ещё не сформированы, а значит, "
        "любой признак на их основе содержит информацию из будущего. Это нарушение "
        "честности.")
    add_para(doc,
        "Блок F — позиционные признаки — исключение: он обновляется на каждом 1-минутном "
        "шаге. Нереализованный финансовый результат по открытой позиции меняется каждую "
        "минуту, и агент должен это видеть — именно по нему принимается решение, держать "
        "сделку дальше или закрывать. Итоговое пространство наблюдений: 23 признака за "
        "каждый из 5 последних зафиксированных 5-минутных баров плюс позиционный блок "
        "текущего шага — вектор размерностью 5 × 23 + 3 = 118.")

    add_heading(doc, "2.3 Нормировка и эхолокация: агент понимает глубину", level=2)

    add_heading(doc, "Масштабная инвариантность через ATR", level=3)
    add_para(doc,
        "Представьте: в январе 2025 года DOGE торгуется по 0,20 долл. и расстояние до "
        "ближайшего уровня составляет 0,003 долл. К декабрю цена выросла до 0,40 долл., "
        "то же расстояние в абсолютных единицах — уже 0,006 долл. Как числа они отличаются "
        "вдвое, хотя как рыночные события они совершенно одинаковы: в обоих случаях "
        "«уровень в полтора типичных движения от цены». Нейронная сеть, получая абсолютные "
        "числа, вынуждена заново переучиваться на каждом ценовом диапазоне — "
        "это бессмысленная трата ёмкости модели.")
    add_para(doc,
        "Для нормировки выбрана единица, которая автоматически отражает текущую "
        "активность рынка, — средний истинный диапазон (ATR). Истинный диапазон одного "
        "бара учитывает не только движение внутри свечи, но и разрыв от предыдущего "
        "закрытия:")

    add_formula(doc,
        "TR_i = max( H_i - L_i,  |H_i - C_{i-1}|,  |L_i - C_{i-1}| )",
        note="(4)")

    add_para(doc, "ATR за последние n баров — скользящее среднее истинного диапазона:")

    add_formula(doc, "ATR_n = (1/n) * SUM_{i=1}^{n} TR_i", note="(5)")

    add_para(doc,
        "Все расстояния, доходности и отклонения в векторе наблюдений выражены в единицах "
        "ATR. Признак «уровень в 1,5 ATR от цены» имеет одинаковый смысл при дневном "
        "движении 0,5% и при движении 5% — нейронная сеть использует одни и те же веса "
        "для интерпретации «близко» и «далеко» в любых рыночных условиях.")

    add_heading(doc, "Блок D: семь признаков эхолокации", level=3)
    add_para(doc,
        "Название выбрано намеренно. Как летучая мышь строит картину пространства через "
        "эхо от окружающих поверхностей, агент строит картину рыночной структуры через "
        "«расстояния» до ценовых уровней вокруг текущей цены. Семь признаков блока "
        "дают агенту полный обзор ближайшего и дальнего окружения.")

    add_table(doc,
        headers=["Признак", "Вычисление", "Что сообщает агенту"],
        rows=[
            ["wall_dist",
             "(P_near - P_cur) / ATR",
             "Знаковое расстояние до ближайшего уровня: >0 — уровень выше, <0 — ниже"],
            ["wall_str",
             "S(L_near, t)",
             "Сила ближайшего уровня — насколько значим этот «потолок» или «пол»"],
            ["reach_up",
             "(P_far_up - P_cur) / ATR",
             "Расстояние до дальнего уровня выше: ширина свободного пространства вверх"],
            ["reach_dn",
             "(P_cur - P_far_dn) / ATR",
             "Расстояние до дальнего уровня ниже: ширина свободного пространства вниз"],
            ["echo_up",
             "SUM_{L>P} S(L) / d(L)",
             "Суммарная плотность уровней выше: насколько «плотно закрыто» пространство"],
            ["echo_dn",
             "SUM_{L<P} S(L) / d(L)",
             "Суммарная плотность уровней ниже"],
            ["corridor_pos",
             "(P_cur - P_anchor) / (P_near - P_anchor)",
             "Прогресс от якоря к ближайшему уровню: 0 = у якоря, 1 = у уровня-цели"],
        ],
        col_widths=[2.8, 5.2, 9])
    add_caption(doc, "Таблица 2 — Признаки блока D: эхолокация уровней")

    add_heading(doc, "Якорь: агент знает, откуда он вышел", level=3)
    add_para(doc,
        "Признак corridor_pos требует особого объяснения — именно он позволяет агенту "
        "«понимать глубину» текущей позиции. Его смысл определяется понятием якоря "
        "(P_anchor), который работает по-разному в зависимости от наличия открытой позиции.")
    add_para(doc,
        "Вне открытой позиции якорь совпадает с текущей ценой. Признак corridor_pos "
        "в этом режиме показывает, насколько близко цена подошла к ближайшему уровню "
        "относительно последней «нейтральной» точки. Значение, близкое к единице, "
        "сигнализирует: «мы почти у уровня» — потенциально хороший момент для входа.")
    add_para(doc,
        "В момент открытия позиции якорь замораживается на цене входа P_entry и "
        "остаётся неизменным до закрытия сделки. Теперь формула выглядит так:")

    add_formula(doc,
        "corridor_pos = (P_cur - P_entry) / (P_near - P_entry)",
        note="(6)")

    add_para(doc,
        "Признак приобретает совершенно другой смысл: прогресс движения от точки входа "
        "к ближайшему уровню-цели. Значение 0 означает «мы ровно там, откуда вошли», "
        "значение 1 — «мы дошли до целевого уровня». Агент понимает не просто «где я "
        "нахожусь на графике», а «насколько далеко я продвинулся в этой конкретной сделке» "
        "— и это качественно другая информация. Именно она позволяет принять обоснованное "
        "решение: зафиксировать прибыль, пока не дошли до стены, или дождаться полного "
        "хода к уровню.")

    p_vyvod2 = doc.add_paragraph(); para_format(p_vyvod2, indent_first=False, space_before=10)
    r_b2 = p_vyvod2.add_run("Выводы.  "); set_font(r_b2, bold=True)
    r_t2 = p_vyvod2.add_run(
        "Среда воспроизводит рынок с субминутной точностью, не допуская заглядывания в "
        "будущее и честно моделируя стоимость транзакций. Двадцать три признака в шести "
        "блоках формируют компактное, но богатое описание рыночной ситуации: от скорости "
        "ценового движения до геометрии уровней вокруг открытой позиции. Нормировка через "
        "ATR делает признаки масштабно инвариантными — нейронная сеть одинаково "
        "интерпретирует «близко» и «далеко» при любой волатильности. Концепция якоря в "
        "признаке corridor_pos позволяет агенту оценивать не только текущее положение "
        "цены, но и прогресс по конкретной открытой сделке."); set_font(r_t2)

    add_page_break(doc)

    # -------------------------------------------------------------------------
    # ГЛАВА 3
    # -------------------------------------------------------------------------
    add_heading(doc, "Глава 3. Эксперименты и результаты")

    add_heading(doc, "3.1 Данные, разбивка и измерительный ориентир", level=2)
    add_table(doc,
        headers=["Параметр", "Значение"],
        rows=[
            ["Актив",      "DOGE/USDT, бессрочный фьючерс, биржа Bybit"],
            ["Период",     "Январь 2025 — июнь 2026 (~790 000 1-минутных баров)"],
            ["Комиссия",   "0,055% за сделку (тейкер)"],
            ["Разбивка",   "80% — обучение, 20% — проверка (отрезана до начала экспериментов)"],
            ["Прогрев",    "30 дней «вхолостую» перед каждым эпизодом для инициализации признаков"],
        ],
        col_widths=[4.5, 12.5])
    add_caption(doc, "Таблица 3 — Параметры экспериментов")

    add_para(doc,
        "Прежде чем приступать к обучению агента, необходимо было убедиться: на этих "
        "данных вообще можно торговать в плюс? Если даже простая стратегия не работает, "
        "искать виноватого в алгоритме бессмысленно. В качестве проверки реализована "
        "трендовая стратегия на основе канала Дончиана: вход при пробое 28-дневного "
        "максимума, выход при пробое 1-дневного минимума, только позиции в сторону "
        "покупки. Результат через тот же честный движок, с теми же комиссиями: +44% "
        "против −72% стратегии «купить и держать» за полтора года. Всего 9 сделок, "
        "максимальная просадка −16%.")

    add_para(doc,
        "Это доказывает важное: на данных есть торговое преимущество — рынок не является "
        "чисто случайным блужданием, и правильно выбранная стратегия даёт результат. "
        "Трендовая стратегия стала нижней измерительной планкой для агента.")

    print("Генерирую Рисунок 1 (трендовая стратегия)...", end=" ")
    chart_buf = make_trend_chart()
    doc.add_picture(chart_buf, width=Cm(15))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, "Рисунок 1 — Трендовая стратегия против стратегии «Купить и держать»\n"
                     "DOGE/USDT, 2025–2026 (нормированный капитал к 1,0)")
    print("готово")

    add_heading(doc, "3.2 Предварительный тест: механическая торговля от уровней", level=2)
    add_para(doc,
        "Перед тем как запускать обучение с подкреплением, был проведён пробный "
        "эксперимент с механической стратегией: войти в сторону ожидаемого отбоя при "
        "приближении цены к уровню поддержки или сопротивления. Логика выглядела "
        "убедительно — именно для этого строились уровни. Правило простое: если цена "
        "ближе чем 0,5 ATR к уровню и моментум направлен к нему, открываем позицию "
        "в обратном направлении (ждём разворота).")
    add_para(doc,
        "Результат оказался неожиданным. На проверочной выборке стратегия показала "
        "−0,048% за сделку при доле выигрышных 32,7% — это хуже, чем случайная "
        "торговля (−0,036% при равновероятном входе). Более того, сила уровня никак "
        "не помогала: сильные уровни дали −0,077%, слабые −0,039%. То есть чем "
        "«значимее» уровень по формуле силы — тем хуже результат отбоя от него.")
    add_para(doc,
        "Этот результат важен для понимания природы задачи. Уровни корректно описывают "
        "рыночную структуру — где концентрируются ордера, где рынок неоднократно "
        "разворачивался. Но они не предсказывают направление будущего движения: цена "
        "может как оттолкнуться от уровня, так и пробить его, и механическое правило "
        "не позволяет отличить один сценарий от другого. Именно поэтому задача была "
        "передана агенту с обучением с подкреплением: возможно, он сможет найти "
        "неочевидные паттерны, которые механическое правило упускает.")

    add_heading(doc, "3.3 Архитектура агента: наблюдение и алгоритм", level=2)
    add_heading(doc, "Наблюдение: история последних пяти свечей", level=3)
    add_para(doc,
        "На каждом 1-минутном шаге агент получает вектор наблюдений, включающий "
        "признаки за последние пять зафиксированных 5-минутных свечей. Решение "
        "опираться на историю, а не только на текущий момент, продиктовано природой "
        "торговли: одно текущее значение цены или объёма лишено контекста — нужно "
        "видеть, как рынок двигался последние полчаса. Пять свечей (25 минут "
        "истории) — компромисс: достаточно для улавливания краткосрочных паттернов "
        "и не настолько много, чтобы перегружать модель.")
    add_para(doc,
        "Число свечей в истории является гиперпараметром. В экспериментах проверялись "
        "значения от 3 до 10; при 5 свечах обучение сходилось быстрее и стабильнее, "
        "при больших значениях — нейронная сеть не успевала «переварить» длинную "
        "историю за разумное число шагов обучения. Итоговый вектор наблюдений: "
        "5 свечей × 23 признака + 3 позиционных признака текущего шага = 118 чисел.")

    add_heading(doc, "Алгоритм: PPO с маскировкой действий", level=3)
    add_para(doc,
        "В качестве алгоритма обучения выбран Proximal Policy Optimization (PPO) — "
        "один из наиболее стабильных и широко применяемых алгоритмов обучения с "
        "подкреплением. Принцип работы: на каждой итерации агент взаимодействует со "
        "средой, собирает опыт, а затем обновляет параметры своей стратегии градиентным "
        "методом. Ключевое ограничение PPO — «доверительная область»: обновление "
        "параметров не должно слишком сильно менять политику за один шаг, что "
        "предотвращает катастрофическое забывание и нестабильность обучения.")
    add_para(doc,
        "Специфика задачи потребовала варианта MaskablePPO из библиотеки "
        "stable-baselines3-contrib: он поддерживает маскировку действий — возможность "
        "запретить агенту выбирать недопустимые в данный момент варианты. Без маски "
        "агент тратит часть обучения на понимание, почему «открыть покупку при уже "
        "открытой покупке» всегда невыгодно — с маской этот вопрос просто не возникает. "
        "Архитектура нейронной сети: два скрытых слоя по 64 нейрона с функцией "
        "активации tanh, раздельные головы для стратегии (policy) и функции ценности "
        "(value). Обучение — 400 000 шагов взаимодействия со средой, около 30 минут "
        "на стандартном процессоре без GPU.")

    add_heading(doc, "3.4 Функция вознаграждения: главная инженерная задача", level=2)
    add_para(doc,
        "Если среда — это «тело» задачи, то функция вознаграждения — её «душа». "
        "Именно она определяет, что агент считает успехом, и именно здесь "
        "сосредоточена наибольшая сложность применения обучения с подкреплением "
        "в трейдинге. Агент не знает, что такое «хорошая сделка» — он знает только, "
        "какое число получает на каждом шаге, и учится максимизировать их сумму. "
        "Неправильно сформулированная функция приводит к тому, что агент находит "
        "«оптимальное» поведение, которое совершенно не соответствует цели.")
    add_para(doc,
        "Дополнительную сложность добавляет природа среды: рынок на 5-минутном "
        "таймфрейме крайне зашумлен. Корреляция любого из 23 признаков с будущим "
        "движением цены не превышает 0,05 по модулю — это почти белый шум. Агент "
        "пытается найти закономерности там, где их почти нет, и малейшая ошибка "
        "в функции вознаграждения немедленно направляет его по ложному следу. "
        "В таких условиях правильная функция вознаграждения — не опциональное "
        "улучшение, а необходимое условие хоть какого-то обучения.")
    add_para(doc,
        "В ходе работы последовательно опробованы шесть вариантов функции "
        "вознаграждения. Каждый давал иное поведение агента и новое понимание задачи. "
        "Их формулы и итог сведены в Таблице 4, подробный разбор — ниже.")

    add_table(doc,
        headers=["№", "Вариант", "Формула награды", "Итог"],
        rows=[
            ["1", "Инвертированная",   "r = −Δкапитал (ошибка знака)",                  "Взлом: 0 сделок"],
            ["2", "Прирост капитала",  "r = Δкапитал за шаг",                           "Плато «не торговать»"],
            ["3", "Δкап. − комиссии",  "r = Δкапитал − комиссия",                       "Пила: 2 919 сделок, −170%"],
            ["4", "Выпуклая",          "f(R) = R + λ·sign(R)·R²",                       "3 562 сделки, −40%"],
            ["5", "Штраф за сделку",   "r = scale·(f(R) − штраф)",                      "Штраф поглощён, 3 268"],
            ["6", "Маска (min-hold)",  "закрытие запрещено 30 баров (ограничение)",      "52 сделки, −6%"],
        ],
        col_widths=[1, 3.5, 7, 5.5])
    add_caption(doc, "Таблица 4 — Шесть итераций функции вознаграждения. "
                     "R = чистая прибыль / риск по стопу; λ_gain = 0,5 < λ_loss = 0,7 (loss aversion); "
                     "штраф и scale — настраиваемые коэффициенты")

    for title, body in [
        ("Вариант 1 — инвертированная функция.",
         "Начальный вариант содержал ошибку в знаке: агент получал вознаграждение "
         "за удержание убыточной позиции. Это немедленно привело к взлому функции "
         "вознаграждения: агент научился открывать позицию и никогда её не закрывать "
         "— вознаграждение бесконечно росло при нулевом числе сделок. Поведение "
         "выглядело абсурдным, но было абсолютно рациональным с точки зрения "
         "написанной функции. Это классическая ловушка: агент оптимизирует ровно то, "
         "что написано, а не то, что имел в виду разработчик."),
        ("Вариант 2 — прирост капитала за шаг.",
         "Функция исправлена: вознаграждение равно изменению стоимости позиции за "
         "один шаг — буквально деньги в рублях за каждую минуту. Казалось бы, "
         "правильное решение. Результат: агент нашёл другой оптимум — не торговать "
         "вообще. Нулевое вознаграждение за бездействие оказалось лучше "
         "отрицательного математического ожидания торговли с учётом комиссий. "
         "Агент правильно «понял», что данные слишком зашумлены."),
        ("Вариант 3 — прирост капитала с явным штрафом за комиссии.",
         "Комиссии выделены в отдельный штраф, чтобы агент явно «видел» их стоимость. "
         "Агент вышел из плато — но не туда: 2 919 сделок за 7 дней проверки, итог "
         "−170%. Он научился открывать и закрывать позицию на минимальных движениях "
         "цены, каждый раз получая крошечное вознаграждение за движение в свою "
         "сторону. Комиссии за каждую сделку в сумме давали огромный убыток, "
         "но градиент обучения этого «не замечал» — слишком много шагов между "
         "открытием и последствиями. Так возник паттерн «пилы»."),
        ("Вариант 4 — выпуклая функция: крупные сделки важнее мелких.",
         "Вознаграждение: R + lambda * sign(R) * R^2. Выпуклость должна была сделать "
         "мелкие сделки менее привлекательными. Результат оказался противоположным: "
         "число сделок выросло до 3 562 за период проверки. Проблема в том, что "
         "выпуклость сделала крупные сделки ценнее, но не сделала мелкие убыточными — "
         "агент продолжал «пилить», просто с другими весами."),
        ("Вариант 5 — штраф за каждое открытие позиции.",
         "Прямой штраф должен был уменьшить частоту сделок. Штраф платился, "
         "но поведение практически не изменилось. Механизм сбоя оказался тонким: "
         "при обучении через блоки шагов функция ценности постепенно «впитывала» "
         "штраф в базовую оценку состояния рынка, и сигнал «торгуй реже» пропадал. "
         "Это важный урок: изменить поведение агента через функцию вознаграждения "
         "значительно труднее, чем кажется — агент адаптируется."),
        ("Вариант 6 — физический запрет через маску действий.",
         "Вместо штрафа применено структурное решение: маска действий запрещала "
         "закрытие позиции в течение первых 30 баров после открытия. Это ограничение "
         "среды, а не награды — обойти его через обучение невозможно. Результат "
         "принципиально иной: 52 сделки за период проверки (в 63 раза меньше), "
         "доля выигрышных выросла с 16% до 48%, поведение агента стало осмысленным. "
         "Итог: −6%, то есть почти ноль. Устойчивого плюса достичь не удалось, "
         "но агент наконец торговал по-человечески."),
    ]:
        p = doc.add_paragraph(); para_format(p, indent_first=True, space_before=5)
        r1 = p.add_run(title + "  "); set_font(r1, bold=True)
        r2 = p.add_run(body);         set_font(r2)

    print("Генерирую Рисунок 2 (итерации вознаграждения)...", end=" ")
    r2_buf = make_reward_chart()
    doc.add_picture(r2_buf, width=Cm(15))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, "Рисунок 2 — Число сделок и итоговый результат по шести вариантам\n"
                     "функции вознаграждения (проверочная выборка)")
    print("готово")

    add_para(doc,
        "Главный вывод из итераций: физические ограничения через маску действий "
        "эффективнее штрафов в функции вознаграждения для управления поведением "
        "агента. Штраф — мягкое давление, которое агент учится нейтрализовывать. "
        "Маска — жёсткое ограничение, которое он не может обойти. Этот принцип "
        "оказался одним из ключевых практических уроков всей работы.", space_before=6)

    # -------------------------------------------------------------------------
    # 3.5 Кривые обучения (TensorBoard)
    # -------------------------------------------------------------------------
    tb = _load_tb()

    add_heading(doc, "3.5 Кривые обучения", level=2)
    add_para(doc,
        "Поведение каждого варианта награды наглядно видно на кривых обучения, "
        "записанных в TensorBoard за 400 000 шагов взаимодействия со средой. "
        "На Рисунке 3 — характерная кривая для каждой из шести итераций "
        "(представительный прогон). Метрика подобрана так, чтобы показать суть "
        "сбоя: для инвертированной награды (вариант 1) это средняя награда, "
        "которая безудержно растёт при нуле закрытых сделок — буквальная "
        "сигнатура взлома; для вариантов «пилы» (3 и 4) — число сделок за "
        "эпизод, уходящее в сотни; для штрафа (вариант 5) — средняя награда, "
        "обрушившаяся до −43 при неизменном поведении; для маски (вариант 6) — "
        "число сделок, стабилизировавшееся на здравом уровне около сорока пяти.")

    if tb:
        print("Генерирую Рисунок 3 (кривые по итерациям)...", end=" ")
        doc.add_picture(make_iteration_curves(tb), width=Cm(16))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_caption(doc, "Рисунок 3 — Кривые обучения по шести вариантам функции\n"
                         "вознаграждения (TensorBoard, представительные прогоны)")
        print("готово")
    else:
        add_figure_placeholder(doc, "Кривые обучения по шести итерациям",
            "Нет кэша TensorBoard. Выполните: python docs/thesis/extract_tb.py")

    add_para(doc,
        "Особенно показательно прямое сравнение трёх финальных вариантов — "
        "выпуклой награды, штрафа за сделку и маски действий (Рисунок 4). "
        "По числу сделок за эпизод выпуклая награда и штраф уходят в «пилу» "
        "(сотни сделок), а маска удерживает около сорока пяти. По доле скальпа "
        "(сделок с малым модулем R) выпуклая и штрафная награды стоят на "
        "единице — агент скальпит постоянно, тогда как с маской доля резко "
        "падает. По итоговому капиталу маска выходит к безубытку, а штрафы — "
        "в устойчивый минус. Это и есть главный практический результат главы: "
        "жёсткое ограничение среды управляет поведением там, где мягкий штраф "
        "бессилен.")

    if tb:
        print("Генерирую Рисунок 4 (маска против штрафов)...", end=" ")
        doc.add_picture(make_learning_curves(tb), width=Cm(16))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_caption(doc, "Рисунок 4 — Маска действий против штрафов: число сделок,\n"
                         "итоговый капитал и доля скальпа по ходу обучения")
        print("готово")
    else:
        add_figure_placeholder(doc, "Маска против штрафов")

    # -------------------------------------------------------------------------
    # 3.6 Анализ чувствительности
    # -------------------------------------------------------------------------
    add_heading(doc, "3.6 Анализ чувствительности", level=2)
    add_para(doc,
        "Чтобы отделить параметры, которые реально управляют поведением агента, "
        "от тех, что влияют лишь на численную устойчивость обучения, проведён "
        "анализ чувствительности по двум осям: по управлению риском (маска "
        "минимального удержания) и по параметру масштабирования награды "
        "(reward_scale).")

    p = doc.add_paragraph(); para_format(p, indent_first=True, space_before=4)
    r1 = p.add_run("Чувствительность к риску (маска min-hold).  "); set_font(r1, bold=True)
    r2 = p.add_run(
        "Минимальное удержание — это инструмент управления риском: он запрещает "
        "выходить из позиции в первые 30 баров, заставляя агента давать сделке "
        "развиться, а не закрывать её на первом же микродвижении. Включение маски "
        "при прочих равных снижает число сделок с сотен до сорока пяти за эпизод и "
        "поднимает итоговый капитал с устойчивого минуса к безубытку. Это самый "
        "чувствительный параметр всей системы — он меняет режим работы агента "
        "качественно, а не количественно."); set_font(r2)

    p = doc.add_paragraph(); para_format(p, indent_first=True, space_before=4)
    r1 = p.add_run("Чувствительность к параметру награды (reward_scale).  "); set_font(r1, bold=True)
    r2 = p.add_run(
        "Масштаб награды, напротив, оказался параметром численной гигиены, а не "
        "поведения. При reward_scale = 100 ошибка функции ценности (value_loss) "
        "держится на уровне тысяч — нейросеть-критик не успевает аппроксимировать "
        "столь крупные целевые значения; при reward_scale = 10 та же величина "
        "падает на два порядка, и обучение идёт ровнее. При этом итоговая политика "
        "практически не меняется: число сделок и капитал на проверке остаются теми "
        "же. Иными словами, масштаб награды нужно держать в разумных пределах ради "
        "устойчивости градиентов, но сам по себе он не делает агента прибыльным."); set_font(r2)

    if tb:
        print("Генерирую Рисунок 5 (чувствительность)...", end=" ")
        doc.add_picture(make_sensitivity_chart(tb), width=Cm(15))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_caption(doc, "Рисунок 5 — Анализ чувствительности: маска (риск) меняет "
                         "поведение,\nа reward_scale влияет лишь на устойчивость обучения")
        print("готово")
    else:
        add_figure_placeholder(doc, "Анализ чувствительности")

    add_table(doc,
        headers=["Параметр", "Значения", "Эффект на поведение", "Эффект на обучение"],
        rows=[
            ["Маска min-hold", "выкл → вкл",
             "Сделок 636 → 46; капитал 699 → 996",
             "Доля скальпа 1,0 → низкая"],
            ["reward_scale", "100 → 10",
             "Практически нет (сделки и капитал те же)",
             "value_loss ~3 100 → ~20 (×150)"],
            ["trade_penalty", "0 → 0,3",
             "Нет: поведение не изменилось",
             "Средняя награда −14 → −43 (штраф платится)"],
        ],
        col_widths=[3.2, 2.6, 5.6, 5.6])
    add_caption(doc, "Таблица 5 — Сводка анализа чувствительности")

    add_para(doc,
        "Вывод анализа чувствительности: единственный параметр, качественно "
        "меняющий поведение агента, — это физическое ограничение среды (маска). "
        "Параметры функции вознаграждения (масштаб, штраф) влияют на устойчивость "
        "обучения и на величину награды, но не способны вызвать торговое поведение, "
        "которое не подкреплено сигналом в данных. Это согласуется с главным "
        "выводом работы.", space_before=6)

    add_heading(doc, "3.7 Честные результаты и их причины", level=2)
    add_para(doc,
        "Несмотря на шесть итераций функции вознаграждения, тщательно построенную "
        "среду и 23 тщательно подобранных признака, агент так и не вышел в "
        "устойчивый плюс на проверочной выборке. Чтобы понять причину — а не просто "
        "констатировать неудачу — были проведены четыре независимых диагностических теста.")

    for num, (title, body) in enumerate([
        ("Корреляция признаков с будущим движением.",
         "Посчитана корреляция каждого из 23 признаков с будущим движением цены "
         "через 10, 30 и 60 баров. Максимальное значение по модулю — 0,05: "
         "ни уровни, ни моментум, ни объём статистически не предсказывают "
         "направление движения цены на 5-минутном горизонте."),
        ("Анализ убыточных сделок агента.",
         "86% убыточных сделок агента никогда не находились в плюсе более "
         "чем на 0,3%. Медианный максимальный плюс убыточной сделки — +0,096%. "
         "Это сигнатура плохих входов: цена шла против сразу после открытия, "
         "не давая никакого шанса на выход в безубыток."),
        ("Механический тест при нулевых комиссиях.",
         "Запущена та же стратегия, но с комиссией = 0. Результат: +0,025% за сделку — "
         "слабое, но ненулевое преимущество. Это означает: сигнал в данных есть, "
         "он просто меньше стоимости транзакции. При реальной комиссии 0,055–0,10% "
         "итог превращается в −0,030%...−0,075%."),
        ("Сравнение с трендовым ориентиром.",
         "Трендовая стратегия торгует в 10 раз реже (9 сделок за 1,5 года вместо "
         "сотен в квартал) и при этом даёт +44%. Типичное движение за одну трендовую "
         "сделку — 15–40%, комиссия — 0,11% на вход и выход. Отношение комиссии "
         "к ходу составляет 0,2–0,7%. На 5-минутном таймфрейме то же отношение "
         "составляет 25–50% — разница на два порядка."),
    ], 1):
        p = doc.add_paragraph(); para_format(p, indent_first=True, space_before=4)
        r1 = p.add_run(f"Тест {num}. {title}  "); set_font(r1, bold=True)
        r2 = p.add_run(body);                    set_font(r2)

    add_table(doc,
        headers=["Тест", "Метод", "Результат", "Вывод"],
        rows=[
            ["1", "Корреляция 23 признаков с будущим движением (горизонты 10/30/60 баров)",
             "Максимум |r| = 0,05", "Признаки не предсказывают направление"],
            ["2", "Максимум прибыли убыточных сделок агента (MFE)",
             "86% убыточных < 0,3%; медиана +0,096%", "Плохие входы: цена шла против сразу"],
            ["3", "Та же стратегия при комиссии = 0",
             "+0,025%/сделку", "Преимущество есть, но < комиссий в 2–4 раза"],
            ["4", "Сравнение с трендовым ориентиром",
             "+44% при 9 сделках, ход 15–40%/сделку", "Горизонт решает: 25–50% vs 0,2–0,7% доля комиссий"],
        ],
        col_widths=[1.2, 5.7, 4.2, 5.9])
    add_caption(doc, "Таблица 6 — Четыре диагностических теста")

    add_para(doc,
        "Четыре теста указывают на одну корневую причину: торговое преимущество "
        "на 5-минутном таймфрейме существует (~+0,025% за сделку без комиссий), "
        "но оно в 2–4 раза меньше транзакционных издержек. Никакой алгоритм и "
        "никакая функция вознаграждения не способны исправить это: нельзя оптимизировать "
        "то, чего нет. Агент честно «отказывался» торговать (вариант 2) именно потому, "
        "что без хорошего сигнала торговля убыточна — и в этом он был прав.",
        space_before=6)

    p_vyvod3 = doc.add_paragraph(); para_format(p_vyvod3, indent_first=False, space_before=10)
    r_b3 = p_vyvod3.add_run("Выводы.  "); set_font(r_b3, bold=True)
    r_t3 = p_vyvod3.add_run(
        "Трендовый ориентир доказал, что на данных есть торговое преимущество, — "
        "но только на многодневном горизонте. Механическая стратегия от уровней "
        "показала, что уровни описывают структуру рынка, но не предсказывают "
        "его направление. Шесть итераций функции вознаграждения выявили принципиальное "
        "различие между мягкими штрафами и жёсткими ограничениями среды. Итоговый "
        "вердикт: причина отсутствия прибыли — не в алгоритме, а в природе задачи: "
        "на 5-минутном таймфрейме отношение сигнала к шуму и стоимости комиссий "
        "не позволяет извлечь стабильный доход."); set_font(r_t3)

    add_page_break(doc)

    # -------------------------------------------------------------------------
    # ЗАКЛЮЧЕНИЕ
    # -------------------------------------------------------------------------
    add_heading(doc, "Заключение")
    add_para(doc,
        "В данной работе поставлена задача создания автоматизированного торгового агента "
        "на основе обучения с подкреплением для криптовалютного рынка. Пройден полный "
        "цикл: от построения честной среды симуляции до систематических экспериментов "
        "с функцией вознаграждения и диагностики полученных результатов. "
        "Ниже сформулированы ключевые выводы — как о конкретной задаче, "
        "так и о применении обучения с подкреплением в финансах в целом.")

    for num, (title, body) in enumerate([
        ("PPO — мощный инструмент, но требует правильно построенной среды.",
         "Алгоритм работал корректно: агент реагировал на изменения функции вознаграждения, "
         "физические ограничения через маску действий снизили число сделок в 63 раза и "
         "утроили долю выигрышных. Проблема была не в алгоритме. Важнейший урок: среда "
         "симуляции должна быть честной до начала любых экспериментов. Каждый признак "
         "должен вычисляться только из данных, доступных в реальном времени, а каждое "
         "правило исполнения ордеров должно быть покрыто тестом. Без этого фундамента "
         "обучение оптимизирует артефакт симулятора, а не реальное торговое поведение."),
        ("Обучение с подкреплением в финансах требует реальной стратегии на входе.",
         "Обучение с подкреплением не создаёт торговое преимущество из ничего — оно "
         "усиливает то, что уже есть в данных. Если сигнал на 5-минутном таймфрейме "
         "слабее комиссий, никакая архитектура не поможет. Продуктивный подход — "
         "использовать RL не как основную стратегию, а как уровень управления поверх "
         "уже рабочего сигнала: например, алгоритм на входе определяет благоприятный "
         "режим рынка, а RL на выходе принимает решение о размере позиции и моменте "
         "входа. Или наоборот: RL управляет структурой сделки, а детерминированный "
         "алгоритм фильтрует сигналы. Разделение ответственности важнее, "
         "чем попытка научить одну сеть «всему»."),
        ("Информативность признаков важнее их количества.",
         "Двадцать три признака на основе уровней, моментума и волатильности оказались "
         "слабо коррелированы с будущим движением цены. Возможно, более высокой "
         "предсказательной силой обладают другие источники информации: данные книги "
         "ордеров (стакан) и потока сделок (объём покупок и продаж на каждом шаге), "
         "паттерны активности крупных участников, межрыночные корреляции. Признаки "
         "на основе OHLCV являются производными от реального торгового процесса "
         "и неизбежно теряют часть информации. Следующий шаг в улучшении агента — "
         "не усложнение алгоритма, а обогащение входных данных."),
    ], 1):
        p = doc.add_paragraph(); para_format(p, indent_first=True, space_before=6)
        r1 = p.add_run(f"{num}. {title}  "); set_font(r1, bold=True)
        r2 = p.add_run(body);               set_font(r2)

    add_para(doc,
        "Отрицательный результат в науке — тоже результат. Доказательство того, что "
        "торговое преимущество на 5-минутном таймфрейме из OHLCV-признаков меньше "
        "транзакционных издержек, само по себе является научным вкладом: оно задаёт "
        "конкретный рубеж, который должна преодолеть любая следующая попытка. "
        "Построенная среда с 203 тестами, концепция эхолокации уровней с якорем "
        "и методология диагностики через четыре независимых теста остаются "
        "пригодными инструментами для дальнейших экспериментов — с другими признаками, "
        "другими таймфреймами и другими источниками данных.", space_before=6)

    add_page_break(doc)

    # -------------------------------------------------------------------------
    # СПИСОК ЛИТЕРАТУРЫ
    # -------------------------------------------------------------------------
    add_heading(doc, "Список литературы")
    refs = [
        "Sutton R.S., Barto A.G. Reinforcement Learning: An Introduction. 2nd ed. MIT Press, 2018. — 548 с.",
        "Mnih V. et al. Human-level control through deep reinforcement learning // Nature. 2015. Vol. 518. P. 529–533.",
        "Schulman J. et al. Proximal Policy Optimization Algorithms // arXiv:1707.06347. 2017.",
        "Fischler M.A., Bolles R.C. Random Sample Consensus // Communications of the ACM. 1981. Vol. 24. No. 6. P. 381–395.",
        "Jiang Z., Liang J. Cryptocurrency Portfolio Management with Deep Reinforcement Learning // arXiv:1612.01277. 2017.",
        "Liu X.Y. et al. FinRL: A Deep Reinforcement Learning Library for Automated Stock Trading // arXiv:2011.09607. 2020.",
        "Gymnasium Documentation. Farama Foundation, 2023. URL: https://gymnasium.farama.org/",
        "Stable-Baselines3 Documentation. DLR-RM, 2021. URL: https://stable-baselines3.readthedocs.io/",
        "Bybit API Documentation. Bybit, 2024. URL: https://bybit-exchange.github.io/docs/",
        "Wilder J.W. New Concepts in Technical Trading Systems. Trend Research, 1978. — 128 с.",
        "Donchian R.D. Commodity Markets, Trends and Sideways Movements // Commodity Journal. 1974. Vol. 9.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        para_format(p, indent_first=False, align="justify")
        p.paragraph_format.left_indent  = Cm(1.25)
        p.paragraph_format.first_line_indent = Cm(-1.25)
        run = p.add_run(f"{i}. {ref}")
        set_font(run, size=13)

    add_page_break(doc)

    # -------------------------------------------------------------------------
    # ПРИЛОЖЕНИЯ
    # -------------------------------------------------------------------------
    add_heading(doc, "Приложения")

    add_heading(doc, "Приложение А — Структура проекта", level=2)
    add_para(doc,
        "Репозиторий проекта MomentumBot содержит полный исходный код и 203 теста.")
    add_table(doc,
        headers=["Директория / файл", "Назначение"],
        rows=[
            ["engine/",           "Торговый движок: симулятор, детектор уровней, экстрактор признаков"],
            ["engine/rl/",        "Среда Gymnasium (TradingEnv) и конфигурация вознаграждения (RewardConfig)"],
            ["tests/",            "203 детерминированных теста корректности движка"],
            ["examples/",         "Скрипты запуска, диагностики и визуализации"],
            ["runs/rl/",          "Артефакты обучения — генерируются локально, не хранятся в репозитории"],
            ["docs/thesis/",      "Материалы курсовой работы (этот документ)"],
        ],
        col_widths=[4.5, 12.5])

    add_heading(doc, "Приложение Б — Визуализатор реплея", level=2)
    add_figure_placeholder(doc,
        "Скриншот визуализатора реплея",
        "Свечной график с нанесёнными уровнями поддержки/сопротивления и маркерами\n"
        "входов и выходов агента. Запуск: python viz/serve.py → открыть в браузере.\n"
        "Сделать скриншот и вставить сюда.")

    add_heading(doc, "Приложение В — Кривые обучения TensorBoard", level=2)
    add_figure_placeholder(doc,
        "TensorBoard: количество сделок за эпизод (custom/trades_per_ep)",
        "Запуск: tensorboard --logdir runs/rl/tb --port 6006\n"
        "Сделать скриншот вкладки custom/trades_per_ep и вставить сюда.")
    add_figure_placeholder(doc,
        "TensorBoard: итоговый капитал на проверке (custom/equity_end)",
        "Сделать скриншот вкладки custom/equity_end и вставить сюда.")

    add_heading(doc, "Приложение Г — Таблица итераций функции вознаграждения", level=2)
    add_table(doc,
        headers=["№", "Функция вознаграждения", "Сделок", "Результат"],
        rows=[
            ["1", "Инвертированная (удержание убытка вознаграждалось)", "0",    "+5 400 ед. (взлом системы)"],
            ["2", "Прирост капитала за шаг",                           "0",    "Плато «не торговать»"],
            ["3", "Прирост капитала + комиссии как штраф",             "2 919","−170%"],
            ["4", "Выпуклая R-функция (крупные сделки ценнее)",        "3 562","−40%"],
            ["5", "Штраф за открытие сделки",                          "3 268","Штраф поглощается функцией ценности"],
            ["6", "Физический запрет закрытия ≤ 30 баров (маска)",     "52",   "−6%"],
        ],
        col_widths=[1, 7.5, 2.5, 6])

    add_heading(doc, "Приложение Д — Таблица диагностических тестов", level=2)
    add_table(doc,
        headers=["Тест", "Метод", "Результат", "Вывод"],
        rows=[
            ["1. Корреляция признаков",
             "Корреляция 23 признаков с будущим движением (горизонты 10/30/60 баров)",
             "Максимум |r| = 0,05",
             "Признаки не предсказывают направление"],
            ["2. Проигрышные сделки",
             "Максимум прибыли убыточных сделок агента (MFE)",
             "86% лосеров < 0,3%; медиана MFE +0,096%",
             "Сигнатура плохих входов: цена шла против сразу"],
            ["3. Механический вход от уровня",
             "Детерминированное правило без агента",
             "−0,048%/сделку, WR 32,7%",
             "Уровни не предсказывают направление"],
            ["4. Нулевые комиссии",
             "Та же стратегия при комиссии = 0",
             "+0,025%/сделку",
             "Преимущество есть, но < комиссий в 2–4 раза"],
        ],
        col_widths=[3, 5, 3.5, 5.5])

    # -------------------------------------------------------------------------
    # Сохранить
    # -------------------------------------------------------------------------
    doc.save(str(OUT))
    print(f"\nДокумент сохранён: {OUT}")
    print("\nЧто ещё нужно сделать вручную:")
    print("  1. Приложение Б — вставить скриншот визуализатора реплея")
    print("  2. Приложение В — вставить два скриншота TensorBoard")
    print("     (tensorboard --logdir runs/rl/tb --port 6006)")
    print("  3. Таблица 1 в разделе 2.1 — заменить данные за 1 день на 10 дней с сервера")
    print("  4. Оглавление - Ссылки - Оглавление - Автоматическое")

if __name__ == "__main__":
    build()
