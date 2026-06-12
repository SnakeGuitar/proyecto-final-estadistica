from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as PdfImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "recursos"
RESULTS_DIR = ROOT / "resultados"
TABLES_DIR = RESULTS_DIR / "tablas"
FIGURES_DIR = RESULTS_DIR / "graficos"

DATASETS = {
    "45": DATA_DIR / "45.csv",
    "429": DATA_DIR / "429.csv",
}

ALPHA = 0.05
STUDENT_NAME = "Luis Donaldo Ortiz García"
COURSE_NAME = "Estadística para la Calidad de Software"
REPORT_DATE = "12 de junio de 2026"


@dataclass
class RegressionResult:
    dataset: str
    intercept: float
    slope: float
    r2: float
    rmse: float
    mae: float
    mape: float
    correlation: float
    y_hat: np.ndarray
    residuals: np.ndarray


def ensure_dirs() -> None:
    for directory in [RESULTS_DIR, TABLES_DIR, FIGURES_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def fmt(value: float, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if abs(value) >= 1000:
        return f"{value:,.2f}"
    return f"{value:.{digits}f}"


def fmt_pvalue(value: float) -> float | str:
    if value < 0.000001:
        return "<0.000001"
    return round(float(value), 6)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def data_bounds(values: np.ndarray) -> tuple[float, float]:
    lo = float(np.nanmin(values))
    hi = float(np.nanmax(values))
    if math.isclose(lo, hi):
        pad = max(1.0, abs(lo) * 0.1)
        return lo - pad, hi + pad
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    raw_step = (hi - lo) / max(1, count - 1)
    power = 10 ** math.floor(math.log10(raw_step))
    candidates = [1, 2, 2.5, 5, 10]
    step = min(candidates, key=lambda c: abs(c * power - raw_step)) * power
    start = math.ceil(lo / step) * step
    ticks = []
    value = start
    while value <= hi + step * 0.5:
        ticks.append(value)
        value += step
    return ticks[: count + 1]


def draw_axes(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    x_label: str,
    y_label: str,
    title: str,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
) -> tuple[callable, callable]:
    left, top, right, bottom = box
    font = load_font(15)
    small = load_font(12)
    title_font = load_font(20, bold=True)
    axis_color = "#343A40"
    grid_color = "#E6E9ED"

    draw.text((left, 18), title, fill="#111827", font=title_font)
    draw.line((left, bottom, right, bottom), fill=axis_color, width=2)
    draw.line((left, top, left, bottom), fill=axis_color, width=2)

    def sx(x: float) -> float:
        return left + (x - x_range[0]) / (x_range[1] - x_range[0]) * (right - left)

    def sy(y: float) -> float:
        return bottom - (y - y_range[0]) / (y_range[1] - y_range[0]) * (bottom - top)

    for tick in nice_ticks(*x_range):
        x = sx(tick)
        draw.line((x, top, x, bottom), fill=grid_color, width=1)
        draw.line((x, bottom, x, bottom + 5), fill=axis_color, width=1)
        label = f"{tick:,.0f}" if abs(tick) >= 10 else f"{tick:.1f}"
        draw.text((x - 18, bottom + 8), label, fill="#4B5563", font=small)

    for tick in nice_ticks(*y_range):
        y = sy(tick)
        draw.line((left, y, right, y), fill=grid_color, width=1)
        draw.line((left - 5, y, left, y), fill=axis_color, width=1)
        label = f"{tick:,.0f}" if abs(tick) >= 10 else f"{tick:.1f}"
        draw.text((10, y - 7), label, fill="#4B5563", font=small)

    draw.text(((left + right) // 2 - 55, bottom + 44), x_label, fill="#111827", font=font)
    draw.text((left - 64, top - 26), y_label, fill="#111827", font=font)
    return sx, sy


def save_histogram(values: np.ndarray, path: Path, title: str, x_label: str) -> None:
    width, height = 920, 560
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    values = values[~np.isnan(values)]
    bins = max(6, int(math.sqrt(len(values))))
    counts, edges = np.histogram(values, bins=bins)
    x_range = data_bounds(values)
    y_range = (0, max(counts) * 1.18)
    sx, sy = draw_axes(draw, (86, 62, 875, 470), x_label, "Frecuencia", title, x_range, y_range)

    for count, left_edge, right_edge in zip(counts, edges[:-1], edges[1:]):
        x0, x1 = sx(float(left_edge)), sx(float(right_edge))
        y0 = sy(float(count))
        draw.rectangle((x0 + 2, y0, x1 - 2, sy(0)), fill="#5B8DEF", outline="#2F5AA8")

    img.save(path)


def save_boxplot(values: np.ndarray, path: Path, title: str, x_label: str) -> None:
    width, height = 920, 340
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    values = values[~np.isnan(values)]
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    whisker_low = float(np.min(values[values >= low_fence]))
    whisker_high = float(np.max(values[values <= high_fence]))
    outliers = values[(values < low_fence) | (values > high_fence)]

    x_range = data_bounds(values)
    sx, _ = draw_axes(draw, (86, 70, 875, 230), x_label, "", title, x_range, (0, 1))
    y = 150
    box_top, box_bottom = 112, 188
    draw.line((sx(whisker_low), y, sx(q1), y), fill="#334155", width=3)
    draw.line((sx(q3), y, sx(whisker_high), y), fill="#334155", width=3)
    draw.line((sx(whisker_low), y - 24, sx(whisker_low), y + 24), fill="#334155", width=3)
    draw.line((sx(whisker_high), y - 24, sx(whisker_high), y + 24), fill="#334155", width=3)
    draw.rectangle((sx(q1), box_top, sx(q3), box_bottom), fill="#BFD7FF", outline="#2F5AA8", width=3)
    draw.line((sx(median), box_top, sx(median), box_bottom), fill="#B91C1C", width=3)
    for value in outliers:
        x = sx(float(value))
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#E85D75", outline="#9F1239")
    img.save(path)


def save_scatter(
    x: np.ndarray,
    y: np.ndarray,
    path: Path,
    title: str,
    x_label: str,
    y_label: str,
    regression: RegressionResult | None = None,
) -> None:
    width, height = 920, 560
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    x_range = data_bounds(x)
    y_range = data_bounds(y)
    sx, sy = draw_axes(draw, (86, 62, 875, 470), x_label, y_label, title, x_range, y_range)
    for xi, yi in zip(x, y):
        px, py = sx(float(xi)), sy(float(yi))
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill="#3763B5", outline="#1D3C7A")
    if regression:
        x0, x1 = x_range
        y0 = regression.intercept + regression.slope * x0
        y1 = regression.intercept + regression.slope * x1
        draw.line((sx(x0), sy(y0), sx(x1), sy(y1)), fill="#D9480F", width=3)
    img.save(path)


def save_residual_plot(y_hat: np.ndarray, residuals: np.ndarray, path: Path, title: str) -> None:
    width, height = 920, 560
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    x_range = data_bounds(y_hat)
    y_range = data_bounds(residuals)
    sx, sy = draw_axes(
        draw,
        (86, 62, 875, 470),
        "Valores ajustados",
        "Residuo",
        title,
        x_range,
        y_range,
    )
    zero_y = sy(0)
    draw.line((86, zero_y, 875, zero_y), fill="#D9480F", width=2)
    for xi, yi in zip(y_hat, residuals):
        px, py = sx(float(xi)), sy(float(yi))
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill="#3763B5", outline="#1D3C7A")
    img.save(path)


def save_qq_plot(residuals: np.ndarray, path: Path, title: str) -> None:
    width, height = 920, 560
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    residuals = np.sort(residuals)
    n = len(residuals)
    nd = NormalDist()
    theoretical = np.array([nd.inv_cdf((i - 0.5) / n) for i in range(1, n + 1)])
    x_range = data_bounds(theoretical)
    y_range = data_bounds(residuals)
    sx, sy = draw_axes(draw, (86, 62, 875, 470), "Cuantiles teoricos", "Residuos", title, x_range, y_range)
    qx1, qx3 = np.percentile(theoretical, [25, 75])
    qy1, qy3 = np.percentile(residuals, [25, 75])
    slope = (qy3 - qy1) / (qx3 - qx1)
    intercept = qy1 - slope * qx1
    x0, x1 = x_range
    draw.line((sx(x0), sy(intercept + slope * x0), sx(x1), sy(intercept + slope * x1)), fill="#D9480F", width=3)
    for xi, yi in zip(theoretical, residuals):
        px, py = sx(float(xi)), sy(float(yi))
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill="#3763B5", outline="#1D3C7A")
    img.save(path)


def descriptive_stats(dataset: str, df: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    labels = {"FSM": "Tamano funcional NESMA (FSM)", "Effort": "Esfuerzo (horas-hombre)"}
    for col in ["FSM", "Effort"]:
        s = df[col].dropna()
        rows.append(
            {
                "Dataset": dataset,
                "Variable": labels[col],
                "N": int(s.count()),
                "Media": round(float(s.mean()), 4),
                "Mediana": round(float(s.median()), 4),
                "Desv. est.": round(float(s.std(ddof=1)), 4),
                "Min": round(float(s.min()), 4),
                "Q1": round(float(s.quantile(0.25)), 4),
                "Q3": round(float(s.quantile(0.75)), 4),
                "Max": round(float(s.max()), 4),
            }
        )
    return rows


def fit_regression(dataset: str, df: pd.DataFrame) -> RegressionResult:
    x = df["FSM"].to_numpy(dtype=float)
    y = df["Effort"].to_numpy(dtype=float)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2))
    intercept = y_mean - slope * x_mean
    y_hat = intercept + slope * x
    residuals = y - y_hat
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r2 = 1 - ss_res / ss_tot
    rmse = math.sqrt(float(np.mean(residuals**2)))
    mae = float(np.mean(np.abs(residuals)))
    mape = float(np.mean(np.abs(residuals / y)) * 100)
    correlation = float(np.corrcoef(x, y)[0, 1])
    return RegressionResult(dataset, intercept, slope, r2, rmse, mae, mape, correlation, y_hat, residuals)


def normal_cdf(value: float) -> float:
    return 0.5 * (1 + math.erf(value / math.sqrt(2)))


def ks_pvalue(d_stat: float, n: int) -> float:
    if n <= 0:
        return float("nan")
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d_stat
    total = 0.0
    for k in range(1, 101):
        total += (-1) ** (k - 1) * math.exp(-2 * (k**2) * (lam**2))
    return max(0.0, min(1.0, 2 * total))


def normality_tests(dataset: str, residuals: np.ndarray) -> list[dict[str, object]]:
    residuals = residuals.astype(float)
    n = len(residuals)
    centered = residuals - np.mean(residuals)
    std = float(np.std(residuals, ddof=1))
    m2 = float(np.mean(centered**2))
    m3 = float(np.mean(centered**3))
    m4 = float(np.mean(centered**4))
    skew = m3 / (m2 ** 1.5)
    kurtosis = m4 / (m2**2)
    jb = n / 6 * (skew**2 + ((kurtosis - 3) ** 2) / 4)
    jb_p = math.exp(-jb / 2)

    z = np.sort((residuals - np.mean(residuals)) / std)
    nd = NormalDist()
    cdf_values = np.array([nd.cdf(float(v)) for v in z])
    i = np.arange(1, n + 1)
    d_plus = np.max(i / n - cdf_values)
    d_minus = np.max(cdf_values - (i - 1) / n)
    ks = float(max(d_plus, d_minus))
    ks_p = ks_pvalue(ks, n)

    return [
        {
            "Dataset": dataset,
            "Prueba": "Jarque-Bera",
            "H0": "Los residuales siguen una distribucion normal",
            "H1": "Los residuales no siguen una distribucion normal",
            "Estadistico": round(jb, 6),
            "p-valor": round(jb_p, 6),
            "Decision": "No rechazar H0" if jb_p >= ALPHA else "Rechazar H0",
            "Interpretacion": "Compatible con normalidad" if jb_p >= ALPHA else "Evidencia contra normalidad",
        },
        {
            "Dataset": dataset,
            "Prueba": "Kolmogorov-Smirnov aprox.",
            "H0": "Los residuales estandarizados siguen una distribucion normal",
            "H1": "Los residuales estandarizados no siguen una distribucion normal",
            "Estadistico": round(ks, 6),
            "p-valor": round(ks_p, 6),
            "Decision": "No rechazar H0" if ks_p >= ALPHA else "Rechazar H0",
            "Interpretacion": "Compatible con normalidad" if ks_p >= ALPHA else "Evidencia contra normalidad",
        },
    ]


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = (i + j + 2) / 2
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def mann_whitney(abs_a: np.ndarray, abs_b: np.ndarray) -> dict[str, object]:
    n1, n2 = len(abs_a), len(abs_b)
    combined = np.concatenate([abs_a, abs_b])
    ranks = rankdata(combined)
    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - n1 * (n1 + 1) / 2
    u2 = n1 * n2 - u1
    u = min(u1, u2)
    mean_u = n1 * n2 / 2
    sd_u = math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    z = (u - mean_u + 0.5) / sd_u
    p = 2 * min(normal_cdf(z), 1 - normal_cdf(z))
    return {
        "Prueba": "Mann-Whitney U",
        "Variable comparada": "Errores absolutos de prediccion",
        "Estadistico": round(float(u), 6),
        "p-valor": fmt_pvalue(float(max(0, min(1, p)))),
        "Decision": "No rechazar H0" if p >= ALPHA else "Rechazar H0",
        "Nota": "Alternativa no parametrica para dos muestras independientes; Friedman requiere diseno pareado.",
    }


def betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-300
    qab = a + b
    qap = a + 1
    qam = a - 1
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * betacf(a, b, x) / a
    return 1 - bt * betacf(b, a, 1 - x) / b


def anova_one_way(abs_a: np.ndarray, abs_b: np.ndarray) -> dict[str, object]:
    groups = [abs_a, abs_b]
    all_values = np.concatenate(groups)
    grand_mean = float(np.mean(all_values))
    ss_between = sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in groups)
    ss_within = sum(float(np.sum((g - np.mean(g)) ** 2)) for g in groups)
    df_between = len(groups) - 1
    df_within = len(all_values) - len(groups)
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within
    f_stat = ms_between / ms_within
    x = (df_between * f_stat) / (df_between * f_stat + df_within)
    cdf = regularized_beta(x, df_between / 2, df_within / 2)
    p = 1 - cdf
    return {
        "Prueba": "ANOVA de una via",
        "Variable comparada": "Errores absolutos de prediccion",
        "Estadistico": round(float(f_stat), 6),
        "p-valor": fmt_pvalue(float(max(0, min(1, p)))),
        "Decision": "No rechazar H0" if p >= ALPHA else "Rechazar H0",
        "Nota": "Comparacion parametrica entre los errores absolutos de ambos datasets.",
    }


def build_markdown(
    descriptive_rows: list[dict[str, object]],
    regression_rows: list[dict[str, object]],
    normality_rows: list[dict[str, object]],
    comparison_row: dict[str, object],
) -> str:
    def md_table(rows: list[dict[str, object]]) -> str:
        headers = list(rows[0].keys())
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in rows:
            lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
        return "\n".join(lines)

    lines = [
        "# Proyecto Final: Estimacion de Esfuerzo de Software",
        "",
        f"**Nombre:** {STUDENT_NAME}",
        "",
        f"**Asignatura:** {COURSE_NAME}",
        "",
        f"**Fecha:** {REPORT_DATE}",
        "",
        "## Introduccion",
        "",
        "Este reporte presenta el analisis exploratorio, modelado predictivo y evaluacion estadistica de dos conjuntos de datos NESMA. La variable independiente es el tamano funcional medido en puntos de funcion NESMA (FSM) y la variable dependiente es el esfuerzo de desarrollo medido en horas-hombre.",
        "",
        "## Fase I: Analisis Exploratorio de Datos",
        "",
        "### Tabla 1: Estadisticos descriptivos",
        "",
        md_table(descriptive_rows),
        "",
        "Para cada conjunto de datos se generaron histogramas, diagramas de caja y graficos de dispersion con linea de tendencia. Las figuras se encuentran en la carpeta `resultados/graficos`.",
        "",
        "En el dataset `45`, los valores de `FSM` y `Effort` muestran una relacion positiva fuerte. La dispersion de los puntos es relativamente ordenada y la linea de tendencia representa bien el comportamiento general. Los boxplots permiten observar que existen valores altos, pero estos no rompen de forma grave el patron lineal.",
        "",
        "En el dataset `429`, tambien existe una relacion positiva clara entre tamano funcional y esfuerzo, aunque la dispersion es mayor. Esto es esperable porque el conjunto contiene muchas mas observaciones y, por lo tanto, refleja una variedad mas amplia de proyectos. En este caso, los histogramas y boxplots sugieren mayor variabilidad y presencia de casos extremos, especialmente en el esfuerzo.",
        "",
        "En conjunto, el analisis exploratorio confirma que `FSM` es una variable relevante para explicar `Effort`, pero tambien muestra que la relacion no es perfectamente uniforme en todos los proyectos.",
        "",
        "## Fase II: Modelado mediante Regresion Lineal",
        "",
        "### Tabla 2: Resultados de regresion lineal simple",
        "",
        md_table(regression_rows),
        "",
        "El modelo estimado para cada dataset sigue la forma: `Esfuerzo = beta0 + beta1(FSM)`. Tambien se generaron graficos de residuos, histogramas de residuos y graficos Q-Q para revisar patrones, heterocedasticidad y normalidad.",
        "",
        "Para el dataset `45`, la ecuacion estimada fue `Effort = 13.9527 + 0.5959(FSM)`. Esto significa que, por cada punto adicional de `FSM`, el esfuerzo estimado aumenta aproximadamente 0.596 horas-hombre. El `R2 = 0.8648` indica que el modelo explica cerca del 86.48% de la variabilidad del esfuerzo, por lo que el ajuste es alto.",
        "",
        "Para el dataset `429`, la ecuacion estimada fue `Effort = 415.1543 + 2.4755(FSM)`. En este caso, cada punto adicional de `FSM` se asocia con un aumento aproximado de 2.476 horas-hombre. El `R2 = 0.8090` tambien representa un buen ajuste, aunque menor que en el dataset `45`.",
        "",
        "Los graficos de residuos ayudan a distinguir si el error del modelo se comporta de forma aleatoria o si presenta patrones. En el dataset `45`, los residuos se ven mas equilibrados alrededor de cero. En el dataset `429`, los errores son mas amplios, lo cual sugiere que el modelo lineal captura la tendencia general, pero no toda la variabilidad del esfuerzo.",
        "",
        "## Fase III: Evaluacion Estadistica de Modelos",
        "",
        "### Tabla 3: Pruebas de normalidad sobre residuales",
        "",
        md_table(normality_rows),
        "",
        "### Tabla 4: Comparacion del rendimiento",
        "",
        md_table([comparison_row]),
        "",
        "La decision entre una prueba parametrica y una no parametrica se realizo con base en los resultados de normalidad. Cuando la normalidad no se sostiene para ambos modelos, se usa una alternativa no parametrica adecuada al diseno de dos muestras independientes.",
        "",
        "En el dataset `45`, las dos pruebas de normalidad no rechazaron la hipotesis nula, por lo que sus residuos pueden considerarse compatibles con una distribucion normal al nivel de significancia de 0.05. Esto respalda que el modelo lineal tiene un comportamiento estadistico razonable para este conjunto.",
        "",
        "En el dataset `429`, tanto Jarque-Bera como Kolmogorov-Smirnov rechazaron la normalidad de los residuos. Esto indica que los errores no se distribuyen de forma normal y que probablemente existen valores extremos, asimetria o patrones no capturados por una regresion lineal simple.",
        "",
        "Debido a que no se cumple normalidad en ambos modelos, no se uso ANOVA como comparacion principal. Tampoco se aplico Friedman porque esa prueba requiere un diseno pareado. En su lugar, se utilizo Mann-Whitney U como alternativa no parametrica para comparar los errores absolutos de dos muestras independientes. El p-valor menor a 0.000001 indica que existen diferencias estadisticamente significativas entre el rendimiento de ambos modelos.",
        "",
        "## Fase IV: Analisis Critico e Interpretacion",
        "",
        "### 4.1 Tendencia general del modelo",
        "",
        "En los dos datasets se nota una relacion positiva entre `FSM` y `Effort`: cuando aumenta el tamano funcional del software, tambien tiende a aumentar el esfuerzo. Esto tiene sentido dentro del contexto de estimacion de esfuerzo, porque un sistema mas grande normalmente requiere mas horas de desarrollo.",
        "",
        "El dataset `45` dio un ajuste mas alto (`R2 = 0.8648`) y una correlacion fuerte (`r = 0.9299`). A simple vista, este conjunto parece mas ordenado y la regresion lineal se adapta mejor a los datos. Tambien puede influir que sea una muestra mas pequena, porque con menos observaciones es mas facil que el conjunto se vea mas uniforme.",
        "",
        "En el dataset `429`, el ajuste baja un poco (`R2 = 0.8090`), pero sigue siendo bueno. Esta disminucion no significa que el modelo sea malo, sino que al tener mas datos se refleja mejor la variabilidad real de los proyectos. Es decir, el conjunto grande parece estar mas estabilizado y muestra casos mas diversos, por lo que la linea de regresion ya no queda tan pegada a todos los puntos.",
        "",
        "### 4.2 Sobreestimacion y subestimacion del esfuerzo",
        "",
        "| Dataset | Casos de sobreestimacion | Casos de subestimacion | Condiciones observadas |",
        "|---|---:|---:|---|",
        "| 45 | 22 | 23 | Errores casi balanceados alrededor de cero |",
        "| 429 | 242 | 187 | Mayor tendencia a sobreestimar el esfuerzo |",
        "",
        "**Interpretacion**",
        "",
        "En el dataset `45`, el modelo esta bastante equilibrado: sobreestima en 22 casos y subestima en 23. Esto indica que no hay una tendencia clara a fallar siempre hacia el mismo lado.",
        "",
        "En el dataset `429`, el modelo sobreestima mas veces de las que subestima. Esto puede pasar porque la regresion lineal intenta resumir muchos proyectos distintos con una sola linea. Al haber mas variacion, algunos proyectos reales quedan por debajo de lo que el modelo espera.",
        "",
        "### 4.3 Patrones sistematicos en los errores",
        "",
        "| Aspecto evaluado | Dataset 45 | Dataset 429 |",
        "|---|---|---|",
        "| Linealidad | Adecuada | Adecuada, aunque con mas dispersion |",
        "| Homocedasticidad | Mas estable | Posible variacion en los errores |",
        "| Normalidad de residuos | Compatible con normalidad | No compatible con normalidad |",
        "| Presencia de valores atipicos | Menor presencia | Mayor presencia probable |",
        "",
        "**Interpretacion**",
        "",
        "Los residuos del dataset `45` se comportan de forma mas estable y las pruebas de normalidad no rechazan la hipotesis nula. En cambio, en el dataset `429` las pruebas si rechazan normalidad. Esto refuerza la idea de que el conjunto grande contiene mas variacion y posiblemente algunos valores extremos o patrones que una regresion lineal simple no alcanza a explicar por completo.",
        "",
        "### 4.4 Relacion entre complejidad del modelo y ganancia predictiva",
        "",
        "La regresion lineal simple funciona bien como primer modelo porque es facil de interpretar y logra explicar una parte importante del esfuerzo en ambos datasets. Sin embargo, el dataset `429` muestra que el esfuerzo no depende solo del tamano funcional. Tambien podrian influir otros factores como experiencia del equipo, tecnologia, complejidad del sistema o forma de trabajo.",
        "",
        "Por eso, para el dataset grande podria valer la pena probar modelos mas complejos, siempre comparando si la mejora realmente justifica perder simplicidad. La regresion lineal sigue siendo util como modelo base, pero no necesariamente captura toda la realidad del esfuerzo de desarrollo.",
        "",
        "### 4.5 Sintesis de la Fase IV",
        "",
        "En resumen, el tamano funcional NESMA si es un buen predictor del esfuerzo, pero no explica todo por si solo. El dataset `45` muestra un ajuste mas alto y residuos mas estables, mientras que el dataset `429`, al ser mas grande y diverso, presenta un comportamiento mas realista y con mas dispersion. Por eso el modelo lineal sigue siendo valido como referencia, aunque en conjuntos mas grandes puede ser necesario considerar otros factores o modelos adicionales.",
        "",
        "## Fase V: Conclusiones",
        "",
        "A partir del analisis realizado, se puede concluir que el tamano funcional NESMA (`FSM`) tiene una relacion clara y positiva con el esfuerzo de desarrollo (`Effort`). En ambos datasets, la correlacion fue alta y los modelos de regresion lineal lograron explicar una parte importante de la variabilidad del esfuerzo, lo que confirma que `FSM` es una variable util para realizar estimaciones iniciales.",
        "",
        "El dataset `45` presento el mejor ajuste relativo, con un `R2 = 0.8648` y residuos compatibles con normalidad. Esto indica que, para ese conjunto, la regresion lineal simple representa adecuadamente la relacion entre tamano funcional y esfuerzo. Ademas, los casos de sobreestimacion y subestimacion quedaron practicamente equilibrados, por lo que no se observo un sesgo fuerte del modelo hacia un lado.",
        "",
        "El dataset `429` tambien mostro una relacion lineal fuerte, aunque con un ajuste menor (`R2 = 0.8090`) y errores mas grandes. Este comportamiento parece deberse a que el conjunto grande contiene mas variabilidad real entre proyectos. Al incluir mas observaciones, aparecen casos mas diversos y posibles valores atipicos, lo cual hace que la regresion lineal siga siendo util, pero menos precisa que en el conjunto pequeno.",
        "",
        "Las pruebas de normalidad reforzaron esta diferencia entre datasets. Mientras que los residuos del dataset `45` fueron compatibles con normalidad, los del dataset `429` no lo fueron. Por esa razon, la comparacion del rendimiento se realizo mediante una prueba no parametrica. El resultado indico diferencias estadisticamente significativas entre los errores de ambos modelos.",
        "",
        "En general, la regresion lineal simple funciona como un buen modelo base para estimar esfuerzo a partir de NESMA, especialmente por su facilidad de interpretacion. Sin embargo, los resultados tambien muestran que el esfuerzo de desarrollo no depende unicamente del tamano funcional. En datasets mas grandes y variados, seria conveniente considerar variables adicionales o modelos mas flexibles para capturar mejor la complejidad real de los proyectos de software.",
        "",
    ]
    return "\n".join(lines)


def para(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text.replace("&", "&amp;"), style)


def table_cell(value: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(value)), style)


def add_table(
    story: list,
    rows: list[dict[str, object]],
    max_rows: int | None = None,
    col_widths: list[float] | None = None,
    font_size: int = 7,
) -> None:
    rows = rows[:max_rows] if max_rows else rows
    headers = list(rows[0].keys())
    header_style = ParagraphStyle(
        name=f"TableHeader{font_size}",
        fontName="Helvetica-Bold",
        fontSize=font_size,
        leading=font_size + 2,
        textColor=colors.white,
    )
    body_style = ParagraphStyle(
        name=f"TableBody{font_size}",
        fontName="Helvetica",
        fontSize=font_size,
        leading=font_size + 2,
        textColor=colors.black,
    )
    data = [[table_cell(header, header_style) for header in headers]]
    for row in rows:
        data.append([table_cell(row.get(h, ""), body_style) for h in headers])
    table = Table(data, repeatRows=1, colWidths=col_widths)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C8D1DA")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F8FA")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 0.18 * inch))


def add_image(story: list, path: Path, caption: str, body_style: ParagraphStyle) -> None:
    story.append(PdfImage(str(path), width=6.5 * inch, height=3.95 * inch))
    story.append(para(f"<b>{caption}</b>", body_style))
    story.append(Spacer(1, 0.18 * inch))


def build_pdf(
    descriptive_rows: list[dict[str, object]],
    regression_rows: list[dict[str, object]],
    normality_rows: list[dict[str, object]],
    comparison_row: dict[str, object],
) -> None:
    pdf_path = RESULTS_DIR / "reporte_final.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=10))
    styles["Title"].fontSize = 21
    styles["Heading1"].textColor = colors.HexColor("#1F4E79")
    styles["Heading2"].textColor = colors.HexColor("#2F5AA8")

    story = [
        Paragraph("Proyecto Final: Estimacion de Esfuerzo de Software", styles["Title"]),
        Spacer(1, 0.25 * inch),
        para(f"<b>Nombre:</b> {STUDENT_NAME}", styles["BodyText"]),
        para(f"<b>Asignatura:</b> {COURSE_NAME}", styles["BodyText"]),
        para(f"<b>Fecha:</b> {REPORT_DATE}", styles["BodyText"]),
        Spacer(1, 0.35 * inch),
        para(
            "Reporte tecnico basado en dos conjuntos de datos NESMA. X corresponde al tamano funcional FSM y Y al esfuerzo de desarrollo en horas-hombre.",
            styles["BodyText"],
        ),
        PageBreak(),
    ]

    story.append(Paragraph("Fase I: Analisis Exploratorio de Datos", styles["Heading1"]))
    story.append(para("Tabla 1: Estadisticos descriptivos de FSM y Effort.", styles["BodyText"]))
    add_table(
        story,
        descriptive_rows,
        col_widths=[0.55 * inch, 1.55 * inch, 0.35 * inch, 0.65 * inch, 0.65 * inch, 0.65 * inch, 0.55 * inch, 0.55 * inch, 0.55 * inch, 0.55 * inch],
        font_size=6,
    )
    for dataset in DATASETS:
        add_image(story, FIGURES_DIR / f"{dataset}_hist_fsm.png", f"Figura: Histograma de FSM - Dataset {dataset}.", styles["Small"])
        add_image(story, FIGURES_DIR / f"{dataset}_hist_effort.png", f"Figura: Histograma de esfuerzo - Dataset {dataset}.", styles["Small"])
        add_image(story, FIGURES_DIR / f"{dataset}_box_fsm.png", f"Figura: Boxplot de FSM - Dataset {dataset}.", styles["Small"])
        add_image(story, FIGURES_DIR / f"{dataset}_box_effort.png", f"Figura: Boxplot de esfuerzo - Dataset {dataset}.", styles["Small"])
        add_image(story, FIGURES_DIR / f"{dataset}_scatter.png", f"Figura: Dispersion FSM vs esfuerzo - Dataset {dataset}.", styles["Small"])
    story.append(Paragraph("Interpretacion de la Fase I", styles["Heading2"]))
    phase1_paragraphs = [
        "En el dataset 45, los valores de FSM y Effort muestran una relacion positiva fuerte. La dispersion de los puntos es relativamente ordenada y la linea de tendencia representa bien el comportamiento general. Los boxplots permiten observar valores altos, pero estos no rompen de forma grave el patron lineal.",
        "En el dataset 429, tambien existe una relacion positiva clara entre tamano funcional y esfuerzo, aunque la dispersion es mayor. Esto es esperable porque el conjunto contiene muchas mas observaciones y refleja una variedad mas amplia de proyectos. Los histogramas y boxplots sugieren mayor variabilidad y presencia de casos extremos, especialmente en el esfuerzo.",
        "En conjunto, el analisis exploratorio confirma que FSM es una variable relevante para explicar Effort, pero tambien muestra que la relacion no es perfectamente uniforme en todos los proyectos.",
    ]
    for paragraph in phase1_paragraphs:
        story.append(para(paragraph, styles["BodyText"]))
        story.append(Spacer(1, 0.1 * inch))

    story.append(PageBreak())
    story.append(Paragraph("Fase II: Modelado mediante Regresion Lineal", styles["Heading1"]))
    story.append(para("Tabla 2: Ecuacion, R2 y metricas globales de rendimiento.", styles["BodyText"]))
    add_table(
        story,
        regression_rows,
        col_widths=[0.55 * inch, 2.05 * inch, 0.8 * inch, 0.55 * inch, 0.75 * inch, 0.7 * inch, 0.75 * inch],
        font_size=6,
    )
    for dataset in DATASETS:
        add_image(story, FIGURES_DIR / f"{dataset}_residuos_ajustados.png", f"Figura: Residuos vs valores ajustados - Dataset {dataset}.", styles["Small"])
        add_image(story, FIGURES_DIR / f"{dataset}_hist_residuos.png", f"Figura: Histograma de residuos - Dataset {dataset}.", styles["Small"])
        add_image(story, FIGURES_DIR / f"{dataset}_qq_residuos.png", f"Figura: Q-Q plot de residuos - Dataset {dataset}.", styles["Small"])
    story.append(Paragraph("Interpretacion de la Fase II", styles["Heading2"]))
    phase2_paragraphs = [
        "Para el dataset 45, la ecuacion estimada fue Effort = 13.9527 + 0.5959(FSM). Esto significa que, por cada punto adicional de FSM, el esfuerzo estimado aumenta aproximadamente 0.596 horas-hombre. El R2 = 0.8648 indica que el modelo explica cerca del 86.48% de la variabilidad del esfuerzo.",
        "Para el dataset 429, la ecuacion estimada fue Effort = 415.1543 + 2.4755(FSM). En este caso, cada punto adicional de FSM se asocia con un aumento aproximado de 2.476 horas-hombre. El R2 = 0.8090 tambien representa un buen ajuste, aunque menor que en el dataset 45.",
        "Los graficos de residuos ayudan a distinguir si el error del modelo se comporta de forma aleatoria o si presenta patrones. En el dataset 45, los residuos se ven mas equilibrados alrededor de cero. En el dataset 429, los errores son mas amplios, lo cual sugiere que el modelo lineal captura la tendencia general, pero no toda la variabilidad del esfuerzo.",
    ]
    for paragraph in phase2_paragraphs:
        story.append(para(paragraph, styles["BodyText"]))
        story.append(Spacer(1, 0.1 * inch))

    story.append(PageBreak())
    story.append(Paragraph("Fase III: Evaluacion Estadistica de Modelos", styles["Heading1"]))
    story.append(para("<b>Hipotesis para las pruebas de normalidad</b>", styles["BodyText"]))
    story.append(
        para(
            "Jarque-Bera: H0 = los residuales siguen una distribucion normal; H1 = los residuales no siguen una distribucion normal.",
            styles["Small"],
        )
    )
    story.append(
        para(
            "Kolmogorov-Smirnov aprox.: H0 = los residuales estandarizados siguen una distribucion normal; H1 = los residuales estandarizados no siguen una distribucion normal.",
            styles["Small"],
        )
    )
    story.append(Spacer(1, 0.08 * inch))
    story.append(para("Tabla 3: Pruebas de normalidad aplicadas a los residuales.", styles["BodyText"]))
    normality_pdf_rows = [
        {
            "Dataset": row["Dataset"],
            "Prueba": row["Prueba"],
            "Estadistico": row["Estadistico"],
            "p-valor": row["p-valor"],
            "Decision": row["Decision"],
            "Interpretacion": row["Interpretacion"],
        }
        for row in normality_rows
    ]
    add_table(
        story,
        normality_pdf_rows,
        col_widths=[0.55 * inch, 1.55 * inch, 0.8 * inch, 0.75 * inch, 1.1 * inch, 1.35 * inch],
        font_size=7,
    )
    story.append(para("Tabla 4: Comparacion del rendimiento predictivo.", styles["BodyText"]))
    comparison_pdf_row = {
        "Prueba": comparison_row["Prueba"],
        "Variable comparada": comparison_row["Variable comparada"],
        "Estadistico": comparison_row["Estadistico"],
        "p-valor": comparison_row["p-valor"],
        "Decision": comparison_row["Decision"],
    }
    add_table(
        story,
        [comparison_pdf_row],
        col_widths=[1.35 * inch, 2.05 * inch, 0.8 * inch, 0.75 * inch, 1.1 * inch],
        font_size=7,
    )
    story.append(para(f"<b>Criterio de seleccion:</b> {comparison_row['Criterio de seleccion']}", styles["Small"]))
    story.append(para(f"<b>Nota:</b> {comparison_row['Nota']}", styles["Small"]))
    story.append(
        para(
            "Cuando la normalidad no se sostiene, se emplea una alternativa no parametrica coherente con dos muestras independientes.",
            styles["BodyText"],
        )
    )
    story.append(Paragraph("Interpretacion de la Fase III", styles["Heading2"]))
    phase3_paragraphs = [
        "En el dataset 45, las dos pruebas de normalidad no rechazaron la hipotesis nula, por lo que sus residuos pueden considerarse compatibles con una distribucion normal al nivel de significancia de 0.05. Esto respalda que el modelo lineal tiene un comportamiento estadistico razonable para este conjunto.",
        "En el dataset 429, tanto Jarque-Bera como Kolmogorov-Smirnov rechazaron la normalidad de los residuos. Esto indica que los errores no se distribuyen de forma normal y que probablemente existen valores extremos, asimetria o patrones no capturados por una regresion lineal simple.",
        "Debido a que no se cumple normalidad en ambos modelos, no se uso ANOVA como comparacion principal. Tampoco se aplico Friedman porque esa prueba requiere un diseno pareado. En su lugar, se utilizo Mann-Whitney U como alternativa no parametrica para comparar los errores absolutos de dos muestras independientes. El p-valor menor a 0.000001 indica diferencias estadisticamente significativas entre el rendimiento de ambos modelos.",
    ]
    for paragraph in phase3_paragraphs:
        story.append(para(paragraph, styles["BodyText"]))
        story.append(Spacer(1, 0.1 * inch))

    story.append(PageBreak())
    story.append(Paragraph("Fase IV: Analisis Critico e Interpretacion", styles["Heading1"]))
    phase4_items = [
        (
            "4.1 Tendencia general del modelo",
            "En los dos datasets se nota una relacion positiva entre FSM y Effort: cuando aumenta el tamano funcional del software, tambien tiende a aumentar el esfuerzo. El dataset 45 dio un ajuste mas alto (R2 = 0.8648) y una correlacion fuerte (r = 0.9299), por lo que la regresion lineal se adapta mejor a ese conjunto. En el dataset 429, el ajuste baja un poco (R2 = 0.8090), pero sigue siendo bueno. Esta disminucion no significa que el modelo sea malo, sino que al tener mas datos se refleja mejor la variabilidad real de los proyectos.",
        ),
        (
            "4.2 Sobreestimacion y subestimacion del esfuerzo",
            "En el dataset 45, el modelo esta casi equilibrado: sobreestima en 22 casos y subestima en 23. En el dataset 429, sobreestima en 242 casos y subestima en 187, por lo que hay una tendencia mayor a predecir esfuerzos por encima del valor real. Esto puede ocurrir porque la regresion lineal resume muchos proyectos distintos con una sola linea.",
        ),
        (
            "4.3 Patrones sistematicos en los errores",
            "Los residuos del dataset 45 se comportan de forma mas estable y las pruebas de normalidad no rechazan la hipotesis nula. En cambio, en el dataset 429 las pruebas si rechazan normalidad. Esto sugiere que el conjunto grande contiene mas variacion y posiblemente algunos valores extremos o patrones que la regresion lineal simple no explica por completo.",
        ),
        (
            "4.4 Complejidad del modelo y ganancia predictiva",
            "La regresion lineal simple funciona bien como primer modelo porque es facil de interpretar y explica una parte importante del esfuerzo. Sin embargo, el dataset 429 muestra que el esfuerzo no depende solo del tamano funcional. Tambien podrian influir otros factores como experiencia del equipo, tecnologia, complejidad del sistema o forma de trabajo. Por eso, para el conjunto grande podria valer la pena probar modelos mas complejos, siempre revisando si la mejora justifica perder simplicidad.",
        ),
        (
            "4.5 Sintesis de la Fase IV",
            "En resumen, el tamano funcional NESMA si es un buen predictor del esfuerzo, pero no explica todo por si solo. El dataset 45 muestra un ajuste mas alto y residuos mas estables, mientras que el dataset 429, al ser mas grande y diverso, presenta un comportamiento mas realista y con mas dispersion. Por eso el modelo lineal sirve como referencia, aunque en conjuntos mas grandes puede ser necesario considerar otros factores o modelos adicionales.",
        ),
    ]
    for title, prompt in phase4_items:
        story.append(Paragraph(title, styles["Heading2"]))
        story.append(para(prompt, styles["BodyText"]))
        story.append(Spacer(1, 0.22 * inch))

    story.append(Paragraph("Fase V: Conclusiones", styles["Heading1"]))
    conclusion_paragraphs = [
        "A partir del analisis realizado, se puede concluir que el tamano funcional NESMA (FSM) tiene una relacion clara y positiva con el esfuerzo de desarrollo (Effort). En ambos datasets, la correlacion fue alta y los modelos de regresion lineal lograron explicar una parte importante de la variabilidad del esfuerzo, lo que confirma que FSM es una variable util para realizar estimaciones iniciales.",
        "El dataset 45 presento el mejor ajuste relativo, con un R2 = 0.8648 y residuos compatibles con normalidad. Esto indica que, para ese conjunto, la regresion lineal simple representa adecuadamente la relacion entre tamano funcional y esfuerzo. Ademas, los casos de sobreestimacion y subestimacion quedaron practicamente equilibrados, por lo que no se observo un sesgo fuerte del modelo hacia un lado.",
        "El dataset 429 tambien mostro una relacion lineal fuerte, aunque con un ajuste menor (R2 = 0.8090) y errores mas grandes. Este comportamiento parece deberse a que el conjunto grande contiene mas variabilidad real entre proyectos. Al incluir mas observaciones, aparecen casos mas diversos y posibles valores atipicos, lo cual hace que la regresion lineal siga siendo util, pero menos precisa que en el conjunto pequeno.",
        "Las pruebas de normalidad reforzaron esta diferencia entre datasets. Mientras que los residuos del dataset 45 fueron compatibles con normalidad, los del dataset 429 no lo fueron. Por esa razon, la comparacion del rendimiento se realizo mediante una prueba no parametrica. El resultado indico diferencias estadisticamente significativas entre los errores de ambos modelos.",
        "En general, la regresion lineal simple funciona como un buen modelo base para estimar esfuerzo a partir de NESMA, especialmente por su facilidad de interpretacion. Sin embargo, los resultados tambien muestran que el esfuerzo de desarrollo no depende unicamente del tamano funcional. En datasets mas grandes y variados, seria conveniente considerar variables adicionales o modelos mas flexibles para capturar mejor la complejidad real de los proyectos de software.",
    ]
    for paragraph in conclusion_paragraphs:
        story.append(para(paragraph, styles["BodyText"]))
        story.append(Spacer(1, 0.12 * inch))
    doc.build(story)


def main() -> None:
    ensure_dirs()
    descriptive_rows: list[dict[str, object]] = []
    regression_rows: list[dict[str, object]] = []
    normality_rows: list[dict[str, object]] = []
    residuals_by_dataset: dict[str, np.ndarray] = {}
    summary: dict[str, object] = {}

    for dataset, path in DATASETS.items():
        df = pd.read_csv(path)
        if list(df.columns) != ["FSM", "Effort"]:
            raise ValueError(f"{path.name} debe contener las columnas FSM y Effort")
        df = df[["FSM", "Effort"]].dropna()
        descriptive_rows.extend(descriptive_stats(dataset, df))
        regression = fit_regression(dataset, df)
        residuals_by_dataset[dataset] = regression.residuals
        regression_rows.append(
            {
                "Dataset": dataset,
                "Ecuacion": f"Effort = {regression.intercept:.4f} + {regression.slope:.4f}(FSM)",
                "Correlacion r": round(regression.correlation, 6),
                "R2": round(regression.r2, 6),
                "RMSE": round(regression.rmse, 4),
                "MAE": round(regression.mae, 4),
                "MAPE (%)": round(regression.mape, 4),
            }
        )
        normality_rows.extend(normality_tests(dataset, regression.residuals))

        x = df["FSM"].to_numpy(dtype=float)
        y = df["Effort"].to_numpy(dtype=float)
        save_histogram(x, FIGURES_DIR / f"{dataset}_hist_fsm.png", f"Histograma de FSM - Dataset {dataset}", "FSM")
        save_histogram(y, FIGURES_DIR / f"{dataset}_hist_effort.png", f"Histograma de esfuerzo - Dataset {dataset}", "Esfuerzo")
        save_boxplot(x, FIGURES_DIR / f"{dataset}_box_fsm.png", f"Boxplot de FSM - Dataset {dataset}", "FSM")
        save_boxplot(y, FIGURES_DIR / f"{dataset}_box_effort.png", f"Boxplot de esfuerzo - Dataset {dataset}", "Esfuerzo")
        save_scatter(x, y, FIGURES_DIR / f"{dataset}_scatter.png", f"FSM vs esfuerzo - Dataset {dataset}", "FSM", "Esfuerzo", regression)
        save_residual_plot(regression.y_hat, regression.residuals, FIGURES_DIR / f"{dataset}_residuos_ajustados.png", f"Residuos vs ajustados - Dataset {dataset}")
        save_histogram(regression.residuals, FIGURES_DIR / f"{dataset}_hist_residuos.png", f"Histograma de residuos - Dataset {dataset}", "Residuo")
        save_qq_plot(regression.residuals, FIGURES_DIR / f"{dataset}_qq_residuos.png", f"Q-Q plot de residuos - Dataset {dataset}")

        over = int(np.sum(regression.residuals < 0))
        under = int(np.sum(regression.residuals > 0))
        summary[dataset] = {
            "n": int(len(df)),
            "correlation": regression.correlation,
            "r2": regression.r2,
            "rmse": regression.rmse,
            "mae": regression.mae,
            "overestimation_cases": over,
            "underestimation_cases": under,
        }

    normality_ok = all(row["p-valor"] >= ALPHA for row in normality_rows)
    abs_45 = np.abs(residuals_by_dataset["45"])
    abs_429 = np.abs(residuals_by_dataset["429"])
    if normality_ok:
        comparison_row = anova_one_way(abs_45, abs_429)
    else:
        comparison_row = mann_whitney(abs_45, abs_429)
    comparison_row["Criterio de seleccion"] = "Normalidad aceptada" if normality_ok else "Normalidad no aceptada en al menos una prueba"

    write_csv(TABLES_DIR / "estadisticos_descriptivos.csv", descriptive_rows)
    write_csv(TABLES_DIR / "regresion_lineal.csv", regression_rows)
    write_csv(TABLES_DIR / "pruebas_normalidad.csv", normality_rows)
    write_csv(TABLES_DIR / "comparacion_modelos.csv", [comparison_row])
    (RESULTS_DIR / "resumen_resultados.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_md = build_markdown(descriptive_rows, regression_rows, normality_rows, comparison_row)
    (RESULTS_DIR / "reporte_final.md").write_text(report_md, encoding="utf-8")
    build_pdf(descriptive_rows, regression_rows, normality_rows, comparison_row)
    print(f"Analisis terminado. Resultados en: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
