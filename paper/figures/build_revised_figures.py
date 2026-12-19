from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
COLORS = {
    "navy": "#25364A",
    "blue": "#DDEAF4",
    "green": "#D9EAD3",
    "yellow": "#FFF2CC",
    "gray": "#F2F4F5",
    "line": "#596879",
    "red": "#F4CCCC",
}


def font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def wrapped(draw, xy, text, fnt, width, fill, align="center", spacing=8):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=fnt)[2] <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    x, y = xy
    line_height = fnt.size + spacing
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=fnt)
        line_width = bbox[2] - bbox[0]
        line_x = x if align == "left" else x + (width - line_width) / 2
        draw.text((line_x, y), line, font=fnt, fill=fill)
        y += line_height


def box(draw, xy, text, fnt, fill, outline=COLORS["line"], radius=18, pad=24):
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=fill, outline=outline, width=3)
    wrapped(draw, (x0 + pad, y0 + pad), text, fnt, x1 - x0 - 2 * pad, COLORS["navy"], spacing=10)


def arrow(draw, start, end, width=5, head=22):
    draw.line((start, end), fill=COLORS["line"], width=width)
    x0, y0 = start
    x1, y1 = end
    if abs(x1 - x0) > abs(y1 - y0):
        direction = 1 if x1 > x0 else -1
        points = [(x1, y1), (x1 - direction * head, y1 - head), (x1 - direction * head, y1 + head)]
    else:
        direction = 1 if y1 > y0 else -1
        points = [(x1, y1), (x1 - head, y1 - direction * head), (x1 + head, y1 - direction * head)]
    draw.polygon(points, fill=COLORS["line"])


def pipeline():
    w, h = 2400, 1500
    image = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(image)
    title = font(46, True)
    normal = font(38)
    small = font(34)

    box(draw, (850, 60, 1550, 230), "TempCompass\n1,580 questions • 410 video variants", title, COLORS["blue"])
    box(draw, (850, 300, 1550, 450), "12 fixed midpoint timestamps", normal, COLORS["blue"])
    box(draw, (1660, 300, 2290, 450), "Question + ordered choices", normal, COLORS["blue"])
    arrow(draw, (1200, 230), (1200, 300))
    arrow(draw, (1550, 145), (1810, 300))

    box(draw, (80, 580, 700, 760), "A\n12 whole frames", normal, COLORS["green"])
    box(draw, (800, 580, 1480, 760), "B\n12 whole frames + 48 crops", normal, COLORS["green"])
    box(draw, (1580, 580, 2320, 760), "C′\n12 higher-resolution whole frames", normal, COLORS["green"])
    box(draw, (290, 870, 970, 1030), "S\nsingle middle frame", normal, COLORS["yellow"])
    box(draw, (1090, 870, 1770, 1030), "T\ntext only", normal, COLORS["yellow"])

    for x in (390, 1140, 1950):
        arrow(draw, (1200, 450), (x, 580))
    for x in (390, 1140, 1950):
        arrow(draw, (x + 300, 760), (1200, 1120))
    arrow(draw, (700, 950), (1100, 1120))
    arrow(draw, (1430, 1030), (1250, 1120))
    box(draw, (800, 1120, 1600, 1270), "Qwen2.5-VL-7B-Instruct\nfrozen model • BF16 • A100", normal, COLORS["gray"])
    arrow(draw, (1200, 1270), (1200, 1320))
    box(draw, (800, 1320, 1600, 1400), "Multiple-choice prediction", normal, COLORS["gray"])
    arrow(draw, (1200, 1400), (1200, 1430))
    box(draw, (580, 1430, 1820, 1490), "Evaluation • accuracy • tokens • latency • VRAM • paired tests • contrast pairs", small, COLORS["gray"])

    image.save(ROOT / "pipeline_revised.png", dpi=(300, 300))


def input_configs():
    w, h = 2400, 1200
    image = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(image)
    title = font(44, True)
    normal = font(36)
    small = font(30)
    panels = [
        (80, "A • Whole frames", "12 whole frames\n392 × 224\n1,344 visual tokens", COLORS["green"]),
        (850, "B • Whole frames + crops", "12 whole frames\n+ 48 spatial crops\n2,688 visual tokens", COLORS["blue"]),
        (1620, "C′ • Higher resolution", "12 high-resolution frames\n560 × 308\n2,640 visual tokens", COLORS["yellow"]),
    ]
    for x, heading, body, fill in panels:
        box(draw, (x, 80, x + 700, 1120), heading + "\n\n" + body, normal, fill)
        draw.rounded_rectangle((x + 110, 330, x + 590, 620), radius=16, outline=COLORS["line"], fill="white", width=3)
        draw.rectangle((x + 150, 370, x + 550, 570), outline=COLORS["line"], fill="#E8EEF3", width=3)
        if "crops" in heading:
            for i in range(4):
                cx = x + 170 + (i % 2) * 190
                cy = 390 + (i // 2) * 100
                draw.rectangle((cx, cy, cx + 170, cy + 80), outline=COLORS["line"], fill="#F7F9FA", width=2)
        draw.text((x + 160, 700), "Landscape configuration", font=small, fill=COLORS["navy"])
    image.save(ROOT / "input_configurations_revised.png", dpi=(300, 300))


def contrast_pair():
    w, h = 1800, 900
    image = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(image)
    title = font(38, True)
    normal = font(32)
    small = font(28)
    box(draw, (520, 40, 1280, 170), "Shared question and answer options\nGround truth used for evaluation only", title, COLORS["gray"])
    box(draw, (80, 230, 820, 690), "Original video\nClosed → Open\n\nGround truth: A\nFrom closed to open", normal, COLORS["green"])
    box(draw, (980, 230, 1720, 690), "Reversed video\nOpen → Closed\n\nGround truth: D\nFrom open to closed", normal, COLORS["yellow"])
    arrow(draw, (820, 460), (950, 460))
    box(draw, (540, 730, 1260, 860), "Pair correct only when both variants are answered correctly", normal, COLORS["gray"])
    image.save(ROOT / "contrast_pair_revised.png", dpi=(300, 300))


def qualitative_error():
    w, h = 1800, 900
    image = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(image)
    title = font(38, True)
    normal = font(32)
    box(draw, (510, 30, 1290, 150), "Attribute Change • Video ID 1077575504", title, COLORS["gray"])
    box(draw, (70, 210, 820, 620), "Original\nGround truth: B — Growing\n\nA / B / C′ predictions: B", normal, COLORS["green"])
    box(draw, (980, 210, 1730, 620), "Reversed\nGround truth: D — Disappearing\n\nA / B / C′ predictions: B", normal, COLORS["yellow"])
    arrow(draw, (820, 420), (980, 420))
    box(draw, (410, 690, 1390, 850), "Same predicted label after reversal\nIndividual accuracy: 50% • Pair accuracy: 0%", normal, COLORS["red"])
    image.save(ROOT / "qualitative_error_revised.png", dpi=(300, 300))


def main():
    pipeline()
    input_configs()
    contrast_pair()
    qualitative_error()


if __name__ == "__main__":
    main()
