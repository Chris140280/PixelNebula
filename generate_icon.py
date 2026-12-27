#!/usr/bin/env python3
"""
Erstellt das PixelNebula Icon direkt mit PIL.
Design: Nebula-Hintergrund mit gestapelten Bildern und Sternen.
"""

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

SCRIPT_DIR = Path(__file__).parent.absolute()
ASSETS_DIR = SCRIPT_DIR / "assets"
ASSETS_DIR.mkdir(exist_ok=True)

SIZES = [16, 32, 48, 64, 128, 256, 512]


def lerp(a, b, t):
    return int(a + (b - a) * t)


def create_icon(size: int) -> Image.Image:
    """Erstellt das Icon in gewünschter Größe"""
    scale = size / 512.0
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx, cy = size // 2, size // 2
    outer_r = int(240 * scale)

    # === Hintergrund: Radialer Verlauf (dunkles Blau/Lila) ===
    for r in range(outer_r, 0, -2):
        t = r / outer_r
        # Innen heller (#1a1a3e), außen dunkler (#050515)
        if t < 0.6:
            tt = t / 0.6
            cr = lerp(0x1a, 0x0d, tt)
            cg = lerp(0x1a, 0x0d, tt)
            cb = lerp(0x3e, 0x2b, tt)
        else:
            tt = (t - 0.6) / 0.4
            cr = lerp(0x0d, 0x05, tt)
            cg = lerp(0x0d, 0x05, tt)
            cb = lerp(0x2b, 0x15, tt)
        draw.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            fill=(cr, cg, cb, 255)
        )

    # === Nebula Wolken (weich gezeichnet auf separater Ebene) ===
    nebula = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ndraw = ImageDraw.Draw(nebula)

    # Pinke Nebula (oben links)
    nx, ny = int(180 * scale), int(200 * scale)
    nrx, nry = int(140 * scale), int(100 * scale)
    for i in range(20, 0, -1):
        t = i / 20.0
        alpha = int(80 * (1 - t) * 0.8)
        rx = int(nrx * t)
        ry = int(nry * t)
        ndraw.ellipse([nx - rx, ny - ry, nx + rx, ny + ry],
                      fill=(255, 110, 199, alpha))

    # Cyan Nebula (unten rechts)
    nx, ny = int(340 * scale), int(300 * scale)
    nrx, nry = int(120 * scale), int(90 * scale)
    for i in range(20, 0, -1):
        t = i / 20.0
        alpha = int(70 * (1 - t) * 0.7)
        rx = int(nrx * t)
        ry = int(nry * t)
        ndraw.ellipse([nx - rx, ny - ry, nx + rx, ny + ry],
                      fill=(77, 216, 255, alpha))

    # Goldene Nebula (oben mitte)
    nx, ny = int(300 * scale), int(160 * scale)
    nrx, nry = int(80 * scale), int(60 * scale)
    for i in range(15, 0, -1):
        t = i / 15.0
        alpha = int(50 * (1 - t) * 0.5)
        rx = int(nrx * t)
        ry = int(nry * t)
        ndraw.ellipse([nx - rx, ny - ry, nx + rx, ny + ry],
                      fill=(255, 215, 0, alpha))

    nebula = nebula.filter(ImageFilter.GaussianBlur(radius=max(2, int(15 * scale))))
    img = Image.alpha_composite(img, nebula)
    draw = ImageDraw.Draw(img)

    # === Außenring ===
    ring_w = max(1, int(4 * scale))
    draw.ellipse(
        [cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r],
        outline=(45, 45, 94, 255),
        width=ring_w
    )

    # Innerer subtiler Ring
    inner_r = int(220 * scale)
    draw.ellipse(
        [cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r],
        outline=(77, 216, 255, 50),
        width=max(1, int(1 * scale))
    )

    # === Gestapelte Bilder (Stacking Symbol) ===
    stack_cx = cx
    stack_cy = int(280 * scale)
    rect_w = int(160 * scale)
    rect_h = int(100 * scale)
    corner_r = max(2, int(8 * scale))

    # Untere Ebene (cyan, gedreht -vereinfacht als versetzt)
    offset = int(15 * scale)
    draw.rounded_rectangle(
        [stack_cx - rect_w // 2 - offset, stack_cy - rect_h // 2 + offset,
         stack_cx + rect_w // 2 - offset, stack_cy + rect_h // 2 + offset],
        radius=corner_r,
        outline=(77, 216, 255, 100),
        width=max(1, int(2 * scale))
    )

    # Mittlere Ebene (lila)
    draw.rounded_rectangle(
        [stack_cx - rect_w // 2 + offset // 2, stack_cy - rect_h // 2 + offset // 3,
         stack_cx + rect_w // 2 + offset // 2, stack_cy + rect_h // 2 + offset // 3],
        radius=corner_r,
        outline=(200, 75, 216, 150),
        width=max(1, int(2 * scale))
    )

    # Obere Ebene (Hauptbild mit Verlaufs-Rand)
    top_left = (stack_cx - rect_w // 2, stack_cy - rect_h // 2)
    bot_right = (stack_cx + rect_w // 2, stack_cy + rect_h // 2)

    # Dunkler Füllung
    draw.rounded_rectangle(
        [top_left[0], top_left[1], bot_right[0], bot_right[1]],
        radius=corner_r,
        fill=(13, 13, 43, 255),
    )

    # Verlaufs-Rand (cyan -> pink)
    steps = 50
    for i in range(steps):
        t = i / steps
        r = lerp(77, 255, t)
        g = lerp(216, 110, t)
        b = lerp(255, 199, t)
        x0 = lerp(top_left[0], bot_right[0], i / steps)
        x1 = lerp(top_left[0], bot_right[0], (i + 1) / steps)
        # Vereinfacht: zeichne Rechteck-Rand in Segmenten
    # Einfacherer Ansatz: zwei farbige Bögen
    border_w = max(2, int(4 * scale))
    draw.rounded_rectangle(
        [top_left[0], top_left[1], bot_right[0], bot_right[1]],
        radius=corner_r,
        outline=(77, 216, 255, 255),
        width=border_w
    )
    # Pinke Akzent-Ecke
    draw.arc(
        [top_left[0], top_left[1], bot_right[0], bot_right[1]],
        start=0, end=90,
        fill=(255, 110, 199, 255),
        width=border_w
    )

    # === Sterne im Hauptbild ===
    def draw_star(d, x, y, r, color=(255, 255, 255, 255), glow=True):
        if glow and r > 2:
            # Glow-Effekt
            glow_r = int(r * 2.5)
            for gr in range(glow_r, r, -1):
                alpha = int(100 * (1 - (gr - r) / (glow_r - r)))
                d.ellipse([x - gr, y - gr, x + gr, y + gr],
                          fill=(color[0], color[1], color[2], alpha))
        d.ellipse([x - r, y - r, x + r, y + r], fill=color)

    star_positions = [
        (-40, 30, 3), (20, 50, 4), (50, 25, 2.5),
        (-10, 65, 2), (60, 60, 3)
    ]
    for sx, sy, sr in star_positions:
        px = stack_cx + int(sx * scale)
        py = stack_cy + int(sy * scale)
        pr = max(1, int(sr * scale))
        draw_star(draw, px, py, pr)

    # Fadenkreuz um einen Stern
    cross_x = stack_cx + int(20 * scale)
    cross_y = stack_cy + int(50 * scale)
    cross_r = max(4, int(12 * scale))
    cross_color = (77, 216, 255, 200)
    draw.ellipse([cross_x - cross_r, cross_y - cross_r,
                  cross_x + cross_r, cross_y + cross_r],
                 outline=cross_color, width=max(1, int(1.5 * scale)))
    tick = max(2, int(4 * scale))
    gap = max(2, int(4 * scale))
    lw = max(1, int(1.5 * scale))
    # Oben
    draw.line([cross_x, cross_y - cross_r - gap, cross_x, cross_y - cross_r + tick],
              fill=cross_color, width=lw)
    # Unten
    draw.line([cross_x, cross_y + cross_r - tick, cross_x, cross_y + cross_r + gap],
              fill=cross_color, width=lw)
    # Links
    draw.line([cross_x - cross_r - gap, cross_y, cross_x - cross_r + tick, cross_y],
              fill=cross_color, width=lw)
    # Rechts
    draw.line([cross_x + cross_r - tick, cross_y, cross_x + cross_r + gap, cross_y],
              fill=cross_color, width=lw)

    # === Großer Hauptstern (4-zackig) oben ===
    big_x, big_y = cx, int(130 * scale)
    big_r = int(35 * scale)
    inner_r = int(8 * scale)

    # Glow
    for gr in range(big_r * 2, big_r, -2):
        alpha = int(60 * (1 - (gr - big_r) / big_r))
        draw.ellipse([big_x - gr, big_y - gr, big_x + gr, big_y + gr],
                     fill=(255, 255, 255, alpha))

    # 4-Zacken Stern
    points = []
    for i in range(8):
        angle = math.pi / 4 * i - math.pi / 2
        r = big_r if i % 2 == 0 else inner_r
        px = big_x + r * math.cos(angle)
        py = big_y + r * math.sin(angle)
        points.append((px, py))
    draw.polygon(points, fill=(255, 255, 255, 255))
    draw.ellipse([big_x - inner_r // 2, big_y - inner_r // 2,
                  big_x + inner_r // 2, big_y + inner_r // 2],
                 fill=(255, 255, 255, 255))

    # === Kleinere 4-zackige Sterne ===
    small_stars = [
        (120, 100, 12), (380, 180, 10), (150, 380, 8), (400, 350, 8)
    ]
    for sx, sy, sr in small_stars:
        px, py = int(sx * scale), int(sy * scale)
        pr = max(2, int(sr * scale))
        iir = max(1, pr // 3)
        pts = []
        for i in range(8):
            angle = math.pi / 4 * i - math.pi / 2
            r = pr if i % 2 == 0 else iir
            pts.append((px + r * math.cos(angle), py + r * math.sin(angle)))
        # Glow
        if pr > 3:
            for gr in range(pr * 2, pr, -1):
                alpha = int(50 * (1 - (gr - pr) / pr))
                draw.ellipse([px - gr, py - gr, px + gr, py + gr],
                             fill=(255, 255, 255, alpha))
        draw.polygon(pts, fill=(255, 255, 255, 255))

    # === Runde Sterne ===
    round_stars = [
        (90, 200, 3, True), (420, 120, 2.5, True), (80, 320, 2, False),
        (440, 280, 3, True), (200, 80, 2, False), (320, 420, 2.5, True),
        (100, 420, 2, False), (420, 420, 2, False), (160, 150, 1.5, False),
        (360, 100, 2, False), (50, 250, 2, False),
        (130, 280, 1, False), (380, 280, 1, False), (200, 450, 1, False),
        (300, 60, 1, False), (450, 180, 1, False), (70, 150, 1, False),
    ]
    for sx, sy, sr, glow in round_stars:
        px, py = int(sx * scale), int(sy * scale)
        pr = max(1, int(sr * scale))
        if glow and pr >= 2:
            for gr in range(pr * 3, pr, -1):
                alpha = int(80 * (1 - (gr - pr) / (pr * 2)))
                draw.ellipse([px - gr, py - gr, px + gr, py + gr],
                             fill=(255, 255, 255, alpha))
        draw.ellipse([px - pr, py - pr, px + pr, py + pr],
                     fill=(255, 255, 255, 255))

    return img


def main():
    print("PixelNebula Icon Generator")
    print("=" * 40)

    images = {}
    for size in SIZES:
        print(f"  Erstelle {size}x{size}...")
        img = create_icon(size)
        images[size] = img

        # Einzelnes PNG speichern
        png_path = ASSETS_DIR / f"PixelNebula_{size}.png"
        img.save(png_path, "PNG")
        print(f"    -> {png_path.name}")

    # ICO Datei erstellen (16, 32, 48, 64, 128, 256)
    ico_sizes = [16, 32, 48, 64, 128, 256]
    ico_images = [images[s] for s in ico_sizes if s in images]

    ico_path = ASSETS_DIR / "PixelNebula.ico"
    print(f"\nErstelle ICO: {ico_path}")
    images[256].save(
        ico_path,
        format="ICO",
        sizes=[(s, s) for s in ico_sizes],
        append_images=[images[s] for s in ico_sizes if s != 256],
    )

    # Auch große PNG für Store/Website
    images[512].save(ASSETS_DIR / "PixelNebula_512.png", "PNG")

    print(f"\nFertig!")
    print(f"  ICO: {ico_path}")
    print(f"  Größen: {', '.join(f'{s}px' for s in ico_sizes)}")


if __name__ == "__main__":
    main()
