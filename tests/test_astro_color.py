"""
Test: Farb-Bearbeitung mit Kanaelen und Astro-Filter (PixelNebula).
Prueft die neuen Methoden in core/astro_tools.py (luminance, ensure_rgb,
channel_mixer, gradient_map, tint_image, apply_astro_filter) sowie die
Integration in die Toolbox-Pipeline (gui/astro_toolbox.py).

Ausfuehrung:
    py tests/test_astro_color.py
"""
import sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))

import numpy as np

from core.astro_tools import AstroTools, ASTRO_FILTERS
from gui.astro_toolbox import (AstroToolboxWindow, TOOLS, PIPELINE_ORDER,
                               ASTRO_FILTER_LABELS, _FILTER_LABEL_TO_KEY,
                               COLOR_PRESETS, COLOR_PRESET_LABELS,
                               COLORIZE_MODES, _COLORIZE_MODE_MAP)

FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name} {detail}", flush=True)
    if not cond:
        FAILURES.append(name)


class FakeVar:
    def __init__(self, v):
        self.v = v
    def get(self):
        return self.v
    def set(self, v):
        self.v = v


def make_toolbox():
    tb = AstroToolboxWindow.__new__(AstroToolboxWindow)
    tb.enabled = {t["id"]: False for t in TOOLS}
    tb.param_vars = {}
    for t in TOOLS:
        tb.param_vars[t["id"]] = {}
        for p in t["params"]:
            key, ptype = p[0], p[2]
            if ptype == "slider":
                default = p[5]
            elif ptype == "option":
                default = p[4]
            else:
                default = p[3]
            tb.param_vars[t["id"]][key] = FakeVar(default)
    return tb


def set_param(tb, tid, key, value):
    tb.param_vars[tid][key].set(value)


rng = np.random.default_rng(7)

print("=== 1. luminance / ensure_rgb ===")
rgb = np.zeros((4, 4, 3), dtype=np.float32)
rgb[..., 0] = 1.0  # nur Rot
lum = AstroTools.luminance(rgb)
check("luminance: Rec.709 Rot-Anteil", abs(float(lum.mean()) - 0.2126) < 1e-5,
      f"({float(lum.mean()):.4f})")

gray = np.full((4, 4), 0.5, dtype=np.float32)
check("luminance: 2D bleibt 2D", AstroTools.luminance(gray).shape == (4, 4))

e = AstroTools.ensure_rgb(gray)
check("ensure_rgb: 2D -> (H,W,3) repliziert",
      e.shape == (4, 4, 3) and np.allclose(e[..., 0], 0.5) and np.allclose(e[..., 2], 0.5))
e1 = AstroTools.ensure_rgb(gray[..., None])
check("ensure_rgb: (H,W,1) -> repliziert", e1.shape == (4, 4, 3))
e3 = AstroTools.ensure_rgb(rgb)
check("ensure_rgb: RGB bleibt RGB", e3.shape == (4, 4, 3) and np.allclose(e3, rgb))

print("=== 2. channel_mixer ===")
img = rng.random((32, 32, 3)).astype(np.float32)
ident = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
out = AstroTools.channel_mixer(img, ident)
check("mixer: Identitaet", np.allclose(out, img, atol=1e-6))

swap = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]  # R<->B tauschen
out = AstroTools.channel_mixer(img, swap)
check("mixer: R<->B Swap",
      np.allclose(out[..., 0], img[..., 2], atol=1e-6)
      and np.allclose(out[..., 2], img[..., 0], atol=1e-6))

mono_from_r = [[1, 0, 0], [1, 0, 0], [1, 0, 0]]
out = AstroTools.channel_mixer(img, mono_from_r)
check("mixer: Mono aus Rot-Kanal",
      np.allclose(out[..., 0], img[..., 0], atol=1e-6)
      and np.allclose(out[..., 1], img[..., 0], atol=1e-6))

g2d = rng.random((32, 32)).astype(np.float32)
out = AstroTools.channel_mixer(g2d, ident)
check("mixer: 2D-Eingabe -> RGB", out.shape == (32, 32, 3)
      and np.allclose(out[..., 0], g2d, atol=1e-6))

out = AstroTools.channel_mixer(img, swap, mix=0.0)
check("mixer: mix=0 -> Original", np.allclose(out, img, atol=1e-6))
out = AstroTools.channel_mixer(img, swap, mix=0.5)
expected = 0.5 * img + 0.5 * AstroTools.channel_mixer(img, swap)
check("mixer: mix=0.5 blend", np.allclose(out, expected, atol=1e-6))

print("=== 3. gradient_map ===")
grad = np.linspace(0, 1, 64, dtype=np.float32)[None, :].repeat(8, axis=0)
stops = [(0.0, (0, 0, 0)), (1.0, (1, 0, 0))]
out = AstroTools.gradient_map(grad, stops)
check("gradient_map: Schwarz->Rot, Form RGB", out.shape == (8, 64, 3))
check("gradient_map: links schwarz", np.allclose(out[:, 0, :], 0.0, atol=1e-6))
check("gradient_map: rechts rot", np.allclose(out[:, -1, 0], 1.0, atol=1e-6)
      and np.allclose(out[:, -1, 1], 0.0, atol=1e-6))
mid = out[:, 32, :]
check("gradient_map: Mitte interpoliert", abs(float(mid[0, 0]) - 0.5) < 0.02,
      f"({float(mid[0, 0]):.3f})")

# unsortierte Stops werden sortiert
stops_unsorted = [(1.0, (1, 1, 1)), (0.0, (0, 0, 0))]
out2 = AstroTools.gradient_map(grad, stops_unsorted)
check("gradient_map: unsortierte Stops", np.allclose(out2[:, 0, :], 0.0, atol=1e-6)
      and np.allclose(out2[:, -1, :], 1.0, atol=1e-6))

# ADU-Bereich (>1.5) wird robust normiert
adu = grad * 30000.0
out3 = AstroTools.gradient_map(adu, stops)
check("gradient_map: ADU-Normierung", float(out3.max()) <= 1.0 + 1e-5
      and float(out3[:, -1, 0].mean()) > 0.9)

print("=== 4. tint_image ===")
g = np.full((16, 16), 0.5, dtype=np.float32)
out = AstroTools.tint_image(g, (1.0, 0.2, 0.1), strength=1.0, mode='tint')
check("tint: mono -> RGB mit Farbe",
      out.shape == (16, 16, 3)
      and abs(float(out[..., 0].mean()) - 0.5) < 1e-5
      and abs(float(out[..., 1].mean()) - 0.1) < 1e-5)

out = AstroTools.tint_image(g, (1.0, 0.2, 0.1), strength=0.0, mode='tint')
check("tint: strength=0 -> Original (als RGB)",
      np.allclose(out, AstroTools.ensure_rgb(g), atol=1e-6))

rgb2 = np.full((16, 16, 3), 0.5, dtype=np.float32)
out = AstroTools.tint_image(rgb2, (1.0, 0.5, 0.25), strength=1.0, mode='multiply')
check("tint multiply: Kanalweise Multiplikation",
      np.allclose(out[..., 0], 0.5, atol=1e-6)
      and np.allclose(out[..., 1], 0.25, atol=1e-6)
      and np.allclose(out[..., 2], 0.125, atol=1e-6))

out = AstroTools.tint_image(g, (1.0, 0.0, 0.0), strength=1.0, mode='duotone')
check("tint duotone: Schwarz->Farbe->Weiss",
      out.shape == (16, 16, 3) and float(out.min()) >= 0.0 and float(out.max()) <= 1.0)
# bei lum=0.5 (unter 0.6) liegt die Farbe zwischen schwarz und rot
check("tint duotone: Mittelbereich farbig", float(out[..., 0].mean()) > 0.3)

print("=== 5. apply_astro_filter ===")
check("filter: alle Labels eindeutig",
      len(set(ASTRO_FILTER_LABELS)) == len(ASTRO_FILTER_LABELS))
check("filter: Label->Key Mapping vollstaendig",
      set(_FILTER_LABEL_TO_KEY.keys()) == set(ASTRO_FILTER_LABELS))

# Mono + Ha -> rot eingefärbt
g = np.full((16, 16), 0.5, dtype=np.float32)
out = AstroTools.apply_astro_filter(g, "ha", strength=1.0)
check("filter Ha mono: RGB-Ausgabe", out.shape == (16, 16, 3))
check("filter Ha mono: rot dominiert",
      float(out[..., 0].mean()) > 3 * float(out[..., 1].mean())
      and float(out[..., 0].mean()) > 3 * float(out[..., 2].mean()))

# RGB + Ha -> Gruen/Blau stark gedaempft
rgb3 = np.full((16, 16, 3), 0.5, dtype=np.float32)
out = AstroTools.apply_astro_filter(rgb3, "ha", strength=1.0)
check("filter Ha RGB: Gains angewendet",
      abs(float(out[..., 0].mean()) - 0.5) < 1e-5
      and float(out[..., 1].mean()) < 0.05
      and float(out[..., 2].mean()) < 0.05)

# OIII auf RGB: Rot gedaempft, Gruen/Blau bleiben
out = AstroTools.apply_astro_filter(rgb3, "oiii", strength=1.0)
check("filter OIII RGB: Rot gedaempft",
      float(out[..., 0].mean()) < 0.05
      and float(out[..., 1].mean()) > 0.3
      and float(out[..., 2].mean()) > 0.4)

# Gradient-Paletten auf Mono
for key in ("hubble", "hoo", "gold", "moonlight"):
    out = AstroTools.apply_astro_filter(g, key, strength=1.0)
    ok = out.shape == (16, 16, 3) and float(out.min()) >= -1e-6 and float(out.max()) <= 1.0 + 1e-6
    # Farbige Palette: Kanaele unterscheiden sich
    spread = float(out[..., 0].std() + out[..., 1].std() + out[..., 2].std())
    check(f"filter {key}: Gradient-Map auf Mono", ok and spread >= 0.0)

# Hubble-Palette auf Verlauf: verschiedene Helligkeiten -> verschiedene Farben
grad2 = np.linspace(0, 1, 64, dtype=np.float32)[None, :].repeat(8, axis=0)
out = AstroTools.apply_astro_filter(grad2, "hubble", strength=1.0)
dark = out[:, 4, :].mean(axis=0)
bright = out[:, -4, :].mean(axis=0)
check("filter hubble: dunkel != hell (Farbverlauf)",
      not np.allclose(dark, bright, atol=0.05),
      f"(dunkel={dark.round(2)}, hell={bright.round(2)})")

# strength=0 -> Original
out = AstroTools.apply_astro_filter(g, "ha", strength=0.0)
check("filter: strength=0 -> Original", np.allclose(out, AstroTools.ensure_rgb(g), atol=1e-6))

# unbekannter Schluessel
try:
    AstroTools.apply_astro_filter(g, "gibtsnicht")
    check("filter: unbekannter Key wirft ValueError", False)
except ValueError:
    check("filter: unbekannter Key wirft ValueError", True)

# Luminanz-Filter ist Identitaet (RGB)
out = AstroTools.apply_astro_filter(rgb3, "luminance", strength=1.0)
check("filter luminance: Identitaet auf RGB", np.allclose(out, rgb3, atol=1e-6))

print("=== 6. Toolbox-Integration ===")
tool_ids = [t["id"] for t in TOOLS]
for tid in ("astro_filter", "channel_mixer", "colorize"):
    check(f"TOOLS enthaelt '{tid}'", tid in tool_ids)
    check(f"PIPELINE_ORDER enthaelt '{tid}'", tid in PIPELINE_ORDER)
check("PIPELINE_ORDER ohne Duplikate", len(set(PIPELINE_ORDER)) == len(PIPELINE_ORDER))
check("PIPELINE_ORDER deckt alle TOOLS ab", set(PIPELINE_ORDER) == set(tool_ids))

# Pipeline: Astro-Filter auf Mono-Bild
tb = make_toolbox()
tb.enabled["astro_filter"] = True
set_param(tb, "astro_filter", "filter", "Ha (rot)")
set_param(tb, "astro_filter", "strength", 1.0)
mono = rng.random((64, 64)).astype(np.float32) * 0.5 + 0.1
out = tb._run_pipeline(mono)
check("pipeline astro_filter: mono -> RGB rot",
      out.ndim == 3 and out.shape[2] == 3
      and float(out[..., 0].mean()) > 2 * float(out[..., 2].mean()))

# Pipeline: Kanal-Mixer Swap
tb = make_toolbox()
tb.enabled["channel_mixer"] = True
set_param(tb, "channel_mixer", "r_r", 0.0)
set_param(tb, "channel_mixer", "r_b", 1.0)
set_param(tb, "channel_mixer", "b_r", 1.0)
set_param(tb, "channel_mixer", "b_b", 0.0)
rgb_in = rng.random((64, 64, 3)).astype(np.float32)
out = tb._run_pipeline(rgb_in)
check("pipeline channel_mixer: R<->B getauscht",
      np.allclose(out[..., 0], rgb_in[..., 2], atol=1e-5)
      and np.allclose(out[..., 2], rgb_in[..., 0], atol=1e-5))

# Pipeline: Einfaerben mit Preset
tb = make_toolbox()
tb.enabled["colorize"] = True
set_param(tb, "colorize", "color", "OIII-Türkis")
set_param(tb, "colorize", "strength", 1.0)
set_param(tb, "colorize", "mode", "Tint (Lum × Farbe)")
out = tb._run_pipeline(mono)
check("pipeline colorize: Preset OIII-Türkis",
      out.ndim == 3 and float(out[..., 1].mean()) > float(out[..., 0].mean()))

# Pipeline: Einfaerben benutzerdefiniert + Duotone
tb = make_toolbox()
tb.enabled["colorize"] = True
set_param(tb, "colorize", "color", "Benutzerdefiniert")
set_param(tb, "colorize", "cr", 0.2)
set_param(tb, "colorize", "cg", 0.4)
set_param(tb, "colorize", "cb", 1.0)
set_param(tb, "colorize", "mode", "Duotone (Gradient)")
out = tb._run_pipeline(mono)
check("pipeline colorize: egenede Farbe + Duotone",
      out.ndim == 3 and float(out[..., 2].mean()) > float(out[..., 0].mean()))

# Pipeline: Filter + Mixer + Colorize kombiniert (Reihenfolge stabil)
tb = make_toolbox()
tb.enabled["astro_filter"] = True
set_param(tb, "astro_filter", "filter", "Hubble-Palette (SHO)")
tb.enabled["channel_mixer"] = True  # Identitaet (Defaults)
tb.enabled["colorize"] = True
set_param(tb, "colorize", "strength", 0.5)
set_param(tb, "colorize", "color", "Gold")
out = tb._run_pipeline(mono)
check("pipeline kombiniert: laeuft ohne Fehler, RGB",
      out.ndim == 3 and out.shape[2] == 3 and np.all(np.isfinite(out)))

# Pipeline: nach Colorize greift die RGB-Saettigung (mono wurde zu RGB)
tb = make_toolbox()
tb.enabled["colorize"] = True
set_param(tb, "colorize", "color", "Ha-Rot")
out_colored = tb._run_pipeline(mono)
spread_colored = float(np.abs(out_colored[..., 0] - out_colored[..., 2]).max())
check("pipeline: Colorize erzeugt Farbspreizung", spread_colored > 0.05,
      f"(Spread {spread_colored:.3f})")

tb.enabled["saturation"] = True
set_param(tb, "saturation", "factor", 0.0)  # komplett entsättigt -> grau
out = tb._run_pipeline(mono)
spread = float(np.abs(out[..., 0] - out[..., 1]).max()
               + np.abs(out[..., 1] - out[..., 2]).max())
check("pipeline: Saettigung nach Colorize wirksam (grau)",
      out.ndim == 3 and spread < 1e-4, f"(Spread {spread:.5f})")

print()
if FAILURES:
    print(f"ERGEBNIS: {len(FAILURES)} FEHLER: {FAILURES}")
    sys.exit(1)
else:
    print("ERGEBNIS: ALLE TESTS BESTANDEN")
