# -*- coding: utf-8 -*-
"""Colour and font themes for the A2 poster, chosen with the environment variable ``POSTER_THEME``.

Without the variable both poster scripts keep their own built-in palette (v2/v3 look).
With it, ``build_poster_assets_v2.py`` writes its figures to ``poster/assets_v2/theme_<name>/``
and ``build_poster_a2_v2.py`` uses those figures and the theme colours and fonts.

Fonts are limited to ones shipped with Windows/Office (Calibri, Cambria, Georgia), so the
.pptx looks the same on another machine. Chart colours (``verm``, ``teal``, ``sapphire``)
pass the dataviz palette validator (lightness, chroma, colour-blind separation, contrast).

Usage:
    POSTER_THEME=classic python scripts/build_poster_assets_v2.py
    POSTER_THEME=classic python scripts/build_poster_a2_v2.py poster/out.pptx
"""
from __future__ import annotations

import os

THEMES = {
    # Chosen for v4 (2026-12-02): Cambria everywhere (lining digits, full Vietnamese; Corbel and
    # Candara were tried but use old-style digits), cool paper, navy header, gold accents.
    'classic': {
        'font_head': 'Cambria', 'font_body': 'Cambria', 'mpl_font': 'Cambria',
        'pptx': {'CANVAS': '#F7F5F0', 'NAVY': '#1F3352', 'TEAL': '#1E7A6E', 'TEAL_BRIGHT': '#D4B26A',
                 'VERM': '#A64B2A', 'GOLD': '#F0D58C', 'ICE': '#F4F6FA', 'LIGHT': '#DCE3EE'},
        'chart': {'NAVY': '#1F3352', 'VERMILION': '#C0603D', 'TEAL': '#1E9384', 'SAPPHIRE': '#4C6FC4',
                  'WARM_BG': '#FBF3EE', 'TEAL_BG': '#ECF6F4'},
    },
    # Warm paper, espresso header, terracotta and sage, Georgia titles.
    'warm': {
        'font_head': 'Georgia', 'font_body': 'Calibri', 'mpl_font': 'Calibri',
        'pptx': {'CANVAS': '#F6EFE4', 'NAVY': '#3A2E28', 'TEAL': '#3E7F73', 'TEAL_BRIGHT': '#D8B98E',
                 'VERM': '#B0563A', 'GOLD': '#EBCB9C', 'ICE': '#FAF6EF', 'LIGHT': '#EADFD0'},
        'chart': {'NAVY': '#3A2E28', 'VERMILION': '#C0603D', 'TEAL': '#1E9384', 'SAPPHIRE': '#4C6FC4',
                  'WARM_BG': '#FBF1EA', 'TEAL_BG': '#EDF5F2'},
    },
    # Clean sans everywhere, deep ocean header, coral and teal.
    'ocean': {
        'font_head': 'Calibri', 'font_body': 'Calibri', 'mpl_font': 'Calibri',
        'pptx': {'CANVAS': '#F1F5F7', 'NAVY': '#163B57', 'TEAL': '#1F7F74', 'TEAL_BRIGHT': '#8FD3C9',
                 'VERM': '#C4553F', 'GOLD': '#FFD58A', 'ICE': '#F3F8FA', 'LIGHT': '#D9E6EE'},
        'chart': {'NAVY': '#163B57', 'VERMILION': '#E07058', 'TEAL': '#2A9D8F', 'SAPPHIRE': '#3E62A8',
                  'WARM_BG': '#FCF1EE', 'TEAL_BG': '#EAF6F4'},
    },
}


def active() -> tuple[str, dict] | tuple[None, None]:
    """Name and settings of the theme in ``POSTER_THEME``, or ``(None, None)``."""
    name = os.environ.get('POSTER_THEME', '').strip()
    if not name:
        return None, None
    if name not in THEMES:
        raise SystemExit(f'Unknown POSTER_THEME {name!r}; choose one of {sorted(THEMES)}')
    theme = dict(THEMES[name])
    body = os.environ.get('POSTER_BODY_FONT', '').strip()  # try another body font without a new theme
    if body:
        theme['font_body'] = theme['mpl_font'] = body
    return name, theme
