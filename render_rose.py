# -*- coding: utf-8 -*-
"""Рендерер розы из глифов «I love you» (numpy + Pillow + ffmpeg/libx264).

Запуск полного рендера:
    python render_rose.py
Тестовый прогон (480x270, 30 кадров по всей дуге + полноразмерные стиллы):
    python render_rose.py --test
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from fontTools.ttLib import TTCollection, TTFont

sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = "C:/Windows/Fonts"

# Порядок шрифтов важен: сначала кириллические/латинские, затем специализированные.
FONT_CANDIDATES = [
    ("georgia.ttf", 0),
    ("segoeui.ttf", 0),
    ("times.ttf", 0),
    ("tahoma.ttf", 0),
    ("Nirmala.ttc", 0),
    ("Nirmala.ttc", 1),
    ("ebrima.ttf", 0),
    ("LeelawUI.ttf", 0),
    ("mmrtext.ttf", 0),
    ("YuGothR.ttc", 0),
    ("msyh.ttc", 0),
    ("malgun.ttf", 0),
]

FPS = 25
N_FRAMES = 300
N_GLYPHS = 17000
N_PETALS = 52
N_SEPALS = 5


def load_char_font_map():
    specs = []
    for fn, idx in FONT_CANDIDATES:
        p = os.path.join(FONT_DIR, fn)
        if not os.path.exists(p):
            continue
        try:
            f = TTCollection(p, lazy=True).fonts[idx] if fn.endswith(".ttc") else TTFont(p, lazy=True)
            specs.append((p, idx, f.getBestCmap() or {}))
        except Exception as e:
            print(f"Шрифт {fn}[{idx}] пропущен: {e}")
    return specs


def pick_font(char, valid_specs):
    for p, idx, cm in valid_specs:
        if ord(char) in cm:
            return p, idx
    return None


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


N_PETALS_MAX = 256


class RoseGeometry:
    """Генерирует параметры всех частиц-глифов из одного источника — languages.json."""

    def __init__(self, phrases, n_glyphs=N_GLYPHS, seed=42):
        rng = np.random.default_rng(seed)
        self.rng = rng

        pool = []
        for ph in phrases:
            pool.extend(c for c in ph if unicodedata.category(c).startswith("L"))
        bag = np.array(pool)
        self.p_chars = rng.choice(bag, size=n_glyphs)

        # 0 лепесток, 1 чашелистик, 2 лист, 3 стебель, 4 цветоложе
        self.p_kind = np.zeros(n_glyphs, dtype=np.int8)
        self.p_rank = np.zeros(n_glyphs)
        self.p_whorl = np.zeros(n_glyphs)
        self.p_petal_id = np.zeros(n_glyphs, dtype=np.int32)
        self.p_az = np.zeros(n_glyphs)
        self.p_u = np.zeros(n_glyphs)
        self.p_v = np.zeros(n_glyphs)
        self.p_theta_c = np.zeros(n_glyphs)
        self.p_theta_o = np.zeros(n_glyphs)
        self.p_len = np.zeros(n_glyphs)
        self.p_wid = np.zeros(n_glyphs)
        self.p_rbase = np.zeros(n_glyphs)
        self.p_curv_c = np.zeros(n_glyphs)
        self.p_curv_o = np.zeros(n_glyphs)
        self.p_aux = np.zeros(n_glyphs)

        n_pet = int(n_glyphs * 0.68)
        n_sep = int(n_glyphs * 0.035)
        n_rec = int(n_glyphs * 0.035)
        n_leaf = int(n_glyphs * 0.13)
        n_stem = n_glyphs - n_pet - n_sep - n_rec - n_leaf

        # --- Лепестки: 7 венчиков (от сердцевины к краю), 49 шт ---
        K_list = [4, 5, 6, 8, 9, 9, 8]
        n_whorls = len(K_list)
        counts = self._split_counts(n_pet, sum(K_list))
        idx = 0
        p_id = 0
        offset = 0.0
        for w_idx, K in enumerate(K_list):
            rw = w_idx / (n_whorls - 1)
            tc = 0.24 + 0.22 * rw
            to = 0.20 + 0.38 * rw
            Lw = 1.20 + 0.56 * rw
            hw = 0.36 + 0.46 * rw
            rb = 0.04 + 0.24 * rw
            step = 2 * math.pi / K
            offset += step * 0.43
            cnts_w = counts[p_id:p_id + K]
            for j in range(K):
                cnt = cnts_w[j]
                sl = slice(idx, idx + cnt)
                idx += cnt
                az = offset + j * step + rng.normal(0, 0.02, cnt)
                self.p_kind[sl] = 0
                self.p_petal_id[sl] = p_id
                self.p_whorl[sl] = w_idx
                self.p_rank[sl] = rw
                self.p_az[sl] = az
                self.p_u[sl] = rng.uniform(-1.0, 1.0, cnt)
                self.p_v[sl] = rng.uniform(0.0, 1.0, cnt) ** 0.88
                self.p_theta_c[sl] = tc + rng.normal(0, 0.01, cnt)
                self.p_theta_o[sl] = to + rng.normal(0, 0.02, cnt)
                self.p_curv_c[sl] = -0.55 - 0.12 * rw
                self.p_curv_o[sl] = 0.24 + 0.90 * rw + rng.normal(0, 0.06, cnt)
                self.p_len[sl] = Lw * rng.uniform(0.97, 1.03, cnt)
                self.p_wid[sl] = hw * rng.uniform(0.96, 1.04, cnt)
                self.p_rbase[sl] = rb
                p_id += 1

        # --- Чашелистики (5) ---
        sep_counts = self._split_counts(n_sep, N_SEPALS)
        for k in range(N_SEPALS):
            cnt = sep_counts[k]
            sl = slice(idx, idx + cnt)
            idx += cnt
            az = k * (2 * math.pi / N_SEPALS) + 0.35
            self.p_kind[sl] = 1
            self.p_rank[sl] = 1.0
            self.p_az[sl] = az + rng.normal(0, 0.02, cnt)
            self.p_u[sl] = rng.uniform(-1.0, 1.0, cnt)
            self.p_v[sl] = rng.uniform(0.0, 1.0, cnt)
            self.p_theta_c[sl] = 0.36
            self.p_theta_o[sl] = 1.22
            self.p_curv_c[sl] = -0.10
            self.p_curv_o[sl] = 0.72
            self.p_len[sl] = 1.34
            self.p_wid[sl] = 0.20
            self.p_rbase[sl] = 0.24

        # --- Листья (3 шт) ---
        leaf_specs = [
            (0.49, 1.28, 2.10, 0.45),
            (0.30, -1.36, 1.88, 0.42),
            (0.63, -1.92, 1.42, 0.33),
        ]
        leaf_counts = self._split_counts(n_leaf, len(leaf_specs))
        for li, (s_att, laz, llen, lwid) in enumerate(leaf_specs):
            cnt = leaf_counts[li]
            sl = slice(idx, idx + cnt)
            idx += cnt
            u = rng.uniform(-1.0, 1.0, cnt)
            v = rng.uniform(0.01, 0.995, cnt)
            wprof = np.sin(np.pi * (v ** 0.88)) ** 1.05
            serr = 1.0 + 0.15 * np.abs(np.sin(v * math.pi * 10.0))
            self.p_kind[sl] = 2
            self.p_rank[sl] = li / 2.0
            self.p_u[sl] = u * wprof * serr
            self.p_v[sl] = v
            self.p_az[sl] = laz + rng.normal(0, 0.035, cnt)
            self.p_len[sl] = llen
            self.p_wid[sl] = lwid
            self.p_theta_c[sl] = 0.52
            self.p_theta_o[sl] = 0.52
            self.p_aux[sl] = s_att

        # --- Стебель ---
        sl = slice(idx, idx + n_stem)
        s = rng.uniform(0.0, 1.0, n_stem)
        ang = rng.uniform(0, 2 * math.pi, n_stem)
        self.p_kind[sl] = 3
        self.p_u[sl] = np.cos(ang)
        self.p_v[sl] = np.sin(ang)
        self.p_aux[sl] = s
        self.p_az[sl] = ang
        idx += n_stem

        # --- Цветоложе ---
        sl = slice(idx, n_glyphs)
        cnt = n_glyphs - idx
        ang = rng.uniform(0, 2 * math.pi, cnt)
        rr = np.sqrt(rng.uniform(0, 1, cnt))
        v = rng.uniform(0.0, 1.0, cnt)
        self.p_kind[sl] = 4
        self.p_u[sl] = rr * np.cos(ang)
        self.p_v[sl] = v
        self.p_az[sl] = ang
        self.p_aux[sl] = rr * np.sin(ang)

        # --- Базовые цвета ---
        self.base_col = np.zeros((n_glyphs, 3), dtype=np.float32)
        pet = self.p_kind == 0
        r = self.p_rank[pet][:, None]
        inner = np.array([255, 206, 222], dtype=np.float32)
        mid = np.array([245, 62, 106], dtype=np.float32)
        outer = np.array([186, 20, 66], dtype=np.float32)
        col = np.where(r < 0.38, inner + (mid - inner) * (r / 0.38), mid + (outer - mid) * ((r - 0.38) / 0.62))
        pshade = rng.normal(1.0, 0.12, N_PETALS_MAX)[self.p_petal_id[pet]][:, None]
        self.base_col[pet] = np.clip(col * pshade + rng.normal(0, 5, (col.shape[0], 1)), 0, 255)

        green_hi = np.array([62, 180, 120], dtype=np.float32)
        green_lo = np.array([26, 116, 84], dtype=np.float32)
        sepg = self.p_kind == 1
        self.base_col[sepg] = green_lo + (green_hi - green_lo) * rng.uniform(0, 0.6, (sepg.sum(), 1))
        leafg = self.p_kind == 2
        uu = np.abs(self.p_u[leafg])[:, None]
        self.base_col[leafg] = (green_lo + (green_hi - green_lo) * (0.35 + 0.65 * (1 - uu))) + rng.normal(0, 6, (leafg.sum(), 1))
        stemg = self.p_kind == 3
        self.base_col[stemg] = np.array([42, 152, 100], dtype=np.float32) + rng.normal(0, 8, (stemg.sum(), 1))
        recg = self.p_kind == 4
        self.base_col[recg] = np.array([66, 142, 94], dtype=np.float32) + rng.normal(0, 8, (recg.sum(), 1))

        # --- Параметры распада (после роста и цветения) ---
        tr = np.zeros(n_glyphs)
        life = np.zeros(n_glyphs)
        pet = self.p_kind == 0
        tr[pet] = 202 + 32 * self.p_rank[pet] + rng.uniform(0, 10, pet.sum())
        life[pet] = rng.uniform(32, 48, pet.sum())
        sepg = self.p_kind == 1
        tr[sepg] = rng.uniform(214, 246, sepg.sum())
        life[sepg] = rng.uniform(30, 44, sepg.sum())
        lg = self.p_kind == 2
        tr[lg] = rng.uniform(222, 256, lg.sum())
        life[lg] = rng.uniform(30, 44, lg.sum())
        stg = (self.p_kind == 3) | (self.p_kind == 4)
        tr[stg] = rng.uniform(232, 262, stg.sum())
        life[stg] = rng.uniform(26, 40, stg.sum())
        self.t_rel = tr
        self.life = life
        self.p_phase = rng.uniform(0, 2 * math.pi, n_glyphs)
        self.p_rise = rng.uniform(0.032, 0.056, n_glyphs)
        self.p_wind = rng.uniform(0.7, 1.3, n_glyphs)
        self.p_base_vis = np.ones(n_glyphs)
        st_mask = self.p_kind == 3
        self.p_base_vis[st_mask] = smoothstep(0.0, 0.12, self.p_aux[st_mask])

    @staticmethod
    def _split_counts(total, parts):
        base = total // parts
        rem = total % parts
        return [base + (1 if i < rem else 0) for i in range(parts)]

    def stem_center(self, s, g=1.0):
        y0, y1 = -2.90, 0.98
        cx = (0.15 * np.sin(2.0 * np.pi * s * 0.85 - 0.4) * s + 0.20 * s * s) * g
        cy = y0 + (y1 - y0) * s * g
        cz = 0.10 * np.sin(2.0 * np.pi * s * 1.15 + 0.5) * s * g
        return np.stack([cx, cy, cz], axis=-1)

    def compute_3d(self, frame, n_frames=N_FRAMES):
        phase = frame / n_frames
        # Таймлайн: 0) темнота -> 1) рост стебля с 0 -> 2) бутон и листья -> 3) цветение -> 4) распад
        g_stem = float(smoothstep(0.025, 0.315, phase))   # рост стебля от земли к вершине
        bud_s = float(smoothstep(0.12, 0.38, phase))      # рост бутона на верхушке
        bud_alpha = float(smoothstep(0.0, 0.12, bud_s))
        bloom = float(smoothstep(0.36, 0.625, phase))     # раскрытие бутона 0 -> 1
        b2 = bloom * bloom * (3 - 2 * bloom)
        wind_x = 0.09 * math.sin(2 * math.pi * phase)
        wind_z = 0.05 * math.sin(4 * math.pi * phase + 0.8)

        M = len(self.p_u)
        pos = np.zeros((M, 3), dtype=np.float64)
        nor = np.zeros((M, 3), dtype=np.float64)
        grow_alpha = np.ones(M, dtype=np.float64)
        kind = self.p_kind

        # --- Стебель (вытягивается с нуля из точки основания) ---
        stg = kind == 3
        if np.any(stg):
            s = self.p_aux[stg]
            c = self.stem_center(s, g_stem)
            r = (0.034 + 0.024 * (1 - s) ** 1.4 + 0.006 * np.sin(np.pi * s)) * (0.35 + 0.65 * g_stem)
            pos[stg, 0] = c[:, 0] + r * self.p_u[stg]
            pos[stg, 1] = c[:, 1]
            pos[stg, 2] = c[:, 2] + r * self.p_v[stg]
            nor[stg, 0], nor[stg, 1], nor[stg, 2] = self.p_u[stg], 0.12, self.p_v[stg]

        # --- Цветоложе (растёт вместе с бутоном на верхушке) ---
        rec = kind == 4
        heart = self.stem_center(1.0, g_stem)
        if np.any(rec):
            v = self.p_v[rec]
            prof = np.sin(np.pi * (0.12 + 0.72 * v))
            rr = 0.24 * prof
            pos[rec, 0] = heart[0] + bud_s * rr * self.p_u[rec]
            pos[rec, 1] = heart[1] + bud_s * (-0.26 + 0.42 * v)
            pos[rec, 2] = heart[2] + bud_s * rr * self.p_aux[rec]
            nor[rec, 0], nor[rec, 1], nor[rec, 2] = self.p_u[rec], 0.5, self.p_aux[rec]
            grow_alpha[rec] = bud_alpha

        # --- Листья (распускаются по мере подъёма точки роста) ---
        lg = kind == 2
        if np.any(lg):
            v = self.p_v[lg]
            u = self.p_u[lg]
            az = self.p_az[lg]
            llen = self.p_len[lg]
            lwid = self.p_wid[lg]
            s_att = self.p_aux[lg]
            lt = np.clip((g_stem - s_att * 0.80) / 0.24, 0.0, 1.0)
            leaf_s = lt * lt * (3 - 2 * lt)
            lift = self.p_theta_c[lg] + (1 - leaf_s) * 0.55
            c = self.stem_center(s_att, g_stem)
            along = v * llen * leaf_s
            rad = np.cos(lift) * along + 0.16 * (llen * leaf_s) * (v ** 1.6)
            up = np.sin(lift) * along - 0.28 * (llen * leaf_s) * (v ** 2.0)
            fold = -0.11 * np.abs(u) * lwid * leaf_s * np.sin(np.pi * v)
            rx = c[:, 0] + (rad + 0.04 * leaf_s) * np.sin(az) + (u * lwid * leaf_s) * np.cos(az)
            ry = c[:, 1] + up + fold
            rz = c[:, 2] + (rad + 0.04 * leaf_s) * np.cos(az) - (u * lwid * leaf_s) * np.sin(az)
            pos[lg, 0], pos[lg, 1], pos[lg, 2] = rx, ry, rz
            nor[lg, 0] = 0.28 * u * np.cos(az)
            nor[lg, 1] = 1.0
            nor[lg, 2] = -0.28 * u * np.sin(az)
            grow_alpha[lg] = smoothstep(0.0, 0.2, leaf_s)

        # --- Лепестки и чашелистики: дуговой профиль + цилиндрическая обёртка ---
        fg = (kind == 0) | (kind == 1)
        if np.any(fg):
            u = self.p_u[fg]
            v = self.p_v[fg]
            az = self.p_az[fg]
            rank = self.p_rank[fg]
            is_sep = (kind[fg] == 1)

            wprof = np.clip(1.0 - (v - 0.56) ** 2 / 0.42, 0.08, 1.05)
            sep_wprof = np.sin(np.pi * v) ** 0.9
            w = np.where(is_sep, sep_wprof, wprof) * self.p_wid[fg]

            # Угол касательной к оси лепестка alpha(s) = a0 + k*s, s = длина дуги
            a0 = self.p_theta_c[fg] + b2 * (self.p_theta_o[fg] - self.p_theta_c[fg])
            k = self.p_curv_c[fg] + b2 * (self.p_curv_o[fg] - self.p_curv_c[fg])
            s_arc = v * self.p_len[fg]
            ks = np.where(np.abs(k) < 1e-4, 1e-4, k)
            al_s = a0 + k * s_arc
            r_arc = (np.cos(a0) - np.cos(al_s)) / ks
            y_arc = (np.sin(al_s) - np.sin(a0)) / ks

            L = self.p_len[fg]
            rb = self.p_rbase[fg]
            cup = (0.24 - 0.10 * rank) * (1 - 0.25 * b2) * (1 - 0.6 * is_sep)
            pz_local = cup * (u * u) * L * 0.30

            Rc = rb + r_arc - pz_local * np.cos(al_s)
            Rc = np.maximum(Rc, 0.025)
            Y_base = np.where(is_sep, -0.10, (0.16 - 0.20 * rank))
            Yc = Y_base + y_arc + pz_local * np.sin(al_s)

            across = u * w
            az_eff = az + across / np.maximum(Rc, 0.24)
            sae, cae = np.sin(az_eff), np.cos(az_eff)

            pos[fg, 0] = heart[0] + Rc * sae * bud_s
            pos[fg, 1] = heart[1] + Yc * bud_s
            pos[fg, 2] = heart[2] + Rc * cae * bud_s

            # Нормаль к дуге лепестка (вогнутая сторона)
            ca_s = np.cos(al_s)
            nx = -ca_s * sae + 0.22 * u * cae
            ny = np.sin(al_s)
            nz = -ca_s * cae - 0.22 * u * sae
            nor[fg, 0], nor[fg, 1], nor[fg, 2] = nx, ny, nz
            grow_alpha[fg] = bud_alpha

        # --- Глобальное покачивание от ветра ---
        hnorm = np.clip((pos[:, 1] + 2.90) / 4.0, 0, 1.5)
        bend_env = hnorm ** 1.5
        pos[:, 0] += wind_x * bend_env
        pos[:, 2] += wind_z * bend_env

        # --- Распад ---
        age = np.maximum(0.0, frame - self.t_rel)
        active = age > 0
        alpha = self.p_base_vis * grow_alpha
        if np.any(active):
            a = age[active]
            life = self.life[active]
            ph = self.p_phase[active]
            burst = 1.0 - np.exp(-a / 9.0)
            out_x = pos[active, 0]
            out_z = pos[active, 2]
            norm_r = np.sqrt(out_x ** 2 + out_z ** 2) + 0.15
            pos[active, 0] += (out_x / norm_r) * burst * 0.55 + self.p_wind[active] * a * 0.016 + 0.28 * np.sin(a * 0.11 + ph) * (a / 28.0)
            pos[active, 2] += (out_z / norm_r) * burst * 0.45 + 0.32 * np.cos(a * 0.09 + ph * 1.3) * (a / 28.0)
            pos[active, 1] += self.p_rise[active] * (a ** 1.12) * 1.9
            alpha[active] *= np.clip(1.0 - a / life, 0.0, 1.0) ** 1.45

        return pos, nor, alpha, bloom


class GlyphRenderer:
    def __init__(self, width, height, chars, phrases):
        self.W = width
        self.H = height
        self.res = height / 1080.0
        self.font_map = load_char_font_map()

        # Бакеты размеров (шрифта) для перспективы, в пикселях 1080p-эталона
        base_sizes = [10, 12, 14, 16]
        self.sizes = [max(5, int(round(s * self.res))) for s in base_sizes]
        if self.W < 800:
            # На тестовом 480x270 глифы компактнее, чтобы не сливались в кашу
            self.sizes = [max(4, int(round(s * self.res * 0.85))) for s in base_sizes]

        # Маски глифов: ключ (char, size_bucket) -> (L-изображение, w, h)
        self.masks = {}
        self.font_cache = {}
        needed_chars = sorted(set("".join(phrases)))
        needed_letters = [c for c in needed_chars if unicodedata.category(c).startswith("L")]
        self.needed_letters = sorted(set(needed_letters))
        self.char_font = {}
        for ch in self.needed_letters:
            pf = pick_font(ch, self.font_map)
            if pf:
                self.char_font[ch] = pf
                for bi, sz in enumerate(self.sizes):
                    key = (sz, self.char_font[ch])
                    if key not in self.font_cache:
                        self.font_cache[key] = ImageFont.truetype(pf[0], sz, index=pf[1])
                    font = self.font_cache[key]
                    bbox = font.getbbox(ch)
                    tw, th = max(1, bbox[2] - bbox[0] + 4), max(1, bbox[3] - bbox[1] + 4)
                    m = Image.new("L", (tw, th), 0)
                    d = ImageDraw.Draw(m)
                    d.text((2 - bbox[0], 2 - bbox[1]), ch, font=font, fill=255)
                    # Усиление плотности мелких букв, чтобы не терялись
                    if sz <= 8:
                        m = m.point(lambda v: min(255, int(v * 1.25)))
                    self.masks[(ch, bi)] = (m, tw // 2, th // 2)

        # Представление массивов символов -> индексы в self.needed_letters для быстрого доступа
        self.letter_to_idx = {c: i for i, c in enumerate(self.needed_letters)}

        # Тёмный фон с мягким бордовым свечением в центре
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        nx = (xx - self.W * 0.5) / (self.W * 0.5)
        ny = (yy - self.H * 0.44) / (self.H * 0.5)
        rad2 = nx * nx + ny * ny
        glow = np.exp(-rad2 * 2.4)
        bg = np.zeros((self.H, self.W, 3), dtype=np.float32)
        bg[..., 0] = 7 + 20 * glow
        bg[..., 1] = 3 + 5 * glow
        bg[..., 2] = 8 + 10 * glow
        self.bg = bg
        self.bg_img_base = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), "RGB")

        # Свет
        self.light = np.array([-0.42, 0.78, 0.46], dtype=np.float64)
        self.light /= np.linalg.norm(self.light)

        # Параметры камеры
        self.D = 10.0
        self.F = self.H * 1.52
        self.cx = self.W * 0.5
        self.cy = self.H * 0.545

    def render_frame(self, geom, frame, n_frames=N_FRAMES, global_alpha_scale=1.0):
        pos, nor, alpha, bloom = geom.compute_3d(frame, n_frames)
        M = len(pos)

        phase = frame / n_frames
        # Орбита камеры — периодическая, шов цикла без рывка
        yaw = 0.18 + 0.34 * math.sin(2 * math.pi * phase)
        pitch = 0.52 + 0.035 * math.sin(2 * math.pi * phase + 1.0)

        # Поворот вокруг Y на -yaw
        cyw, syw = math.cos(yaw), math.sin(yaw)
        x1 = pos[:, 0] * cyw - pos[:, 2] * syw
        z1 = pos[:, 0] * syw + pos[:, 2] * cyw
        y1 = pos[:, 1]

        # Поворот вокруг X (вид сверху под углом pitch)
        cp, sp = math.cos(pitch), math.sin(pitch)
        y2 = y1 * cp - z1 * sp
        z2 = y1 * sp + z1 * cp

        # Нормали тем же поворотом
        nx1 = nor[:, 0] * cyw - nor[:, 2] * syw
        nz1 = nor[:, 0] * syw + nor[:, 2] * cyw
        ny2 = nor[:, 1] * cp - nz1 * sp
        nz2 = nor[:, 1] * sp + nz1 * cp

        persp = self.F / np.maximum(1.0, self.D - z2)
        sx = self.cx + x1 * persp
        sy = self.cy - y2 * persp

        # Освещение: рассеянное + лёгкий контровой + глубина
        nl = np.linalg.norm(np.stack([nx1, ny2, nz2], axis=-1), axis=1) + 1e-6
        ndotl = np.clip((nx1 * self.light[0] + ny2 * self.light[1] + nz2 * self.light[2]) / nl, 0, 1)
        rim = np.clip(nz2 / nl, 0, 1) ** 3
        depth_light = np.clip(0.74 + 0.28 * (z2 / 2.2), 0.48, 1.16)
        shade = (0.42 + 0.62 * ndotl + 0.22 * rim) * depth_light

        cols = geom.base_col.astype(np.float64) * shade[:, None]
        # Тёплое розовое золото при растворении
        dissolving = alpha < 0.999
        if np.any(dissolving):
            t = (1.0 - alpha[dissolving])[:, None] * 0.35
            gold = np.array([255, 196, 150], dtype=np.float64)
            cols[dissolving] = cols[dissolving] * (1 - t) + gold * t

        # Альфа на чёрном фоне эквивалентна яркости; учитываем и яркость фона
        cols *= alpha[:, None]

        # Видимость в кадре
        vis_mask = (sx > -20) & (sx < self.W + 20) & (sy > -20) & (sy < self.H + 20) & (alpha > 0.012)
        idx_all = np.nonzero(vis_mask)[0]
        # Сортировка от дальних к ближним
        order = idx_all[np.argsort(z2[idx_all], kind="stable")]

        im = self.bg_img_base.copy()
        paste = im.paste
        masks = self.masks
        # Символы частиц заранее отображены в индексы букв (список строк для скорости)
        if not hasattr(geom, "p_char_list"):
            geom.p_char_list = [c if c in self.letter_to_idx else self.needed_letters[0] for c in geom.p_chars]
        chars_list = geom.p_char_list

        xs = sx[order]
        ys = sy[order]
        zs = z2[order]
        cs = np.clip(cols[order], 0, 255).astype(np.int32)

        # Выбор бакета размера по перспективе: масштаб = F/(D-z) относительно базового F/D
        base_scale = self.F / self.D
        rel_scale = persp[order] / base_scale
        bidx = np.zeros(len(order), dtype=np.int32)
        bidx[rel_scale > 1.04] = 1
        bidx[rel_scale > 1.10] = 2
        bidx[rel_scale > 1.20] = 3

        order_list = order.tolist()
        xs_l = xs.tolist()
        ys_l = ys.tolist()
        b_l = bidx.tolist()
        cs_l = cs.tolist()

        for k in range(len(order_list)):
            i = order_list[k]
            m, hx, hy = masks[(chars_list[i], b_l[k])]
            paste((cs_l[k][0], cs_l[k][1], cs_l[k][2]), (int(xs_l[k] - hx), int(ys_l[k] - hy)), m)

        # Свет: яркая копия -> GaussianBlur -> screen-blend
        arr = np.asarray(im, dtype=np.float32)
        thr = np.clip((arr - 70.0) / 185.0, 0.0, 1.0) * arr
        bright_im = Image.fromarray(np.clip(thr, 0, 255).astype(np.uint8), "RGB")
        r1 = max(1.5, 7.0 * self.res)
        r2 = max(2.0, 20.0 * self.res)
        blur1 = np.asarray(bright_im.filter(ImageFilter.GaussianBlur(r1)), dtype=np.float32)
        blur2 = np.asarray(bright_im.filter(ImageFilter.GaussianBlur(r2)), dtype=np.float32)
        glow_rgb = np.clip(blur1 * 0.85 + blur2 * 0.65, 0, 255)
        # screen blend
        out = 255.0 - (255.0 - arr) * (255.0 - glow_rgb) / 255.0

        # Затемнение через чёрный в начале и в конце цикла (бесшовный loop)
        # Передаётся снаружи через global_alpha_scale
        out *= global_alpha_scale
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def frame_visibility(frame, n_frames=N_FRAMES):
    """Первые и последние ~20 кадров через чёрный."""
    fi = float(smoothstep(0, 20, frame))
    fo = float(1.0 - smoothstep(n_frames - 21, n_frames - 2, frame))
    return fi * fo


def get_ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def encode_from_master(master, out_path, crf):
    cmd = [
        get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", master, "-c:v", "libx264", "-preset", "slow", "-crf", f"{crf:.2f}",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level", "4.1",
        "-movflags", "+faststart", "-an", out_path,
    ]
    subprocess.run(cmd, check=True)


def run_render(width, height, n_frames, n_glyphs, out_path, crf=19.0, fit_size=True, save_dir=None, fps=FPS):
    phrases_data = json.load(open(os.path.join(ROOT, "languages.json"), encoding="utf-8"))
    phrases = [d["phrase"] for d in phrases_data]
    geom = RoseGeometry(phrases, n_glyphs=n_glyphs)
    ren = GlyphRenderer(width, height, geom.p_chars, phrases)

    # Почти без потерь мастер-файл: итоговое кодирование и подбор размера идут из него
    master_path = out_path + ".master.mp4"
    cmd = [
        get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "8",
        "-pix_fmt", "yuv420p", "-an", master_path,
    ]
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    for f in range(n_frames):
        vis = frame_visibility(f, n_frames)
        im = ren.render_frame(geom, f, n_frames, global_alpha_scale=vis)
        proc.stdin.write(im.tobytes())
        if save_dir:
            im.save(os.path.join(save_dir, f"frame_{f:04d}.png"), optimize=False)
        if f % 20 == 0 or f == n_frames - 1:
            dt = time.time() - t0
            print(f"  кадр {f + 1}/{n_frames}  ({dt:.1f} c, {dt / (f + 1):.3f} c/кадр)", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg завершился с кодом {rc}")

    # Подбор CRF под размер 10–15 МБ (окно 10.8–13.4 МБ укладывается в обе шкалы)
    lo_c, hi_c, cval = 8.0, 36.0, float(crf)
    for _ in range(7):
        encode_from_master(master_path, out_path, cval)
        b = os.path.getsize(out_path)
        print(f"  проба CRF {cval:.2f}: {b / 1e6:.2f} МБ ({b / 1048576:.2f} МиБ)", flush=True)
        if not fit_size or (10_800_000 <= b <= 13_400_000):
            break
        if b > 13_400_000:
            lo_c = max(lo_c, cval)
        else:
            hi_c = min(hi_c, cval)
        cval = (lo_c + hi_c) / 2.0

    if os.path.exists(master_path):
        os.remove(master_path)
    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Готово: {out_path} — {sz_mb:.2f} МиБ, {time.time() - t0:.1f} c")
    return sz_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="Обязательный тестовый прогон 480x270 x 30 кадров")
    ap.add_argument("--crf", type=float, default=19.0)
    ap.add_argument("--glyphs", type=int, default=N_GLYPHS)
    ap.add_argument("--out", default=os.path.join(ROOT, "rose.mp4"))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--frames", type=int, default=N_FRAMES)
    args = ap.parse_args()

    if args.test:
        tdir = os.path.join(ROOT, "test_out")
        os.makedirs(tdir, exist_ok=True)
        # 1) Обязательный тестовый прогон: 480x270 x 30 кадров по всей дуге
        run_render(480, 270, 30, args.glyphs, os.path.join(tdir, "test_480x270.mp4"), crf=22, fit_size=False, save_dir=os.path.join(tdir, "frames"))
        # Контактный лист 5x6 из 30 кадров
        sheet = Image.new("RGB", (480 * 5 // 2, 270 * 6 // 2), (0, 0, 0))
        for k in range(30):
            im = Image.open(os.path.join(tdir, "frames", f"frame_{k:04d}.png")).resize((240, 135), Image.LANCZOS)
            sheet.paste(im, ((k % 5) * 240, (k // 5) * 135))
        sheet.save(os.path.join(tdir, "contact_sheet.jpg"), quality=90)

        # 2) Полноразмерные стиллы ключевых фаз (без рендера остальных кадров)
        phrases_data = json.load(open(os.path.join(ROOT, "languages.json"), encoding="utf-8"))
        phrases = [d["phrase"] for d in phrases_data]
        geom = RoseGeometry(phrases, n_glyphs=args.glyphs)
        ren = GlyphRenderer(1920, 1080, geom.p_chars, phrases)
        for sf in (40, 85, 135, 196, 248):
            im = ren.render_frame(geom, sf, N_FRAMES, global_alpha_scale=frame_visibility(sf, N_FRAMES))
            im.save(os.path.join(tdir, f"still_{sf:04d}_1920x1080.png"))
            print(f"Сохранён стилл фазы f={sf}")
        Image.open(os.path.join(tdir, "still_0196_1920x1080.png")).save(
            os.path.join(ROOT, "poster.jpg"), quality=90, optimize=True)
        print("Сохранён poster.jpg")
    else:
        run_render(args.width, args.height, args.frames, args.glyphs, args.out, crf=args.crf, fit_size=True)


if __name__ == "__main__":
    main()
