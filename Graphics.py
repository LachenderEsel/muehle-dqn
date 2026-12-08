# Ersetzt die Oberfläche aus Muele_AI von 42kangaroo (https://github.com/42kangaroo/Muele_AI), GPL-3.0.
# Neu geschrieben im Dezember 2026.
"""Mühle im 8-Bit-Stil. Start:  python Graphics.py   (braucht: pip install pygame)

Du spielst Schwarz und fängst an. Tasten: 1-4 Gegner, Leertaste nochmal, M Ton, Esc Menü.
"""
import math
import os
import random

import numpy as np
import pygame

from MillEnv import MillEnv
from npcs import HORIZONTAL, LINES, NEIGHBORS, make_npc

# ---------- Einstellungen: hier kannst du herumspielen ----------
LAUTSTAERKE = 0.25          # 0 = stumm, 1 = laut
NPC_PAUSE = 350             # so lange wartet der Gegner zwischen seinen Aktionen (Millisekunden)
VERPUFFUNG_DAUER = 700      # Dauer der Verpuffung (Millisekunden)

NACHT, NACHT2 = (34, 32, 52), (40, 38, 61)
CREME, KOHLE, WEISS = (255, 255, 204), (51, 51, 51), (255, 255, 255)
SCHWARZ, GELB = (13, 12, 12), (236, 236, 29)
ROT, GRUEN, GRAU, GRAU_HELL = (217, 87, 99), (46, 184, 76), (150, 150, 165), (205, 205, 215)

PX = 5                      # ein "Pixel" deiner Bilder ist 5x5 Bildschirmpixel groß
BREITE, HOEHE = 560, 712
BRETT_X, BRETT_Y = 30, 106
RASTER = [25, 100, 175, 250, 325, 400, 475]
PUNKTE = [(RASTER[x], RASTER[y]) for x, y in      # Mittelpunkte der 24 Felder auf dem Brett
          [(0, 0), (3, 0), (6, 0), (1, 1), (3, 1), (5, 1), (2, 2), (3, 2), (4, 2), (0, 3), (1, 3), (2, 3),
           (4, 3), (5, 3), (6, 3), (2, 4), (3, 4), (4, 4), (1, 5), (3, 5), (5, 5), (0, 6), (3, 6), (6, 6)]]
GEGNER = [("leicht", "LEICHT"), ("mittel", "MITTEL"), ("schwer", "SCHWER"), ("dqn", "DEIN DQN")]
DU, ER = 1, -1              # wie in MillEnv: 1 = schwarz, -1 = weiß (bei dir gelb)

# ---------- Pixelschrift: jeder Buchstabe 5x7, eine Hex-Zahl pro Zeile ----------
SCHRIFT = {z: [int(h, 16) for h in zeilen.split()] for z, zeilen in {
    "A": "0E 11 11 1F 11 11 11", "B": "1E 11 11 1E 11 11 1E", "C": "0E 11 10 10 10 11 0E",
    "D": "1E 11 11 11 11 11 1E", "E": "1F 10 10 1E 10 10 1F", "F": "1F 10 10 1E 10 10 10",
    "G": "0E 11 10 17 11 11 0E", "H": "11 11 11 1F 11 11 11", "I": "0E 04 04 04 04 04 0E",
    "J": "07 02 02 02 02 12 0C", "K": "11 12 14 18 14 12 11", "L": "10 10 10 10 10 10 1F",
    "M": "11 1B 15 15 11 11 11", "N": "11 19 15 13 11 11 11", "O": "0E 11 11 11 11 11 0E",
    "P": "1E 11 11 1E 10 10 10", "Q": "0E 11 11 11 15 12 0D", "R": "1E 11 11 1E 14 12 11",
    "S": "0F 10 10 0E 01 01 1E", "T": "1F 04 04 04 04 04 04", "U": "11 11 11 11 11 11 0E",
    "V": "11 11 11 11 11 0A 04", "W": "11 11 11 15 15 1B 11", "X": "11 11 0A 04 0A 11 11",
    "Y": "11 11 0A 04 04 04 04", "Z": "1F 01 02 04 08 10 1F", "0": "0E 11 13 15 19 11 0E",
    "1": "04 0C 04 04 04 04 0E", "2": "0E 11 01 06 08 10 1F", "3": "1E 01 01 0E 01 01 1E",
    "4": "02 06 0A 12 1F 02 02", "5": "1F 10 1E 01 01 11 0E", "6": "06 08 10 1E 11 11 0E",
    "7": "1F 01 02 04 08 08 08", "8": "0E 11 11 0E 11 11 0E", "9": "0E 11 11 0F 01 02 0C",
    ".": "00 00 00 00 00 0C 0C", "!": "04 04 04 04 04 00 04", "?": "0E 11 01 06 04 00 04",
    ":": "00 0C 0C 00 0C 0C 00", "-": "00 00 00 0E 00 00 00", " ": "00 00 00 00 00 00 00",
}.items()}


def text_breite(text, px):
    return (len(text) * 6 - 1) * px


def schreibe(flaeche, text, x, y, px=3, farbe=CREME, mittig=False):
    text = text.upper()
    if mittig:
        x -= text_breite(text, px) // 2
    for zeichen in text:
        if zeichen in "ÄÖÜ":                                   # Umlaut = Buchstabe + zwei Punkte
            for dx in (1, 3):
                pygame.draw.rect(flaeche, farbe, (x + dx * px, y - 2 * px, px, px))
            zeichen = {"Ä": "A", "Ö": "O", "Ü": "U"}[zeichen]
        for j, zeile in enumerate(SCHRIFT.get(zeichen, SCHRIFT["?"])):
            for i in range(5):
                if zeile & (16 >> i):
                    pygame.draw.rect(flaeche, farbe, (x + i * px, y + j * px, px, px))
        x += 6 * px


def kasten(flaeche, rect, fuellung, rand=KOHLE, dicke=PX):
    """Rechteck mit abgeknabberten Ecken, wie in alten Spielen."""
    r = pygame.Rect(rect)
    pygame.draw.rect(flaeche, rand, r.inflate(-2 * dicke, 0))
    pygame.draw.rect(flaeche, rand, r.inflate(0, -2 * dicke))
    pygame.draw.rect(flaeche, fuellung, r.inflate(-2 * dicke, -2 * dicke))


def einrasten(wert):
    return int(round(wert / PX)) * PX


# ---------- 8-Bit-Töne, komplett im Code erzeugt ----------
RATE = 22050


def toene(*noten, tastgrad=0.5):
    """Rechteckwelle. Jede Note ist (Frequenz, Dauer in Sekunden). Frequenz 0 = Pause."""
    stuecke = []
    for hz, dauer in noten:
        t = np.arange(int(RATE * dauer)) / RATE
        welle = np.where((t * hz) % 1 < tastgrad, 1.0, -1.0) if hz else np.zeros_like(t)
        stuecke.append(welle * np.ceil(15 * (1 - t / dauer)) / 15)   # Lautstärke in 15 groben Stufen
    return np.concatenate(stuecke)


def rauschen(dauer, hoch, tief):
    """Rauschen, das immer dumpfer wird: pffff."""
    n, wert, stueck = int(RATE * dauer), 0.0, []
    zufall = random.Random(8)
    while len(stueck) < n:
        fortschritt = len(stueck) / n
        wert = zufall.choice([-1.0, 1.0])
        stueck += [wert * math.ceil(15 * (1 - fortschritt)) / 15] * int(hoch + (tief - hoch) * fortschritt)
    return np.array(stueck[:n])


def alle_toene():
    puff = rauschen(0.45, 2, 16)
    knall = toene(*[(400 * 0.86 ** i, 0.018) for i in range(16)], tastgrad=0.25)
    puff[:len(knall)] = 0.6 * puff[:len(knall)] + 0.4 * knall
    return {
        "setzen": toene((330, 0.04), (494, 0.07)),
        "waehlen": toene((660, 0.04), tastgrad=0.25),
        "ziehen": toene((262, 0.03), (294, 0.03), (330, 0.03), (392, 0.05), tastgrad=0.25),
        "muehle": toene((523, 0.07), (659, 0.07), (784, 0.07), (1047, 0.18), tastgrad=0.25),
        "puff": puff,
        "fehler": toene((140, 0.07), (0, 0.02), (110, 0.12)),
        "start": toene((392, 0.07), (523, 0.07), (784, 0.14)),
        "sieg": toene((523, .1), (523, .1), (659, .1), (784, .2), (659, .1), (784, .1), (1047, .4), tastgrad=0.25),
        "verloren": toene((392, .18), (370, .18), (349, .18), (262, .5)),
        "remis": toene((440, .15), (440, .15), (392, .3)),
    }


class Klang:
    def __init__(self):
        self.an, self.klaenge = True, {}
        try:
            pygame.mixer.quit()                                # pygame.init() hat ihn evtl. schon anders gestartet
            pygame.mixer.init(RATE, -16, 1, 512, allowedchanges=0)
            for name, welle in alle_toene().items():
                self.klaenge[name] = pygame.mixer.Sound(buffer=(welle * LAUTSTAERKE * 32000).astype(np.int16).tobytes())
        except pygame.error:
            self.an = False                                    # kein Lautsprecher: Spiel läuft ohne Ton

    def spiele(self, name):
        if self.an and name in self.klaenge:
            self.klaenge[name].play()


# ---------- Animationen ----------
class Animation:
    """start() läuft einmal am Anfang, zeichne() in jedem Bild (t geht von 0 bis 1), ende() einmal am Schluss."""
    dauer, ton = 200, None

    def start(self, spiel): pass
    def zeichne(self, spiel, t): pass
    def ende(self, spiel): pass


class Setzen(Animation):
    dauer, ton = 130, "setzen"

    def __init__(self, feld, seite):
        self.feld, self.seite = feld, seite

    def zeichne(self, spiel, t):
        x, y = PUNKTE[self.feld]
        spiel.zeichne_stein(self.seite, x, y - einrasten(25 * (1 - t)))      # fällt aufs Brett

    def ende(self, spiel):
        spiel.sicht[self.feld] = self.seite


class Ziehen(Animation):
    dauer, ton = 220, "ziehen"

    def __init__(self, von, nach, seite):
        self.von, self.nach, self.seite = von, nach, seite

    def start(self, spiel):
        spiel.sicht[self.von] = 0

    def zeichne(self, spiel, t):
        (x1, y1), (x2, y2) = PUNKTE[self.von], PUNKTE[self.nach]
        spiel.zeichne_stein(self.seite, einrasten(x1 + (x2 - x1) * t), einrasten(y1 + (y2 - y1) * t))

    def ende(self, spiel):
        spiel.sicht[self.nach] = self.seite


class MuehleBlinkt(Animation):
    dauer, ton = 480, "muehle"

    def __init__(self, felder):
        self.felder = felder

    def zeichne(self, spiel, t):
        if int(t * 6) % 2 == 0:
            for feld in self.felder:
                spiel.zeichne_stein("blitz", *PUNKTE[feld])


class Verpuffung(Animation):
    """Stein blitzt auf, zerplatzt in Pixelbrocken und hinterlässt eine Rauchwolke."""
    dauer, ton = VERPUFFUNG_DAUER, "puff"
    BILDER = 12                                                # wenige Bilder, damit es nach 8 Bit aussieht
    GROESSE = [7, 7, 6, 6, 5, 4, 3, 3, 2, 1]                   # Wolkengröße pro Bild

    def __init__(self, feld, seite):
        self.feld, self.seite = feld, seite
        self.brocken = [(i * math.tau / 10 + random.uniform(-0.2, 0.2), random.uniform(65, 95),
                         random.choice([1, 2]) * PX) for i in range(10)]           # Winkel, Weite, Größe
        self.drehung = random.uniform(0, 0.7)

    def start(self, spiel):
        spiel.sicht[self.feld] = 0

    def zeichne(self, spiel, t):
        x, y = PUNKTE[self.feld]
        bild = min(int(t * self.BILDER), self.BILDER - 1)
        if bild < 2:
            spiel.zeichne_stein("blitz" if bild == 0 else self.seite, x, y)
            return
        k = (bild - 2) / (self.BILDER - 2)
        schwung = 1 - (1 - k) ** 2                             # erst schnell, dann langsam
        farbe = SCHWARZ if self.seite == DU else GELB
        brocken = [pygame.Rect(BRETT_X + einrasten(x + w * (0.3 + 0.7 * schwung) * math.cos(a)),
                               BRETT_Y + einrasten(y + w * (0.3 + 0.7 * schwung) * math.sin(a) + 35 * k * k), g, g)
                   for a, w, g in self.brocken if k < 0.75 or g > PX]               # kleine verschwinden zuerst
        for rect in brocken:
            pygame.draw.rect(spiel.bild, KOHLE, rect.inflate(2 * PX, 2 * PX) if self.seite == ER else rect)
        for rect in brocken:
            pygame.draw.rect(spiel.bild, farbe, rect)
        abstand, n = 10 + 30 * schwung, self.GROESSE[bild - 2]
        wolken = [(x + abstand * math.cos(self.drehung + i * math.pi / 4),
                   y + abstand * math.sin(self.drehung + i * math.pi / 4) - 15 * k,
                   max(n - i % 2, 1)) for i in range(8)]
        if k < 0.5:
            wolken.append((x, y, n + 2))
        for rand, f in ((PX, KOHLE), (0, GRAU_HELL if k < 0.6 else GRAU)):           # Umriss, dann Wolke
            for wx, wy, g in wolken:
                self.wolke(spiel, wx, wy, g, rand, f)
        if k < 0.6:
            for wx, wy, g in wolken:                           # weißes Licht von oben links
                self.wolke(spiel, wx - PX, wy - PX, max(g - 2, 1), 0, WEISS)

    @staticmethod
    def wolke(spiel, x, y, n, rand, farbe):
        g = n * PX
        x, y = BRETT_X + einrasten(x - g / 2), BRETT_Y + einrasten(y - g / 2)
        ecke = PX if n >= 3 else 0
        for rect in ((x + ecke, y, g - 2 * ecke, g), (x, y + ecke, g, g - 2 * ecke)):
            pygame.draw.rect(spiel.bild, farbe, pygame.Rect(rect).inflate(2 * rand, 2 * rand))


# ---------- Das Spiel ----------
class Spiel:
    def __init__(self):
        pygame.init()
        self.bild = pygame.display.set_mode((BREITE, HOEHE), pygame.SCALED | pygame.RESIZABLE)
        pygame.display.set_caption("Mühle")
        self.klang = Klang()
        self.lade_bilder()
        pygame.display.set_icon(self.steine[ER])
        self.uhr, self.laeuft, self.szene, self.hinweis = pygame.time.Clock(), True, "menue", ""
        self.env = self.npc = self.stufe = None
        self.animationen, self.anim_start = [], None

    def jetzt(self):
        return pygame.time.get_ticks()

    # ----- Bilder -----
    def lade_bilder(self):
        brett = pygame.image.load("MühleBrett.png").convert()
        self.brett = pygame.transform.scale(brett, (500, 500))
        self.steine = {}
        for seite, datei in ((DU, "Schwarz.png"), (ER, "Weiss.png")):
            self.steine[seite] = pygame.transform.scale(pygame.image.load(datei).convert_alpha(), (50, 50))
        self.steine["blitz"] = pygame.mask.from_surface(self.steine[DU]).to_surface(setcolor=WEISS, unsetcolor=(0, 0, 0, 0))
        umriss = pygame.mask.from_surface(self.steine[DU]).to_surface(setcolor=KOHLE, unsetcolor=(0, 0, 0, 0))
        self.umriss = umriss
        self.ring = pygame.mask.from_surface(self.steine[DU]).to_surface(setcolor=WEISS, unsetcolor=(0, 0, 0, 0))
        for seite, glanz in ((DU, (112, 112, 140)), (ER, (255, 255, 190))):      # Glanzpunkt oben links
            for x, y in ((15, 10), (10, 15), (15, 15)):
                self.steine[seite].fill(glanz, (x, y, PX, PX))
        self.geist = pygame.Surface((60, 60), pygame.SRCALPHA)   # Vorschau: grün-weiß gerasterter Stein mit Umriss
        for dx, dy in ((0, PX), (2 * PX, PX), (PX, 0), (PX, 2 * PX)):
            self.geist.blit(umriss, (dx, dy))
        self.geist.blit(pygame.mask.from_surface(self.steine[DU]).to_surface(setcolor=GRUEN, unsetcolor=(0, 0, 0, 0)), (PX, PX))
        for x in range(0, 50, PX):
            for y in range(0, 50, PX):
                if (x + y) // PX % 2 and self.steine[DU].get_at((x, y)).a:
                    self.geist.fill(WEISS, (x + PX, y + PX, PX, PX))

    def zeichne_stein(self, art, x, y):
        """x, y = Mittelpunkt auf dem Brett"""
        px, py = BRETT_X + x - 25, BRETT_Y + y - 25
        rand = self.ring if art == DU else self.umriss         # Schwarz: heller Rand, Gelb: dunkler Rand
        for dx, dy in ((-PX, 0), (PX, 0), (0, -PX), (0, PX)):
            self.bild.blit(rand, (px + dx, py + dy))
        self.bild.blit(self.steine[art], (px, py))

    def zeichne_geist(self, feld):
        """Vorschau, wo dein Stein landen würde"""
        self.bild.blit(self.geist, (BRETT_X + PUNKTE[feld][0] - 30, BRETT_Y + PUNKTE[feld][1] - 30))

    # ----- Spielablauf -----
    def starte(self, stufe):
        try:
            if stufe == "dqn":
                self.lade_text("LADE DQN...")
                from dqn import DQNPlayer                      # erst hier, weil PyTorch langsam lädt
                self.npc = DQNPlayer()
            else:
                self.npc = make_npc(stufe)
        except Exception as fehler:
            print("Gegner konnte nicht geladen werden:", fehler)
            self.hinweis = "DQN.PT FEHLT - ERST TRAINIEREN!" if isinstance(fehler, FileNotFoundError) \
                else "FEHLER - SIEHE KONSOLE"
            self.szene = "menue"
            self.klang.spiele("fehler")
            return
        self.hinweis, self.stufe, self.szene, self.env = "", stufe, "spiel", MillEnv()
        self.sicht = [0] * 24                                  # was gerade zu sehen ist (hinkt bei Animationen nach)
        self.auswahl, self.animationen, self.anim_start, self.npc_ab, self.ende_gemeldet = None, [], None, 0, False
        self.klang.spiele("start")

    def lade_text(self, text):
        self.hintergrund()
        schreibe(self.bild, text, BREITE // 2, HOEHE // 2, 4, GELB, mittig=True)
        pygame.display.flip()

    def du_bist_dran(self):
        return self.env.isFinished() == 0 and self.env.isPlaying == DU and not self.animationen

    def ziele(self, von):
        frei = [f for f in range(24) if self.env.board[f] == 0]
        return frei if self.env.gamePhase[1] == 2 else [f for f in NEIGHBORS[von] if f in frei]

    def teilaktion(self, aktion):
        """Führt eine MillEnv-Aktion aus und startet die passende Animation."""
        seite, vorher = int(self.env.isPlaying), [int(x) for x in self.env.board]
        gueltig, _ = self.env.makeMove(int(aktion))
        if not gueltig:
            self.klang.spiele("fehler")
            return
        nachher = [int(x) for x in self.env.board]
        neu = [f for f in range(24) if nachher[f] and not vorher[f]]
        weg = [f for f in range(24) if vorher[f] and not nachher[f]]
        if neu and weg:
            self.animationen.append(Ziehen(weg[0], neu[0], seite))
        elif neu:
            self.animationen.append(Setzen(neu[0], seite))
        elif weg:
            self.animationen.append(Verpuffung(weg[0], -seite))
        if neu:
            muehle = {f for linie in LINES if neu[0] in linie and all(nachher[p] == seite for p in linie) for f in linie}
            if muehle:
                self.animationen.append(MuehleBlinkt(sorted(muehle)))

    def klick(self, feld):
        if not self.du_bist_dran():
            return
        erlaubt = [int(f) for f in self.env.getValidMoves()]
        if self.env.moveNeeded == 1:                           # erst Stein wählen, dann Ziel
            if feld in erlaubt:
                self.auswahl = None if self.auswahl == feld else feld
                self.klang.spiele("waehlen")
            elif self.auswahl is not None and feld in self.ziele(self.auswahl):
                von, springt = self.auswahl, self.env.gamePhase[1] == 2
                self.auswahl = None
                self.teilaktion(von)
                if springt:
                    self.teilaktion(feld)
                elif feld in HORIZONTAL[von]:
                    self.teilaktion(1 if feld > von else 3)    # rechts / links
                else:
                    self.teilaktion(2 if feld > von else 0)    # runter / hoch
            else:
                self.klang.spiele("fehler")
        elif feld in erlaubt:                                  # setzen oder wegnehmen
            self.teilaktion(feld)
        else:
            self.klang.spiele("fehler")

    def npc_zug(self):
        waehlt = self.env.moveNeeded == 1
        aktion = self.npc.act(self.env)
        self.auswahl = aktion if waehlt else None
        if waehlt:
            self.klang.spiele("waehlen")
        self.teilaktion(aktion)
        self.npc_ab = self.jetzt() + NPC_PAUSE

    def aktualisiere(self):
        if self.szene != "spiel":
            return
        if self.animationen:
            anim = self.animationen[0]
            if self.anim_start is None:
                self.anim_start = self.jetzt()
                self.klang.spiele(anim.ton)
                anim.start(self)
            elif self.jetzt() - self.anim_start >= anim.dauer:
                anim.ende(self)
                self.animationen.pop(0)
                self.anim_start = None
                self.npc_ab = self.jetzt() + NPC_PAUSE
        elif self.env.isFinished() != 0:
            if not self.ende_gemeldet:
                self.ende_gemeldet, self.auswahl = True, None
                self.klang.spiele({DU: "sieg", ER: "verloren", 2: "remis"}[int(self.env.isFinished())])
        elif self.env.isPlaying == ER and self.jetzt() >= self.npc_ab:
            self.npc_zug()

    # ----- Eingaben -----
    def feld_unter(self, pos):
        for feld, (x, y) in enumerate(PUNKTE):
            if abs(pos[0] - BRETT_X - x) <= 30 and abs(pos[1] - BRETT_Y - y) <= 30:
                return feld
        return None

    def knoepfe(self):
        return [(stufe, name, pygame.Rect(110, 340 + i * 78, 340, 60)) for i, (stufe, name) in enumerate(GEGNER)]

    def eingaben(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.laeuft = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_m:
                    self.klang.an = not self.klang.an and bool(self.klang.klaenge)
                elif e.key == pygame.K_ESCAPE:
                    if self.szene == "menue":
                        self.laeuft = False
                    self.szene = "menue"
                elif self.szene == "menue" and e.unicode in ("1", "2", "3", "4"):
                    self.starte(GEGNER[int(e.unicode) - 1][0])
                elif self.szene == "spiel" and e.key == pygame.K_SPACE and self.ende_gemeldet:
                    self.starte(self.stufe)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if self.szene == "menue":
                    for stufe, _, rect in self.knoepfe():
                        if rect.collidepoint(e.pos):
                            self.starte(stufe)
                            break
                elif self.ende_gemeldet:
                    self.starte(self.stufe)
                else:
                    feld = self.feld_unter(e.pos)
                    if feld is not None:
                        self.klick(feld)

    # ----- Zeichnen -----
    def hintergrund(self):
        self.bild.fill(NACHT)
        for x in range(0, BREITE, 40):
            for y in range(0, HOEHE, 40):
                if (x + y) // 40 % 2:
                    pygame.draw.rect(self.bild, NACHT2, (x, y, 40, 40))

    def zeichne_menue(self):
        self.hintergrund()
        schreibe(self.bild, "MÜHLE", BREITE // 2 + 8, 88, 15, SCHWARZ, mittig=True)
        schreibe(self.bild, "MÜHLE", BREITE // 2, 80, 15, GELB, mittig=True)
        schreibe(self.bild, "8-BIT-EDITION", BREITE // 2, 216, 3, CREME, mittig=True)
        schreibe(self.bild, self.hinweis or "GEGEN WEN SPIELST DU?", BREITE // 2, 288,
                 2 if self.hinweis else 3, ROT if self.hinweis else GRAU, mittig=True)
        maus = pygame.mouse.get_pos()
        for i, (_, name, rect) in enumerate(self.knoepfe()):
            an = rect.collidepoint(maus)
            kasten(self.bild, rect.move(PX, PX), SCHWARZ, SCHWARZ)
            r = rect.move(PX, PX) if an else rect              # Knopf wird "gedrückt"
            kasten(self.bild, r, GELB if an else CREME)
            schreibe(self.bild, str(i + 1), r.x + 24, r.y + 16, 4, ROT)
            schreibe(self.bild, name, r.x + 72, r.y + 16, 4, KOHLE)
        self.fusszeile(("M: STUMM" if self.klang.an else "M: TON AN") + "    ESC: ENDE", HOEHE - 36)

    def fusszeile(self, text, y):
        schreibe(self.bild, text, BREITE // 2, y, 2, GRAU, mittig=True)

    def zeichne_anzeige(self, x, seite, name, hand, brett):
        dran = self.env.isFinished() == 0 and self.env.isPlaying == seite
        blinkt = dran and self.jetzt() // 350 % 2 == 0
        rect = pygame.Rect(x, 14, 242, 70)
        kasten(self.bild, rect.move(PX, PX), SCHWARZ, SCHWARZ)
        kasten(self.bild, rect, CREME, ROT if blinkt else KOHLE)
        if seite == ER:
            for dx, dy in ((-PX, 0), (PX, 0), (0, -PX), (0, PX)):
                self.bild.blit(self.umriss, (x + 13 + dx, 24 + dy))
        self.bild.blit(self.steine[seite], (x + 13, 24))
        schreibe(self.bild, name, x + 76, 28, 3, KOHLE)
        schreibe(self.bild, f"HAND {hand} FELD {brett}", x + 76, 58, 2, KOHLE)

    def meldung(self):
        ende = int(self.env.isFinished())
        if ende and not self.animationen:
            return {DU: "DU HAST GEWONNEN!", ER: "DU HAST VERLOREN!", 2: "REMIS!"}[ende]
        if ende or self.env.isPlaying == ER:
            return "GEGNER IST DRAN" + "." * (self.jetzt() // 300 % 4)
        if self.env.moveNeeded == 3:
            return "MÜHLE! NIMM EINEN STEIN"
        if self.env.moveNeeded == 0:
            return "SETZE EINEN STEIN"
        if self.auswahl is not None:
            return "WOHIN DAMIT?"
        return "WÄHLE - DU DARFST SPRINGEN" if self.env.gamePhase[1] == 2 else "WÄHLE EINEN STEIN"

    def klammern(self, feld, farbe):
        """Vier blinkende Ecken um ein Feld."""
        x, y = BRETT_X + PUNKTE[feld][0] - 25, BRETT_Y + PUNKTE[feld][1] - 25
        for ex, ey in ((0, 0), (1, 0), (0, 1), (1, 1)):
            pygame.draw.rect(self.bild, farbe, (x + ex * 35, y + ey * 45, 15, PX))
            pygame.draw.rect(self.bild, farbe, (x + ex * 45, y + ey * 35, PX, 15))

    def zeichne_spiel(self):
        self.hintergrund()
        env, blink = self.env, self.jetzt() // 250 % 2 == 0
        self.zeichne_anzeige(30, DU, "DU", env.inHand[1], env.onBoard[1])
        self.zeichne_anzeige(288, ER, dict(GEGNER)[self.stufe], env.inHand[0], env.onBoard[0])

        kasten(self.bild, (BRETT_X - 10, BRETT_Y - 10, 525, 525), SCHWARZ, SCHWARZ)
        kasten(self.bild, (BRETT_X - 10, BRETT_Y - 10, 520, 520), KOHLE)
        self.bild.blit(self.brett, (BRETT_X, BRETT_Y))
        for feld, seite in enumerate(self.sicht):
            if seite:
                self.zeichne_stein(seite, *PUNKTE[feld])

        if self.auswahl is not None and blink:
            self.klammern(self.auswahl, ROT)
        if self.du_bist_dran():
            maus = self.feld_unter(pygame.mouse.get_pos())
            if env.moveNeeded == 0 and maus is not None and env.board[maus] == 0:
                self.zeichne_geist(maus)
            elif env.moveNeeded == 1 and self.auswahl is not None:
                for feld in self.ziele(self.auswahl):
                    if feld == maus:
                        self.zeichne_geist(feld)
                    else:
                        x, y = PUNKTE[feld]
                        kasten(self.bild, (BRETT_X + x - 20, BRETT_Y + y - 20, 40, 40), WEISS, KOHLE)
                        pygame.draw.rect(self.bild, GRUEN, (BRETT_X + x - 10, BRETT_Y + y - 10, 20, 20))
            elif env.moveNeeded == 1 and maus in [int(f) for f in env.getValidMoves()]:
                self.klammern(maus, GRUEN)
            elif env.moveNeeded == 3 and blink:
                for feld in env.getValidMoves():
                    self.klammern(int(feld), ROT)
        if self.animationen and self.anim_start is not None:
            anim = self.animationen[0]
            anim.zeichne(self, min((self.jetzt() - self.anim_start) / anim.dauer, 1))

        kasten(self.bild, (20, 630, 520, 72), SCHWARZ, CREME)
        fertig = env.isFinished() != 0 and not self.animationen
        schreibe(self.bild, self.meldung(), BREITE // 2, 648, 3, GELB if fertig else CREME, mittig=True)
        self.fusszeile("LEERTASTE: NOCHMAL    ESC: MENÜ" if fertig else
                       "ESC: MENÜ    " + ("M: STUMM" if self.klang.an else "M: TON AN"), 680)

    def schritt(self):
        self.eingaben()
        self.aktualisiere()
        if self.szene == "menue":
            self.zeichne_menue()
        else:
            self.zeichne_spiel()
        pygame.display.flip()

    def run(self):
        while self.laeuft:
            self.schritt()
            self.uhr.tick(60)
        pygame.quit()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))       # damit die Bilder immer gefunden werden
    Spiel().run()
