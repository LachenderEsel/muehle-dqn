# Ersetzt die Oberfläche aus Muele_AI von 42kangaroo (https://github.com/42kangaroo/Muele_AI), GPL-3.0.
# Neu geschrieben im Dezember 2026.
"""Mühle im 8-Bit-Stil. Start:  python Graphics.py   (braucht: pip install pygame)

Hauptmenü: Spielen, eine KI trainieren, KI gegen KI zuschauen, Einstellungen (Sprache, Farbschema, Ton).
Nach dem Training: testen und die Lernkurve ansehen (auch für ältere Läufe, als PNG speicherbar).
Tasten: Zahlen und Pfeile im Menü, Enter bestätigen, Leertaste nochmal, T Tempo, M Ton, L Sprache, Esc zurück.

Neue Methode einbauen: Datei <methode>.py mit lade_spieler() und train/test anlegen, unten bei METHODEN, NAMEN
und TRAIN_STANDARD eintragen, dazu einen Hilfetext "hilfe_methode_<methode>".
"""
import csv
import glob
import importlib
import json
import math
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np
import pygame

from MillEnv import MillEnv
from npcs import HORIZONTAL, LINES, NEIGHBORS, make_npc

# ---------- Einstellungen: hier kannst du herumspielen ----------
LAUTSTAERKE = 0.25          # 0 = stumm, 1 = laut
NPC_PAUSE = 350             # so lange wartet der Gegner zwischen seinen Aktionen (Millisekunden)
VERPUFFUNG_DAUER = 700      # Dauer der Verpuffung (Millisekunden)
EINSTELLUNGEN = "einstellungen.json"     # hier merkt sich das Spiel Sprache, Farbschema und Ton
STOPDATEI = "stop_training.txt"          # so bittet die Oberfläche das Training ums Aufhören

# ---------- Farbschemata ----------
THEMEN = {
    "nacht": dict(NACHT=(34, 32, 52), NACHT2=(40, 38, 61), CREME=(255, 255, 204), KOHLE=(51, 51, 51),
                  WEISS=(255, 255, 255), SCHWARZ=(13, 12, 12), GELB=(236, 236, 29), ROT=(217, 87, 99),
                  GRUEN=(46, 184, 76), GRUEN2=(28, 120, 52), GRAU=(150, 150, 165), GRAU_HELL=(205, 205, 215),
                  WARNUNG=(217, 87, 99), GLANZ_DU=(112, 112, 140), GLANZ_ER=(255, 255, 190)),
    "retro": dict(NACHT=(15, 56, 15), NACHT2=(22, 66, 22), CREME=(155, 188, 15), KOHLE=(15, 56, 15),
                  WEISS=(224, 248, 208), SCHWARZ=(8, 30, 8), GELB=(224, 248, 208), ROT=(48, 98, 48),
                  GRUEN=(48, 98, 48), GRUEN2=(15, 56, 15), GRAU=(139, 172, 15), GRAU_HELL=(190, 220, 140),
                  WARNUNG=(224, 248, 208), GLANZ_DU=(48, 98, 48), GLANZ_ER=(255, 255, 255)),
}
BILDFARBEN = dict(CREME=(255, 255, 204), KOHLE=(51, 51, 51), SCHWARZ=(13, 12, 12), GELB=(236, 236, 29))  # in deinen PNGs


def setze_thema(name):
    globals().update(THEMEN[name])                             # alle Farben auf einmal austauschen


# Die Farben selbst setzt setze_thema(); hier nur deklariert, damit Editoren sie kennen.
NACHT = NACHT2 = CREME = KOHLE = WEISS = SCHWARZ = GELB = ROT = GRUEN = GRUEN2 = None
GRAU = GRAU_HELL = WARNUNG = GLANZ_DU = GLANZ_ER = None
setze_thema("nacht")

PX = 5                      # ein "Pixel" deiner Bilder ist 5x5 Bildschirmpixel groß
BREITE, HOEHE = 560, 712
BRETT_X, BRETT_Y = 30, 106
RASTER = [25, 100, 175, 250, 325, 400, 475]
PUNKTE = [(RASTER[x], RASTER[y]) for x, y in      # Mittelpunkte der 24 Felder auf dem Brett
          [(0, 0), (3, 0), (6, 0), (1, 1), (3, 1), (5, 1), (2, 2), (3, 2), (4, 2), (0, 3), (1, 3), (2, 3),
           (4, 3), (5, 3), (6, 3), (2, 4), (3, 4), (4, 4), (1, 5), (3, 5), (5, 5), (0, 6), (3, 6), (6, 6)]]
DU, ER = 1, -1              # wie in MillEnv: 1 = schwarz, -1 = weiß (bei dir gelb)
METHODEN = ["dqn", "dqn_zuege", "dqn_folge", "td"]            # lernende Verfahren, je eine Datei <methode>.py
ALLE = ["zufall", "leicht", "mittel", "schwer"] + METHODEN    # Auswahl für "KI gegen KI"

# ---------- Trainingsmenü: Zeilen, mögliche Werte, Standard je Methode ----------
TRAIN_ZEILEN = ["methode", "gegner", "spiele", "anfang", "gamma", "lambda", "symmetrie", "alpha"]
TRAIN_WERTE = {
    "methode": METHODEN,
    "gegner": ["kurs", "selbst", "zufall", "leicht", "mittel", "schwer"],
    "spiele": [1000, 3000, 5000, 10000, 20000, 50000],
    "anfang": ["neu", "weiter"],
    "gamma": [0.8, 0.9, 0.95, 0.99],
    "lambda": [0.0, 0.5, 0.8, 0.9, 1.0],
    "symmetrie": ["an", "aus"],
    "alpha": [1e-4, 5e-4, 1e-3],
}
TRAIN_STANDARD = {
    "dqn": dict(gegner="kurs", spiele=10000, anfang="neu", gamma=0.9, alpha=1e-4),
    "dqn_zuege": dict(gegner="kurs", spiele=10000, anfang="neu", gamma=0.9, alpha=1e-4),
    "dqn_folge": dict(gegner="kurs", spiele=10000, anfang="neu", gamma=0.9, alpha=1e-4),
    "td": dict(gegner="kurs", spiele=10000, anfang="neu", gamma=0.99, symmetrie="an", alpha=5e-4,
               **{"lambda": 0.8}),
}

# ---------- Alle Texte: (Deutsch, Englisch, Spanisch) ----------
SPRACHEN = ["en", "de", "es"]                                 # Reihenfolge beim Umschalten
SPALTE = {"de": 0, "en": 1, "es": 2}                          # Position in den Text-Tupeln unten
SPRACHNAME = {"en": "ENGLISH", "de": "DEUTSCH", "es": "ESPAÑOL"}
TEXTE = {
    "titel": ("MÜHLE", "MÜHLE", "MÜHLE"),
    "untertitel": ("8-BIT-EDITION", "NINE MEN'S MORRIS - 8 BIT", "JUEGO DEL MOLINO - 8 BIT"),
    # Hauptmenü
    "spielen": ("SPIELEN", "PLAY", "JUGAR"),
    "trainieren": ("KI TRAINIEREN", "TRAIN AN AI", "ENTRENAR UNA IA"),
    "duell": ("KI GEGEN KI", "LET OTHERS FIGHT", "IA CONTRA IA"),
    "einstellungen": ("EINSTELLUNGEN", "SETTINGS", "AJUSTES"),
    "trainiert": ("TRAINING {m}: {p}%", "TRAINING {m}: {p}%", "ENTRENANDO {m}: {p}%"),
    # Spielen
    "gegnerwahl": ("WÄHLE DEINEN GEGNER", "CHOOSE YOUR OPPONENT", "ELIGE A TU RIVAL"),
    "npc": ("NPC {name}", "{name} NPC", "NPC {name}"),
    "ki": ("KI", "AI", "IA"),
    "laden": ("LADE KI...", "LOADING AI...", "CARGANDO IA..."),
    "fehlt": ("{art}.PT FEHLT - ERST TRAINIEREN!", "{art}.PT MISSING - TRAIN IT FIRST!",
              "FALTA {art}.PT - ¡ENTRÉNALA PRIMERO!"),
    "fehler": ("FEHLER - SIEHE KONSOLE", "ERROR - SEE CONSOLE", "ERROR - MIRA LA CONSOLA"),
    # KI gegen KI
    "duell_frage": ("WER SPIELT GEGEN WEN?", "WHO PLAYS WHOM?", "¿QUIÉN CONTRA QUIÉN?"),
    "start": ("START", "START", "EMPEZAR"),
    # Im Spiel
    "steine": ("HAND {hand} FELD {brett}", "HAND {hand} BOARD {brett}", "MANO {hand} TABL. {brett}"),
    "schwarz": ("SCHWARZ", "BLACK", "NEGRO"),
    "gelb": ("GELB", "YELLOW", "AMARILLO"),
    "gewinnt": ("{farbe}: {name} GEWINNT!", "{farbe}: {name} WINS!", "{farbe}: ¡{name} GANA!"),
    "ist_dran": ("{farbe} IST DRAN", "{farbe} TO MOVE", "TURNO DE {farbe}"),
    "gewonnen": ("DU HAST GEWONNEN!", "YOU WIN!", "¡HAS GANADO!"),
    "verloren": ("DU HAST VERLOREN!", "YOU LOSE!", "HAS PERDIDO"),
    "remis": ("REMIS!", "DRAW!", "¡EMPATE!"),
    "gegner_dran": ("GEGNER IST DRAN", "OPPONENT'S TURN", "TURNO DEL RIVAL"),
    "nimm": ("MÜHLE! NIMM EINEN STEIN", "MILL! REMOVE A PIECE", "¡MOLINO! QUITA UNA FICHA"),
    "setze": ("SETZE EINEN STEIN", "PLACE A PIECE", "COLOCA UNA FICHA"),
    "wohin": ("WOHIN DAMIT?", "WHERE TO?", "¿ADÓNDE?"),
    "springen": ("WÄHLE - DU DARFST SPRINGEN", "PICK ONE - YOU CAN FLY", "ELIGE - PUEDES SALTAR"),
    "waehle": ("WÄHLE EINEN STEIN", "PICK A PIECE", "ELIGE UNA FICHA"),
    "stand": ("STAND {a}:{b}", "SCORE {a}:{b}", "MARCADOR {a}:{b}"),
    "nochmal": ("LEERTASTE: NOCHMAL", "SPACE: AGAIN", "ESPACIO: OTRA VEZ"),
    "tempo": ("T: TEMPO {t}X", "T: SPEED {t}X", "T: VELOCIDAD {t}X"),
    # Training: Einstellungen
    "zeile_methode": ("METHODE", "METHOD", "MÉTODO"),
    "zeile_gegner": ("GEGNER", "OPPONENT", "RIVAL"),
    "zeile_spiele": ("SPIELE", "GAMES", "PARTIDAS"),
    "zeile_anfang": ("MODELL", "MODEL", "MODELO"),
    "zeile_gamma": ("GAMMA", "GAMMA", "GAMMA"),
    "zeile_lambda": ("LAMBDA", "LAMBDA", "LAMBDA"),
    "zeile_symmetrie": ("SYMMETRIE", "SYMMETRY", "SIMETRÍA"),
    "zeile_alpha": ("ALPHA", "ALPHA", "ALFA"),
    "hilfe_methode_dqn": ("WÄHLT STEIN UND RICHTUNG EINZELN", "PICKS PIECE AND DIRECTION SEPARATELY",
                          "ELIGE FICHA Y DIRECCIÓN POR SEPARADO"),
    "hilfe_methode_dqn_zuege": ("EIN AUSGANG PRO GANZEM ZUG", "ONE OUTPUT PER WHOLE MOVE",
                                "UNA SALIDA POR JUGADA COMPLETA"),
    "hilfe_methode_dqn_folge": ("BEWERTET DIE STELLUNG NACH DEM ZUG", "RATES THE POSITION AFTER THE MOVE",
                                "VALORA LA POSICIÓN TRAS LA JUGADA"),
    "hilfe_methode_td": ("WIE DQN STELLUNG, MIT LAMBDA + SYMMETRIE", "LIKE DQN AFTERSTATE + LAMBDA + SYMMETRY",
                         "COMO DQN POSICIÓN + LAMBDA + SIMETRÍA"),
    "hilfe_gegner": ("KURS: DER GEGNER WIRD IMMER STÄRKER", "COURSE: THE OPPONENT GETS STRONGER",
                     "CURSO: EL RIVAL SE VUELVE MÁS FUERTE"),
    "hilfe_spiele": ("1000 SPIELE DAUERN ETWA 3-5 MINUTEN", "1000 GAMES TAKE ABOUT 3-5 MINUTES",
                     "1000 PARTIDAS TARDAN UNOS 3-5 MINUTOS"),
    "hilfe_anfang": ("WEITER = {m}.PT WEITERTRAINIEREN", "CONTINUE = KEEP TRAINING {m}.PT",
                     "CONTINUAR = SEGUIR CON {m}.PT"),
    "hilfe_gamma": ("WIE STARK DIE ZUKUNFT ZÄHLT", "HOW MUCH THE FUTURE COUNTS", "CUÁNTO CUENTA EL FUTURO"),
    "hilfe_lambda": ("0 = TD  1 = MONTE CARLO", "0 = TD  1 = MONTE CARLO", "0 = TD  1 = MONTE CARLO"),
    "hilfe_symmetrie": ("JEDE STELLUNG GEDREHT UND GESPIEGELT LERNEN", "LEARN EVERY POSITION ROTATED + MIRRORED",
                        "APRENDER CADA POSICIÓN GIRADA Y REFLEJADA"),
    "hilfe_alpha": ("LERNRATE: WIE GROSS JEDER LERNSCHRITT IST", "LEARNING RATE: HOW BIG EACH STEP IS",
                    "TASA DE APRENDIZAJE"),
    "nur_td": ("NUR FÜR TD", "ONLY FOR TD", "SOLO PARA TD"),
    "ohne_sym": ("OHNE SYM", "NO SYM", "SIN SIM"),
    "neu": ("NEU", "NEW", "NUEVO"),
    "weiter": ("WEITER", "CONTINUE", "CONTINUAR"),
    "kein_modell": ("NOCH KEIN {m}.PT - WÄHLE NEU", "NO {m}.PT YET - CHOOSE NEW", "AÚN NO HAY {m}.PT - ELIGE NUEVO"),
    "train_start": ("STARTEN", "START", "EMPEZAR"),
    # Training: läuft
    "titel_lauf": ("TRAINING {m}", "TRAINING {m}", "ENTRENANDO {m}"),
    "titel_test": ("TEST {m}", "TEST {m}", "PRUEBA {m}"),
    "startet": ("STARTET...", "STARTING...", "EMPEZANDO..."),
    "spiel_von": ("SPIEL {i} VON {n}", "GAME {i} OF {n}", "PARTIDA {i} DE {n}"),
    "zeit": ("ZEIT {z}", "TIME {z}", "TIEMPO {z}"),
    "gegen": ("GEGNER: {g}", "OPPONENT: {g}", "RIVAL: {g}"),
    "stufe": ("{p}% ZUFALL", "{p}% RANDOM", "{p}% AL AZAR"),
    "kurve": ("SIEGE PRO 100 SPIELE", "WINS PER 100 GAMES", "VICTORIAS CADA 100 PARTIDAS"),
    "letzte": ("LETZTE 100: {s} SIEGE {r} REMIS {n} NIEDERL.", "LAST 100: {s} WINS {r} DRAWS {n} LOSSES",
               "ÚLTIMAS 100: {s} VICT. {r} EMP. {n} DERR."),
    "stopp": ("STOPP", "STOP", "PARAR"),
    "stoppt": ("STOPPT NACH DIESEM SPIEL...", "STOPPING AFTER THIS GAME...", "PARANDO TRAS ESTA PARTIDA..."),
    "fertig": ("FERTIG - GESPEICHERT ALS {d}", "DONE - SAVED AS {d}", "LISTO - GUARDADO COMO {d}"),
    "gestoppt": ("GESTOPPT - GESPEICHERT ALS {d}", "STOPPED - SAVED AS {d}", "PARADO - GUARDADO COMO {d}"),
    "abbruch": ("FEHLER: {z}", "ERROR: {z}", "ERROR: {z}"),
    "neues_training": ("NEUER LAUF", "NEW RUN", "NUEVO"),
    "plot": ("KURVE", "PLOT", "GRÁFICA"),
    "testen": ("TESTEN", "TEST", "PROBAR"),
    "testet": ("100 SPIELE GEGEN JEDEN NPC...", "100 GAMES AGAINST EACH NPC...", "100 PARTIDAS CONTRA CADA NPC..."),
    "test_fertig": ("TEST FERTIG", "TEST DONE", "PRUEBA TERMINADA"),
    "spalten": (("SIEGE", "REMIS", "NIEDERL."), ("WINS", "DRAWS", "LOSSES"), ("VICT.", "EMP.", "DERR.")),
    "laeuft_weiter": ("ESC: ZURÜCK - TRAINING LÄUFT WEITER", "ESC: BACK - TRAINING KEEPS RUNNING",
                      "ESC: ATRÁS - SIGUE ENTRENANDO"),
    # Lernkurve
    "titel_plot": ("LERNKURVE", "LEARNING CURVE", "CURVA DE APRENDIZAJE"),
    "zeile_log": ("LAUF", "RUN", "ENTRENAMIENTO"),
    "keine_logs": ("NOCH KEINE TRAININGSDATEN", "NO TRAINING DATA YET", "AÚN NO HAY DATOS"),
    "spiele_gesamt": ("{n} SPIELE", "{n} GAMES", "{n} PARTIDAS"),
    "png": ("ALS PNG SPEICHERN", "SAVE PNG", "GUARDAR PNG"),
    "gespeichert": ("GESPEICHERT ALS {d}", "SAVED AS {d}", "GUARDADO COMO {d}"),
    "plot_hilfe": ("FARBIGE STREIFEN = KURSSTUFEN", "SHADED STRIPES = COURSE STAGES", "FRANJAS = ETAPAS DEL CURSO"),
    # Einstellungen
    "zeile_sprache": ("SPRACHE", "LANGUAGE", "IDIOMA"),
    "zeile_thema": ("FARBEN", "THEME", "TEMA"),
    "zeile_ton": ("TON", "SOUND", "SONIDO"),
    "thema_nacht": ("NACHT", "NIGHT", "NOCHE"),
    "thema_retro": ("RETRO-GRÜN", "RETRO GREEN", "VERDE RETRO"),
    "an": ("AN", "ON", "SÍ"),
    "aus": ("AUS", "OFF", "NO"),
    # Fußzeilen
    "stumm": ("M: STUMM", "M: MUTE", "M: SILENCIO"),
    "ton_an": ("M: TON AN", "M: SOUND ON", "M: SONIDO"),
    "sprache": ("L: SPRACHE", "L: LANGUAGE", "L: IDIOMA"),
    "pfeile": ("PFEILE: WÄHLEN", "ARROWS: CHOOSE", "FLECHAS: ELEGIR"),
    "enter": ("ENTER: START", "ENTER: START", "ENTER: EMPEZAR"),
    "esc_ende": ("ESC: ENDE", "ESC: QUIT", "ESC: SALIR"),
    "esc_menue": ("ESC: MENÜ", "ESC: MENU", "ESC: MENÚ"),
    "esc_zurueck": ("ESC: ZURÜCK", "ESC: BACK", "ESC: ATRÁS"),
}
NAMEN = {"du": ("DU", "YOU", "TÚ"), "zufall": ("ZUFALL", "RANDOM", "AZAR"), "leicht": ("LEICHT", "EASY", "FÁCIL"),
         "mittel": ("MITTEL", "MEDIUM", "MEDIO"), "schwer": ("SCHWER", "HARD", "DIFÍCIL"),
         "kurs": ("KURS", "COURSE", "CURSO"), "selbst": ("SICH SELBST", "ITSELF", "SÍ MISMA"),
         "dqn": ("DQN", "DQN", "DQN"), "td": ("TD", "TD", "TD"),
         "dqn_zuege": ("DQN ZÜGE", "DQN MOVES", "DQN JUGADAS"),
         "dqn_folge": ("DQN STELLUNG", "DQN AFTERSTATE", "DQN POSICIÓN")}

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
    ":": "00 0C 0C 00 0C 0C 00", "'": "04 04 08 00 00 00 00", "¡": "04 00 04 04 04 04 04", "¿": "04 00 04 0C 10 11 0E", "/": "01 02 02 04 08 08 10",
    "%": "18 19 02 04 08 13 03", "(": "02 04 08 08 08 04 02", ")": "08 04 02 02 02 04 08", "[": "0E 08 08 08 08 08 0E",
    "]": "0E 02 02 02 02 02 0E", "_": "00 00 00 00 00 00 1F", ",": "00 00 00 00 0C 04 08", "=": "00 00 1F 00 1F 00 00",
    "+": "00 04 04 1F 04 04 00", "<": "02 06 0E 1E 0E 06 02", ">": "08 0C 0E 0F 0E 0C 08", "-": "00 00 00 0E 00 00 00", " ": "00 00 00 00 00 00 00",
}.items()}



# Akzente: Grundbuchstabe + ein paar Pixel darüber (Spalte, Zeile; Zeile -2 = knapp über dem Buchstaben)
PUNKTE_OBEN, AKUT, TILDE = [(1, -2), (3, -2)], [(3, -3), (2, -2)], [(1, -3), (2, -3), (4, -3), (0, -2), (3, -2)]
AKZENTE = {"Ä": ("A", PUNKTE_OBEN), "Ö": ("O", PUNKTE_OBEN), "Ü": ("U", PUNKTE_OBEN), "Á": ("A", AKUT),
           "É": ("E", AKUT), "Í": ("I", AKUT), "Ó": ("O", AKUT), "Ú": ("U", AKUT), "Ñ": ("N", TILDE)}


def text_breite(text, px):
    return (len(text) * 6 - 1) * px


def schreibe(flaeche, text, x, y, px=3, farbe=None, mittig=False, rechts=False):
    farbe = CREME if farbe is None else farbe
    text = text.upper()
    if mittig:
        x -= text_breite(text, px) // 2
    elif rechts:
        x -= text_breite(text, px)
    for zeichen in text:
        if zeichen in AKZENTE:
            zeichen, pixel = AKZENTE[zeichen]
            for dx, dy in pixel:
                pygame.draw.rect(flaeche, farbe, (x + dx * px, y + dy * px, px, px))
        for j, zeile in enumerate(SCHRIFT.get(zeichen, SCHRIFT["?"])):
            for i in range(5):
                if zeile & (16 >> i):
                    pygame.draw.rect(flaeche, farbe, (x + i * px, y + j * px, px, px))
        x += 6 * px


def passende_groesse(text, breite, groesste=4, kleinste=2):
    """Größte Schriftgröße, bei der der Text in die Breite passt."""
    for px in range(groesste, kleinste - 1, -1):
        if text_breite(text.upper(), px) <= breite:
            return px
    return kleinste


def kasten(flaeche, rect, fuellung, rand=None, dicke=PX):
    """Rechteck mit abgeknabberten Ecken, wie in alten Spielen."""
    rand = KOHLE if rand is None else rand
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


# ---------- Training im Hintergrund ----------
class Training:
    """Startet dqn.py oder td.py als eigenes Programm und liest mit, was es ausgibt.
    So bleibt das Spiel flüssig, und das Training läuft genau wie im Terminal."""
    ZEILE = re.compile(r"Spiel\s+(\d+)/(\d+) gegen (\w+) \| letzte 100: (\d+) Siege, (\d+) Remis, (\d+) Nied")
    TEST = re.compile(r"gegen (\w+)\s*: (\d+) Siege, (\d+) Remis, (\d+) Nied")
    LOG = re.compile(r"Log: (\S+\.csv)")

    def __init__(self):
        self.prozess = None
        self.art = self.methode = None

    def starte(self, methode, art, argumente):
        """art: "train" oder "test"."""
        if os.path.exists(STOPDATEI):
            os.remove(STOPDATEI)
        self.methode, self.art, self.start = methode, art, time.time()
        self.punkte, self.test, self.gesamt, self.ausgabe = [], [], 0, deque(maxlen=20)
        self.fertig = self.gestoppt = self.stoppt = False
        self.rueckgabe, self.nachrichten, self.ende, self.logdatei = None, queue.Queue(), None, None
        umgebung = dict(os.environ, PYTHONIOENCODING="utf-8")
        extra = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        self.prozess = subprocess.Popen([sys.executable, "-u", f"{methode}.py", art, *argumente],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace", env=umgebung, **extra)
        print(">>>", methode, art, " ".join(argumente))
        threading.Thread(target=self.mitlesen, args=(self.prozess, self.nachrichten), daemon=True).start()

    @staticmethod
    def mitlesen(prozess, nachrichten):
        for zeile in prozess.stdout:
            nachrichten.put(zeile.rstrip())
        nachrichten.put(None)                                  # Programm ist fertig

    def laeuft(self):
        return self.prozess is not None and not self.fertig

    def aktualisiere(self):
        if self.prozess is None:
            return
        while not self.nachrichten.empty():
            zeile = self.nachrichten.get()
            if zeile is None:
                self.fertig, self.rueckgabe, self.ende = True, self.prozess.wait(), time.time()
                if os.path.exists(STOPDATEI):
                    os.remove(STOPDATEI)
                continue
            print(zeile)                                       # wie im Terminal mitlesen
            if zeile.strip():
                self.ausgabe.append(zeile.strip())
            if (m := self.ZEILE.search(zeile)):
                spiel, gesamt, gegner, s, r, n = m.groups()
                self.gesamt = int(gesamt)
                self.punkte.append((int(spiel), gegner, int(s), int(r), int(n)))
            elif (m := self.TEST.search(zeile)):
                self.test.append((m[1], int(m[2]), int(m[3]), int(m[4])))
            elif (m := self.LOG.search(zeile)):
                self.logdatei = m[1]
            elif zeile.startswith("Gestoppt"):
                self.gestoppt = True

    def stop(self):
        if self.art == "train":
            open(STOPDATEI, "w").close()                       # Training hört nach dem Spiel auf und speichert
            self.stoppt = True
        elif self.laeuft():
            self.prozess.terminate()

    def fortschritt(self):
        return self.punkte[-1][0] / self.gesamt if self.punkte and self.gesamt else 0.0

    def fehlerzeile(self):
        return self.ausgabe[-1] if self.ausgabe else "?"

    def beenden(self):
        """Beim Schließen des Spiels: Training sauber stoppen, damit das Modell gespeichert wird."""
        if not self.laeuft():
            return
        self.stop()
        try:
            self.prozess.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.prozess.terminate()


# ---------- Das Spiel ----------
class Spiel:
    HAUPT = [pygame.Rect(90, 290 + i * 80, 380, 60) for i in range(4)]
    GEGNERWAHL = [pygame.Rect(90, 190 + i * 80, 380, 60) for i in range(4)]
    DUELL = {DU: pygame.Rect(90, 210, 380, 64), ER: pygame.Rect(90, 360, 380, 64)}
    DUELL_START = pygame.Rect(150, 500, 260, 70)
    TRAIN_Y = [112 + i * 54 for i in range(len(TRAIN_ZEILEN))]
    EINST_ZEILEN, EINST_Y = ["sprache", "thema", "ton"], [200, 290, 380]
    START_KNOPF = pygame.Rect(110, 585, 340, 64)
    KNOPFREIHEN = {1: [START_KNOPF],
                   2: [pygame.Rect(30, 585, 240, 64), pygame.Rect(290, 585, 240, 64)],
                   3: [pygame.Rect(30, 585, 160, 64), pygame.Rect(200, 585, 160, 64), pygame.Rect(370, 585, 160, 64)]}

    def __init__(self):
        pygame.init()
        self.bild = pygame.display.set_mode((BREITE, HOEHE), pygame.SCALED | pygame.RESIZABLE)
        pygame.display.set_caption("Mühle")
        self.klang = Klang()
        self.sprache, self.thema = "en", "nacht"
        self.lade_einstellungen()
        setze_thema(self.thema)
        self.lade_bilder()
        self.uhr, self.laeuft, self.szene, self.hinweis = pygame.time.Clock(), True, "haupt", None
        self.env, self.methode, self.duell, self.tempo = None, 0, [ALLE.index("dqn"), ALLE.index("td")], 1
        self.paarung, self.punkte, self.zurueck = None, {DU: 0, ER: 0}, "spielen"
        self.ende_gemeldet = False
        self.animationen, self.anim_start = [], None
        self.trainer, self.train_ansicht, self.zeile_train, self.zeile_einst = Training(), "einstellen", 0, 0
        self.train = {"methode": "td", **{m: dict(TRAIN_STANDARD[m]) for m in METHODEN}}
        self.plot_datei, self.plot_zurueck, self.plot_meldung = None, "einstellen", None
        self.log_cache, self.log_zeit, self.log_daten = [], 0.0, {}

    # ----- Sprache und Einstellungen -----
    def t(self, schluessel, **werte):
        """Text in der gewählten Sprache"""
        text = TEXTE[schluessel][SPALTE[self.sprache]]
        return text.format(**werte) if werte else text

    def name(self, art):
        if art.startswith("fehler"):                               # Kursstufe, z. B. fehler40
            return self.t("stufe", p=art[6:])
        return NAMEN[art][SPALTE[self.sprache]] if art in NAMEN else art.upper()

    def lade_einstellungen(self):
        try:
            with open(EINSTELLUNGEN, encoding="utf-8") as f:
                e = json.load(f)
            self.sprache = e.get("sprache", "en") if e.get("sprache") in SPRACHEN else "en"
            self.thema = e.get("thema", "nacht") if e.get("thema") in THEMEN else "nacht"
            self.klang.an = bool(e.get("ton", True)) and bool(self.klang.klaenge)
        except (OSError, ValueError):
            pass                                                   # beim ersten Start gibt es die Datei noch nicht

    def speichere_einstellungen(self):
        try:
            with open(EINSTELLUNGEN, "w", encoding="utf-8") as f:
                json.dump({"sprache": self.sprache, "thema": self.thema, "ton": self.klang.an}, f)
        except OSError:
            pass

    def sprache_wechseln(self, richtung=1):
        self.sprache = SPRACHEN[(SPRACHEN.index(self.sprache) + richtung) % len(SPRACHEN)]
        self.speichere_einstellungen()

    def ton_wechseln(self):
        self.klang.an = not self.klang.an and bool(self.klang.klaenge)
        self.speichere_einstellungen()

    def thema_wechseln(self):
        self.thema = "retro" if self.thema == "nacht" else "nacht"
        setze_thema(self.thema)
        self.lade_bilder()
        self.speichere_einstellungen()

    def jetzt(self):
        return pygame.time.get_ticks()

    # ----- Bilder -----
    @staticmethod
    def umfaerben(flaeche, namen):
        """Färbt deine Bilder ins aktuelle Farbschema um (im Nacht-Schema ändert sich nichts)."""
        rgb = pygame.surfarray.pixels3d(flaeche)
        alpha = pygame.surfarray.pixels_alpha(flaeche) if flaeche.get_flags() & pygame.SRCALPHA else None
        treffer = []
        for name in namen:
            maske = np.abs(rgb.astype(int) - BILDFARBEN[name]).sum(axis=2) < 40
            if alpha is not None:
                maske &= alpha > 0
            treffer.append((maske, globals()[name]))
        for maske, farbe in treffer:
            rgb[maske] = farbe
        del rgb, alpha

    def lade_bilder(self):
        brett = pygame.transform.scale(pygame.image.load("MühleBrett.png").convert(), (500, 500))
        self.umfaerben(brett, ["CREME", "KOHLE"])
        self.brett = brett
        self.steine = {}
        for seite, datei, farbe in ((DU, "Schwarz.png", "SCHWARZ"), (ER, "Weiss.png", "GELB")):
            stein = pygame.transform.scale(pygame.image.load(datei).convert_alpha(), (50, 50))
            self.umfaerben(stein, [farbe])
            self.steine[seite] = stein
        maske = pygame.mask.from_surface(self.steine[DU])
        self.steine["blitz"] = maske.to_surface(setcolor=WEISS, unsetcolor=(0, 0, 0, 0))
        self.umriss = maske.to_surface(setcolor=KOHLE, unsetcolor=(0, 0, 0, 0))
        self.ring = maske.to_surface(setcolor=WEISS, unsetcolor=(0, 0, 0, 0))
        for seite, glanz in ((DU, GLANZ_DU), (ER, GLANZ_ER)):     # Glanzpunkt oben links
            for x, y in ((15, 10), (10, 15), (15, 15)):
                self.steine[seite].fill(glanz, (x, y, PX, PX))
        self.geist = pygame.Surface((60, 60), pygame.SRCALPHA)   # Vorschau: grün-weiß gerasterter Stein mit Umriss
        for dx, dy in ((0, PX), (2 * PX, PX), (PX, 0), (PX, 2 * PX)):
            self.geist.blit(self.umriss, (dx, dy))
        self.geist.blit(maske.to_surface(setcolor=GRUEN, unsetcolor=(0, 0, 0, 0)), (PX, PX))
        for x in range(0, 50, PX):
            for y in range(0, 50, PX):
                if (x + y) // PX % 2 and self.steine[DU].get_at((x, y)).a:
                    self.geist.fill(WEISS, (x + PX, y + PX, PX, PX))
        pygame.display.set_icon(self.steine[ER])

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
    @staticmethod
    def lade(art):
        if art == "du":
            return None
        if art in METHODEN:                                    # erst hier, weil PyTorch langsam lädt
            return importlib.import_module(art).lade_spieler()
        return make_npc(art)

    def starte(self, schwarz, gelb):
        """Beide sind "du" oder eine Methode, z. B. starte("du", "mittel") oder starte("dqn", "td")."""
        art = schwarz
        self.zurueck = "spielen" if schwarz == "du" else "duell"
        try:
            if schwarz in METHODEN or gelb in METHODEN:
                self.lade_text(self.t("laden"))
            self.spieler = {}
            for seite, art in ((DU, schwarz), (ER, gelb)):
                self.spieler[seite] = self.lade(art)
        except Exception as fehler:
            print("Konnte nicht geladen werden:", art, "-", fehler)
            fehlt = isinstance(fehler, FileNotFoundError)
            self.hinweis = ("fehlt", {"art": art}) if fehlt else ("fehler", {})   # Text erst beim Zeichnen
            self.szene = self.zurueck
            self.klang.spiele("fehler")
            return
        if (schwarz, gelb) != self.paarung:
            self.paarung, self.punkte, self.tempo = (schwarz, gelb), {DU: 0, ER: 0}, 1
        self.hinweis, self.szene, self.env = None, "spiel", MillEnv()
        # Zwei gelernte Modelle spielen sonst immer exakt dieselbe Partie: je zwei Zufallszüge am Anfang
        self.zufallszuege = 4 if schwarz in METHODEN and gelb in METHODEN else 0
        self.sicht = [0] * 24                                  # was gerade zu sehen ist (hinkt bei Animationen nach)
        self.auswahl, self.animationen, self.anim_start, self.ende_gemeldet = None, [], None, False
        self.npc_ab = self.jetzt() + NPC_PAUSE
        self.klang.spiele("start")

    def zuschauen(self):
        return self.spieler[DU] is not None

    def lade_text(self, text):
        self.hintergrund()
        schreibe(self.bild, text, BREITE // 2, HOEHE // 2, 4, GELB, mittig=True)
        pygame.display.flip()

    def du_bist_dran(self):
        return self.env.isFinished() == 0 and self.spieler[self.env.isPlaying] is None and not self.animationen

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
        if self.zufallszuege and self.env.moveNeeded == 0:
            self.zufallszuege -= 1
            aktion = int(random.choice(list(self.env.getValidMoves())))
        else:
            aktion = self.spieler[self.env.isPlaying].act(self.env)
        self.auswahl = aktion if waehlt else None
        if waehlt:
            self.klang.spiele("waehlen")
        self.teilaktion(aktion)
        self.npc_ab = self.jetzt() + NPC_PAUSE / self.tempo

    def aktualisiere(self):
        self.trainer.aktualisiere()
        if self.szene != "spiel":
            return
        if self.animationen:
            anim = self.animationen[0]
            if self.anim_start is None:
                self.anim_start = self.jetzt()
                self.klang.spiele(anim.ton)
                anim.start(self)
            elif (self.jetzt() - self.anim_start) * self.tempo >= anim.dauer:
                anim.ende(self)
                self.animationen.pop(0)
                self.anim_start = None
                self.npc_ab = self.jetzt() + NPC_PAUSE / self.tempo
        elif self.env.isFinished() != 0:
            if not self.ende_gemeldet:
                ende = int(self.env.isFinished())
                self.ende_gemeldet, self.auswahl = True, None
                if ende in self.punkte:
                    self.punkte[ende] += 1
                self.klang.spiele("remis" if ende == 2 else "verloren" if ende == ER and not self.zuschauen() else "sieg")
        elif self.spieler[self.env.isPlaying] is not None and self.jetzt() >= self.npc_ab:
            self.npc_zug()

    # ----- Training steuern -----
    def wert(self, zeile):
        if zeile == "methode":
            return self.train["methode"]
        return self.train[self.train["methode"]].get(zeile)

    def werte(self, zeile):
        if zeile == "gegner" and self.train["methode"] != "td":
            return [g for g in TRAIN_WERTE["gegner"] if g != "selbst"]   # gegen sich selbst kann nur TD
        return TRAIN_WERTE[zeile]

    def wert_text(self, zeile):
        w = self.wert(zeile)
        if w is None:
            return "-"
        if zeile in ("methode", "gegner"):
            return self.name(w)
        if zeile in ("anfang", "symmetrie"):
            return self.t(w)
        if zeile == "alpha":
            return f"{w:.4f}".rstrip("0")
        return f"{w:g}"

    def aendern(self, zeile, richtung):
        w = self.wert(zeile)
        if w is None:
            self.klang.spiele("fehler")
            return
        liste = self.werte(zeile)
        neu = liste[(liste.index(w) + richtung) % len(liste)] if w in liste else liste[0]
        if zeile == "methode":
            self.train["methode"] = neu
        else:
            self.train[self.train["methode"]][zeile] = neu
        self.hinweis = None
        self.klang.spiele("waehlen")

    def training_starten(self):
        m, w = self.train["methode"], self.train[self.train["methode"]]
        if w["anfang"] == "weiter" and not os.path.exists(f"{m}.pt"):
            self.hinweis = ("kein_modell", {"m": m})
            self.klang.spiele("fehler")
            return
        argumente = ["--gegner", w["gegner"], "--spiele", str(w["spiele"]), "--gamma", str(w["gamma"]),
                     "--lernrate", str(w["alpha"]), "--stopdatei", STOPDATEI]
        if m == "td":
            argumente += ["--lambda", str(w["lambda"])] + (["--ohne-symmetrie"] if w["symmetrie"] == "aus" else [])
        if w["anfang"] == "weiter":
            argumente.append("--weiter")
        self.trainer.starte(m, "train", argumente)
        self.train_ansicht, self.hinweis = "lauf", None
        self.klang.spiele("start")

    def test_starten(self, methode=None):
        self.trainer.starte(methode or self.trainer.methode, "test", [])
        self.train_ansicht, self.hinweis = "lauf", None
        self.klang.spiele("start")

    # ----- Lernkurven aus den Logdateien -----
    def logs(self):
        """Alle Trainings-Logs im Ordner, neueste zuerst (wird höchstens einmal pro Sekunde neu gesucht)."""
        if time.time() - self.log_zeit > 1:
            gefunden = []
            for datei in glob.glob("*.csv"):
                try:
                    with open(datei, encoding="utf-8", errors="replace") as f:
                        if f.readline().startswith("gegner,spiel,siege"):
                            gefunden.append((os.path.getmtime(datei), datei))
                except OSError:
                    continue
            self.log_cache, self.log_zeit = [d for _, d in sorted(gefunden, reverse=True)], time.time()
        return self.log_cache

    @staticmethod
    def log_methode(datei):
        """Welche Methode hat das Log geschrieben? "dqn_folge_log_..." -> dqn_folge, altes "log_..." -> dqn"""
        if datei.startswith("log_"):
            return "dqn"
        return next((m for m in sorted(METHODEN, key=len, reverse=True) if datei.startswith(m + "_log_")), None)

    def log_name(self, datei):
        m = re.search(r"log_\d\d(\d\d)(\d\d)(\d\d)_(\d\d)(\d\d)\d\d\.csv$", datei)
        methode = self.log_methode(datei)
        if m and methode:
            return f"{self.name(methode)} {m[3]}.{m[2]}.{m[1]} {m[4]}:{m[5]}"
        return os.path.splitext(datei)[0]

    def lade_log(self, datei):
        """Liest ein Log: (x, gegner, siege, remis, niederlagen) pro 100 Spiele, dazu die Lernparameter."""
        try:
            stempel = os.path.getmtime(datei)
            if datei in self.log_daten and self.log_daten[datei][0] == stempel:
                return self.log_daten[datei][1]
            with open(datei, encoding="utf-8", errors="replace", newline="") as f:
                zeilen = list(csv.DictReader(f))
        except OSError:
            return [], {}
        punkte, versatz, letztes, x = [], 0, 0, 0
        for z in zeilen:
            try:
                spiel = int(z["spiel"])
                werte = int(z["siege"]), int(z["remis"]), int(z["niederlagen"])
            except (KeyError, TypeError, ValueError):
                continue
            if spiel <= letztes:                               # mehrere Läufe in einer Datei (--weiter)
                versatz = x
            x, letztes = versatz + spiel, spiel
            punkte.append((x, z.get("gegner") or "?", *werte))
        params = {k: zeilen[-1][k] for k in ("lambda", "gamma", "lernrate", "symmetrie") if zeilen and zeilen[-1].get(k)}
        self.log_daten[datei] = (stempel, (punkte, params))
        return punkte, params

    def plot_oeffnen(self, datei=None):
        logs = self.logs()
        if not logs:
            self.klang.spiele("fehler")
            return
        if datei not in logs:                                  # sonst den neuesten Lauf der gewählten Methode
            datei = next((d for d in logs if self.log_methode(d) == self.train["methode"]), logs[0])
        self.plot_datei, self.plot_zurueck, self.plot_meldung = datei, self.train_ansicht, None
        self.train_ansicht = "plot"
        self.klang.spiele("waehlen")

    def log_wechseln(self, _zeile, richtung):
        logs = self.logs()
        if logs:
            i = logs.index(self.plot_datei) if self.plot_datei in logs else 0
            self.plot_datei, self.plot_meldung = logs[(i + richtung) % len(logs)], None
            self.klang.spiele("waehlen")

    def plot_speichern(self):
        """Speichert nur die Grafik (Kurve, Parameter, Legende) auf hellem Grund, doppelt so groß, z. B. für die Hausarbeit."""
        punkte, params = self.lade_log(self.plot_datei)
        flaeche, bildschirm = pygame.Surface((520, 420)), self.bild
        self.bild = flaeche                                    # alle Zeichenfunktionen malen jetzt auf die Grafik
        flaeche.fill(CREME)
        schreibe(flaeche, self.plot_info(punkte, params), 260, 14, 2, KOHLE, mittig=True)
        self.zeichne_linien(pygame.Rect(10, 40, 500, 330), punkte, schatten=False)
        self.zeichne_legende(388, KOHLE)
        self.bild = bildschirm
        name = "kurve_" + os.path.splitext(self.plot_datei)[0] + ".png"
        pygame.image.save(pygame.transform.scale(flaeche, (1040, 840)), name)
        self.plot_meldung = name
        print("Lernkurve gespeichert:", name)
        self.klang.spiele("setzen")

    def train_knoepfe(self):
        """Welche Knöpfe unten auf dem Trainingsbildschirm gerade passen: Liste aus (Aktion, Rechteck)."""
        if self.train_ansicht == "einstellen":
            m = self.train["methode"]
            aktionen = ["train_start"] + (["testen"] if os.path.exists(f"{m}.pt") else []) \
                + (["plot"] if self.logs() else [])
        elif self.train_ansicht == "plot":
            aktionen = ["png"] if self.logs() else []
        elif self.trainer.laeuft():
            aktionen = ["stopp"]
        else:
            aktionen = ["neues_training", "testen"] + (["plot"] if self.logs() else [])
        return list(zip(aktionen, self.KNOPFREIHEN.get(len(aktionen), [])))

    def train_aktion(self, aktion):
        if aktion == "train_start":
            self.training_starten()
        elif aktion == "testen":
            self.test_starten(self.train["methode"] if self.train_ansicht == "einstellen" else None)
        elif aktion == "plot":
            self.plot_oeffnen(self.trainer.logdatei if self.train_ansicht == "lauf" else None)
        elif aktion == "stopp":
            self.trainer.stop()
            self.klang.spiele("waehlen")
        elif aktion == "neues_training":
            self.trainer.art, self.train_ansicht = None, "einstellen"
            self.klang.spiele("waehlen")
        elif aktion == "png":
            self.plot_speichern()

    # ----- Eingaben -----
    def feld_unter(self, pos):
        for feld, (x, y) in enumerate(PUNKTE):
            if abs(pos[0] - BRETT_X - x) <= 30 and abs(pos[1] - BRETT_Y - y) <= 30:
                return feld
        return None

    @staticmethod
    def pfeile(rect):
        """Klickflächen für < und > in einem Knopf mit Zahl oder Stein davor"""
        return pygame.Rect(rect.x + 60, rect.y, 52, rect.h), pygame.Rect(rect.right - 56, rect.y, 56, rect.h)

    @staticmethod
    def waehler_rect(y):
        return pygame.Rect(250, y, 280, 48)

    @staticmethod
    def pfeile_rand(rect):
        """Klickflächen für < und > in einem Einstellungs-Wähler"""
        return pygame.Rect(rect.x, rect.y, 50, rect.h), pygame.Rect(rect.right - 50, rect.y, 50, rect.h)

    def gehe(self, szene):
        self.szene, self.hinweis = szene, None
        self.klang.spiele("waehlen")

    def haupt_wahl(self, i):
        if i == 1 and not self.trainer.laeuft() and self.trainer.art is None:
            self.train_ansicht = "einstellen"
        self.gehe(("spielen", "training", "duell", "einstellungen")[i])

    def gegner_wahl(self, i):
        self.starte("du", ("leicht", "mittel", "schwer")[i] if i < 3 else METHODEN[self.methode])

    def blaettern(self, richtung, seite=None):
        if seite is None:
            self.methode = (self.methode + richtung) % len(METHODEN)
        else:
            i = 0 if seite == DU else 1
            self.duell[i] = (self.duell[i] + richtung) % len(ALLE)
        self.klang.spiele("waehlen")

    def duell_start(self):
        self.paarung = None                                    # neuer Wettkampf: Stand wieder 0:0
        self.starte(*(ALLE[i] for i in self.duell))

    def einstellung_aendern(self, zeile, richtung):
        if zeile == "sprache":
            self.sprache_wechseln(richtung)
        elif zeile == "thema":
            self.thema_wechseln()
        else:
            self.ton_wechseln()
        self.klang.spiele("waehlen")

    def zeilen_taste(self, e, zeilen, auswahl, aendern):
        """Pfeiltasten in einer Liste von Wählern. Gibt die neue ausgewählte Zeile zurück."""
        if e.key == pygame.K_UP:
            auswahl = (auswahl - 1) % len(zeilen)
        elif e.key == pygame.K_DOWN:
            auswahl = (auswahl + 1) % len(zeilen)
        elif e.key in (pygame.K_LEFT, pygame.K_RIGHT):
            aendern(zeilen[auswahl], 1 if e.key == pygame.K_RIGHT else -1)
        return auswahl

    def taste(self, e):
        if e.key == pygame.K_l:
            self.sprache_wechseln()
        elif e.key == pygame.K_m:
            self.ton_wechseln()
        elif e.key == pygame.K_ESCAPE and self.szene == "training" and self.train_ansicht == "plot":
            self.train_ansicht = self.plot_zurueck
        elif e.key == pygame.K_ESCAPE:
            if self.szene == "haupt":
                self.laeuft = False
            self.szene, self.hinweis = (self.zurueck if self.szene == "spiel" else "haupt"), None
        elif self.szene == "haupt" and e.unicode in ("1", "2", "3", "4"):
            self.haupt_wahl(int(e.unicode) - 1)
        elif self.szene == "spielen":
            if e.unicode in ("1", "2", "3", "4"):
                self.gegner_wahl(int(e.unicode) - 1)
            elif e.key in (pygame.K_LEFT, pygame.K_RIGHT):
                self.blaettern(1 if e.key == pygame.K_RIGHT else -1)
        elif self.szene == "training" and self.train_ansicht == "einstellen":
            if e.key == pygame.K_RETURN:
                self.training_starten()
            else:
                self.zeile_train = self.zeilen_taste(e, TRAIN_ZEILEN, self.zeile_train, self.aendern)
        elif self.szene == "training" and self.train_ansicht == "plot":
            if e.key in (pygame.K_LEFT, pygame.K_RIGHT):
                self.log_wechseln(None, 1 if e.key == pygame.K_RIGHT else -1)
        elif self.szene == "einstellungen":
            self.zeile_einst = self.zeilen_taste(e, self.EINST_ZEILEN, self.zeile_einst, self.einstellung_aendern)
        elif self.szene == "duell":
            if e.key in (pygame.K_RETURN, pygame.K_SPACE):
                self.duell_start()
        elif self.szene == "spiel":
            if e.key == pygame.K_SPACE and self.ende_gemeldet:
                self.starte(*self.paarung)
            elif e.key == pygame.K_t and self.zuschauen():
                self.tempo = {1: 2, 2: 4, 4: 1}[self.tempo]

    def zeilen_klick(self, pos, zeilen, ys, aendern):
        """Klick in eine Liste von Wählern. Gibt die angeklickte Zeile zurück (oder None)."""
        for i, (zeile, y) in enumerate(zip(zeilen, ys)):
            links, rechts = self.pfeile_rand(self.waehler_rect(y))
            if links.collidepoint(pos):
                aendern(zeile, -1)
            elif rechts.collidepoint(pos):
                aendern(zeile, 1)
            elif not pygame.Rect(20, y, 520, 48).collidepoint(pos):
                continue
            return i
        return None

    def mausklick(self, pos):
        if self.szene == "haupt":
            for i, rect in enumerate(self.HAUPT):
                if rect.collidepoint(pos):
                    self.haupt_wahl(i)
        elif self.szene == "spielen":
            for i, rect in enumerate(self.GEGNERWAHL):
                if rect.collidepoint(pos):
                    links, rechts = self.pfeile(rect)
                    if i == 3 and links.collidepoint(pos):
                        self.blaettern(-1)
                    elif i == 3 and rechts.collidepoint(pos):
                        self.blaettern(1)
                    else:
                        self.gegner_wahl(i)
        elif self.szene == "training":
            if self.train_ansicht == "einstellen":
                i = self.zeilen_klick(pos, TRAIN_ZEILEN, self.TRAIN_Y, self.aendern)
                if i is not None:
                    self.zeile_train = i
            elif self.train_ansicht == "plot":
                self.zeilen_klick(pos, ["log"], [self.PLOT_Y], self.log_wechseln)
            for aktion, rect in self.train_knoepfe():
                if rect.collidepoint(pos):
                    self.train_aktion(aktion)
                    break
        elif self.szene == "einstellungen":
            i = self.zeilen_klick(pos, self.EINST_ZEILEN, self.EINST_Y, self.einstellung_aendern)
            if i is not None:
                self.zeile_einst = i
        elif self.szene == "duell":
            for seite, rect in self.DUELL.items():
                links, rechts = self.pfeile(rect)
                if links.collidepoint(pos):
                    self.blaettern(-1, seite)
                elif rechts.collidepoint(pos):
                    self.blaettern(1, seite)
            if self.DUELL_START.collidepoint(pos):
                self.duell_start()
        elif self.ende_gemeldet:
            self.starte(*self.paarung)
        else:
            feld = self.feld_unter(pos)
            if feld is not None:
                self.klick(feld)

    def eingaben(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.laeuft = False
            elif e.type == pygame.KEYDOWN:
                self.taste(e)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                self.mausklick(e.pos)

    # ----- Zeichnen: Bausteine -----
    def hintergrund(self):
        self.bild.fill(NACHT)
        for x in range(0, BREITE, 40):
            for y in range(0, HOEHE, 40):
                if (x + y) // 40 % 2:
                    pygame.draw.rect(self.bild, NACHT2, (x, y, 40, 40))

    def ueberschrift(self, text, y, groesste=7):
        px = passende_groesse(text, 500, groesste)
        schreibe(self.bild, text, BREITE // 2 + px, y + px, px, SCHWARZ, mittig=True)
        schreibe(self.bild, text, BREITE // 2, y, px, GELB, mittig=True)

    def fusszeile(self, text, y=HOEHE - 36):
        schreibe(self.bild, text, BREITE // 2, y, 2, GRAU, mittig=True)

    def zeige_hinweis(self, y):
        if self.hinweis:
            schreibe(self.bild, self.t(self.hinweis[0], **self.hinweis[1]), BREITE // 2, y, 2, WARNUNG, mittig=True)

    def gleiche_groesse(self, texte, rect, zahl=False):
        """Eine Schriftgröße für mehrere Knöpfe, damit sie gleich aussehen"""
        return min(passende_groesse(t, rect.w - (82 if zahl else 30)) for t in texte)

    def knopf(self, rect, text=None, zahl=None, waehler=None, px=None):
        """Normaler Knopf (text) oder Wähler mit Pfeilen (waehler = Name in der Mitte)"""
        maus = pygame.mouse.get_pos()
        an = rect.collidepoint(maus)
        kasten(self.bild, rect.move(PX, PX), SCHWARZ, SCHWARZ)
        r = rect.move(PX, PX) if an and waehler is None else rect      # Knopf wird "gedrückt"
        kasten(self.bild, r, GELB if an and waehler is None else CREME)
        if zahl:
            schreibe(self.bild, zahl, r.x + 24, r.centery - 14, 4, ROT)
        if waehler is None:
            px = px or passende_groesse(text, r.w - (82 if zahl else 30))
            y = r.centery - 7 * px // 2
            if zahl:
                schreibe(self.bild, text, r.x + 72, y, px, KOHLE)
            else:
                schreibe(self.bild, text, r.centerx, y, px, KOHLE, mittig=True)
            return
        links, rechts = self.pfeile(rect)
        mitte = pygame.Rect(links.right, rect.y, rechts.x - links.right, rect.h)
        if zahl and mitte.collidepoint(maus):
            pygame.draw.rect(self.bild, GELB, mitte.inflate(0, -2 * PX))
        for pfeil, zeichen in ((links, "<"), (rechts, ">")):
            schreibe(self.bild, zeichen, pfeil.centerx, r.centery - 14, 4, ROT if pfeil.collidepoint(maus) else KOHLE,
                     mittig=True)
        px = passende_groesse(waehler, mitte.w - 10)
        schreibe(self.bild, waehler, mitte.centerx, r.centery - 7 * px // 2, px, KOHLE, mittig=True)

    def zeichne_zeile(self, y, beschriftung, wert, ausgewaehlt, aktiv=True):
        """Eine Einstellung: Beschriftung links, Wähler < wert > rechts"""
        farbe = GELB if ausgewaehlt else CREME
        if ausgewaehlt:
            schreibe(self.bild, ">", 18, y + 14, 3, GELB)
        schreibe(self.bild, beschriftung, 40, y + 14, passende_groesse(beschriftung, 200, 3), farbe)
        rect = self.waehler_rect(y)
        maus = pygame.mouse.get_pos()
        kasten(self.bild, rect.move(PX, PX), SCHWARZ, SCHWARZ)
        kasten(self.bild, rect, CREME if aktiv else GRAU, GELB if ausgewaehlt else KOHLE)
        if aktiv:
            for pfeil, zeichen in zip(self.pfeile_rand(rect), "<>"):
                schreibe(self.bild, zeichen, pfeil.centerx, rect.y + 14, 3, ROT if pfeil.collidepoint(maus) else KOHLE,
                         mittig=True)
        px = passende_groesse(wert, rect.w - 110, 3)
        schreibe(self.bild, wert, rect.centerx, rect.centery - 7 * px // 2, px, KOHLE, mittig=True)

    # ----- Zeichnen: Menüs -----
    def zeichne_haupt(self):
        self.hintergrund()
        schreibe(self.bild, self.t("titel"), BREITE // 2 + 8, 68, 15, SCHWARZ, mittig=True)
        schreibe(self.bild, self.t("titel"), BREITE // 2, 60, 15, GELB, mittig=True)
        schreibe(self.bild, self.t("untertitel"), BREITE // 2, 186, 3, CREME, mittig=True)
        texte = [self.t(k) for k in ("spielen", "trainieren", "duell", "einstellungen")]
        px = self.gleiche_groesse(texte, self.HAUPT[0], zahl=True)
        for i, (rect, text) in enumerate(zip(self.HAUPT, texte)):
            self.knopf(rect, text, zahl=str(i + 1), px=px)
        if self.trainer.laeuft() and self.trainer.art == "train":
            prozent = int(100 * self.trainer.fortschritt())
            schreibe(self.bild, self.t("trainiert", m=self.name(self.trainer.methode), p=prozent), BREITE // 2, 625, 2,
                     GELB, mittig=True)
        self.fusszeile("   ".join((self.ton_text(), self.t("sprache"), self.t("esc_ende"))))

    def ton_text(self):
        return self.t("stumm" if self.klang.an else "ton_an")

    def zeichne_spielen(self):
        self.hintergrund()
        self.ueberschrift(self.t("gegnerwahl"), 80, 5)
        for i, rect in enumerate(self.GEGNERWAHL):
            if i == 3:
                self.knopf(rect, zahl="4", waehler=self.t("ki") + ": " + self.name(METHODEN[self.methode]))
            else:
                self.knopf(rect, self.t("npc", name=self.name(("leicht", "mittel", "schwer")[i])), zahl=str(i + 1))
        self.zeige_hinweis(540)
        self.fusszeile(self.t("esc_zurueck"))

    def zeichne_duell(self):
        self.hintergrund()
        self.ueberschrift(self.t("duell"), 80)
        schreibe(self.bild, self.t("duell_frage"), BREITE // 2, 160, 3, GRAU, mittig=True)
        for i, (seite, rect) in enumerate(self.DUELL.items()):
            self.knopf(rect, waehler=self.name(ALLE[self.duell[i]]))
            if seite == ER:
                for dx, dy in ((-PX, 0), (PX, 0), (0, -PX), (0, PX)):
                    self.bild.blit(self.umriss, (rect.x + 10 + dx, rect.y + 7 + dy))
            self.bild.blit(self.steine[seite], (rect.x + 10, rect.y + 7))
        schreibe(self.bild, "VS", BREITE // 2, 302, 5, WARNUNG, mittig=True)
        self.zeige_hinweis(455)
        self.knopf(self.DUELL_START, self.t("start"))
        self.fusszeile(self.t("enter") + "    " + self.t("esc_zurueck"))

    def zeichne_einstellungen(self):
        self.hintergrund()
        self.ueberschrift(self.t("einstellungen"), 80)
        werte = {"sprache": SPRACHNAME[self.sprache], "thema": self.t("thema_" + self.thema),
                 "ton": self.t("an" if self.klang.an else "aus")}
        for i, (zeile, y) in enumerate(zip(self.EINST_ZEILEN, self.EINST_Y)):
            self.zeichne_zeile(y, self.t("zeile_" + zeile), werte[zeile], i == self.zeile_einst)
        # kleine Vorschau des Farbschemas
        self.bild.blit(pygame.transform.scale(self.brett, (150, 150)), (205, 470))
        for feld, seite in ((0, DU), (4, ER), (22, DU)):
            x, y = PUNKTE[feld]
            self.bild.blit(pygame.transform.scale(self.steine[seite], (15, 15)), (205 + x * 0.3 - 7, 470 + y * 0.3 - 7))
        self.fusszeile(self.t("pfeile") + "    " + self.t("esc_zurueck"))

    def zeichne_training(self):
        self.hintergrund()
        {"einstellen": self.zeichne_training_einstellen, "lauf": self.zeichne_training_lauf,
         "plot": self.zeichne_plot}[self.train_ansicht]()
        knoepfe = self.train_knoepfe()
        if knoepfe:
            px = self.gleiche_groesse([self.t(a) for a, _ in knoepfe], knoepfe[-1][1])
            for aktion, rect in knoepfe:
                self.knopf(rect, self.t(aktion), px=px)

    def zeichne_training_einstellen(self):
        self.ueberschrift(self.t("trainieren"), 30, 6)
        m = self.train["methode"]
        for i, (zeile, y) in enumerate(zip(TRAIN_ZEILEN, self.TRAIN_Y)):
            self.zeichne_zeile(y, self.t("zeile_" + zeile), self.wert_text(zeile), i == self.zeile_train,
                               self.wert(zeile) is not None)
        if self.hinweis:
            self.zeige_hinweis(548)
        else:
            zeile = TRAIN_ZEILEN[self.zeile_train]
            schluessel = "hilfe_methode_" + m if zeile == "methode" else "hilfe_" + zeile
            hilfe = self.t("nur_td") if self.wert(zeile) is None else self.t(schluessel, m=m)
            schreibe(self.bild, hilfe, BREITE // 2, 548, 2, GRAU, mittig=True)
        self.fusszeile("  ".join((self.t("pfeile"), self.t("enter"), self.t("esc_zurueck"))))

    def zeichne_training_lauf(self):
        tr, m = self.trainer, self.name(self.trainer.methode)
        sekunden = int((tr.ende or time.time()) - tr.start)
        uhr = f"{sekunden // 3600}:{sekunden // 60 % 60:02d}:{sekunden % 60:02d}" if sekunden >= 3600 \
            else f"{sekunden // 60}:{sekunden % 60:02d}"
        if tr.art == "train":
            self.ueberschrift(self.t("titel_lauf", m=m), 30, 6)
            if tr.punkte:
                spiel, gegner, s, r, n = tr.punkte[-1]
                links = self.t("spiel_von", i=spiel, n=tr.gesamt)
            else:
                links = self.t("startet")
            schreibe(self.bild, links, 30, 100, 3, CREME)
            schreibe(self.bild, self.t("zeit", z=uhr), 530, 100, 3, CREME, rechts=True)
            balken = pygame.Rect(30, 132, 500, 30)
            kasten(self.bild, balken, SCHWARZ)
            breite = einrasten((balken.w - 20) * tr.fortschritt())
            if breite:
                pygame.draw.rect(self.bild, GRUEN, (balken.x + 10, balken.y + 10, breite, balken.h - 20))
            if tr.punkte:
                schreibe(self.bild, self.t("gegen", g=self.name(gegner)), 30, 182, 3, CREME)
            schreibe(self.bild, self.t("kurve"), 30, 222, 2, GRAU)
            self.zeichne_kurve(pygame.Rect(30, 242, 500, 250), tr.punkte)
            if tr.punkte:
                schreibe(self.bild, self.t("letzte", s=s, r=r, n=n), BREITE // 2, 512, 2, CREME, mittig=True)
        else:
            self.ueberschrift(self.t("titel_test", m=m), 30, 6)
            schreibe(self.bild, self.t("testet"), 30, 100, 2, CREME)
            schreibe(self.bild, self.t("zeit", z=uhr), 530, 100, 2, CREME, rechts=True)
            self.zeichne_testtabelle(pygame.Rect(30, 150, 500, 280), tr.test)
        # Status und Knöpfe
        if tr.fertig:
            if tr.stoppt and tr.art == "test":
                status, farbe = "", GELB
            elif tr.rueckgabe != 0:
                zeile = tr.fehlerzeile()
                status, farbe = self.t("abbruch", z=zeile[-34:]), WARNUNG
            elif tr.art == "train":
                status, farbe = self.t("gestoppt" if tr.gestoppt else "fertig", d=f"{tr.methode}.pt"), GELB
            else:
                status, farbe = self.t("test_fertig"), GELB
            schreibe(self.bild, status, BREITE // 2, 548, 2, farbe, mittig=True)
            self.fusszeile(self.t("esc_zurueck"))
        else:
            if tr.stoppt:
                schreibe(self.bild, self.t("stoppt"), BREITE // 2, 548, 2, GELB, mittig=True)
            self.fusszeile(self.t("laeuft_weiter") if tr.art == "train" else self.t("esc_zurueck"))

    PLOT_Y = 100

    def zeichne_plot(self):
        self.ueberschrift(self.t("titel_plot"), 30, 6)
        logs = self.logs()
        if not logs:
            schreibe(self.bild, self.t("keine_logs"), BREITE // 2, 300, 3, GRAU, mittig=True)
            self.fusszeile(self.t("esc_zurueck"))
            return
        if self.plot_datei not in logs:
            self.plot_datei = logs[0]
        punkte, params = self.lade_log(self.plot_datei)
        self.zeichne_zeile(self.PLOT_Y, self.t("zeile_log"), self.log_name(self.plot_datei), True)
        schreibe(self.bild, self.plot_info(punkte, params), BREITE // 2, 165, 2, GRAU, mittig=True)
        self.zeichne_linien(pygame.Rect(30, 190, 500, 320), punkte)
        self.zeichne_legende(528, CREME)
        if self.plot_meldung:
            schreibe(self.bild, self.t("gespeichert", d=self.plot_meldung), BREITE // 2, 558, 2, GELB, mittig=True)
        elif len({p[1] for p in punkte}) > 1:
            schreibe(self.bild, self.t("plot_hilfe"), BREITE // 2, 558, 2, GRAU, mittig=True)
        self.fusszeile(self.t("pfeile") + "    " + self.t("esc_zurueck"))

    def plot_info(self, punkte, params):
        info = [f"{name} {params[k]}" for k, name in (("lambda", "LAMBDA"), ("gamma", "GAMMA"),
                                                      ("lernrate", self.t("zeile_alpha"))) if k in params]
        if params.get("symmetrie") == "0":                     # nur erwähnen, wenn ausgeschaltet
            info.append(self.t("ohne_sym"))
        return "  ".join(info) or self.t("spiele_gesamt", n=punkte[-1][0] if punkte else 0)   # alte Logs: ohne Parameter

    def zeichne_legende(self, y, textfarbe):
        eintraege = list(zip((GRUEN, GRAU, ROT), self.t("spalten")))
        breite = sum(text_breite(t, 2) + 40 for _, t in eintraege) - 20
        x = self.bild.get_width() // 2 - breite // 2
        for farbe, text in eintraege:
            pygame.draw.rect(self.bild, farbe, (x, y, 15, 15))
            schreibe(self.bild, text, x + 22, y + 1, 2, textfarbe)
            x += text_breite(text, 2) + 40

    def pixel_linie(self, a, b, farbe):
        """Linie aus 5x5-Pixeln, damit sie zum 8-Bit-Stil passt"""
        (xa, ya), (xb, yb) = a, b
        schritte = int(max(abs(xb - xa), abs(yb - ya)) // PX) or 1
        for k in range(schritte + 1):
            pygame.draw.rect(self.bild, farbe, (einrasten(xa + (xb - xa) * k / schritte),
                                                einrasten(ya + (yb - ya) * k / schritte), PX, PX))

    def zeichne_linien(self, rect, punkte, schatten=True):
        """Siege, Remis und Niederlagen pro 100 Spiele über den ganzen Lauf. Graue Streifen = Kursstufen."""
        if schatten:
            kasten(self.bild, rect.move(PX, PX), SCHWARZ, SCHWARZ)
        kasten(self.bild, rect, CREME)
        x0, x1, y0, y1 = rect.x + 55, rect.right - 20, rect.y + 30, rect.bottom - 35
        if not punkte:
            return
        xmax = punkte[-1][0]
        xpos = lambda spiel: x0 + (x1 - x0) * spiel / xmax       # noqa: E731
        ypos = lambda wert: y1 - (y1 - y0) * wert / 100          # noqa: E731
        # Kursstufen als Streifen, darüber der Name der Stufe
        stufen, anfang = [], 0
        for i, p in enumerate(punkte):
            if i + 1 == len(punkte) or punkte[i + 1][1] != p[1]:
                stufen.append((anfang, p[0], p[1]))
                anfang = p[0]
        if len(stufen) > 1:
            for k, (a, b, gegner) in enumerate(stufen):
                xa, xb = einrasten(xpos(a)), einrasten(xpos(b))
                if k % 2:
                    pygame.draw.rect(self.bild, GRAU_HELL, (xa, y0, xb - xa, y1 - y0))
                text = gegner[6:] + "%" if gegner.startswith("fehler") else self.name(gegner)
                if text_breite(text, 2) <= xb - xa - 4:
                    schreibe(self.bild, text, (xa + xb) // 2, rect.y + 10, 2, KOHLE, mittig=True)
        for wert in (0, 50, 100):
            y = einrasten(ypos(wert))
            schreibe(self.bild, str(wert), x0 - 10, y - 7, 2, KOHLE, rechts=True)
            if wert:
                for x in range(x0, x1, 4 * PX):
                    pygame.draw.rect(self.bild, KOHLE if wert == 50 else GRAU, (x, y, PX, PX))
        pygame.draw.rect(self.bild, KOHLE, (x0, einrasten(y1), x1 - x0, PX))
        # zu viele Punkte für die Breite? dann jeweils mehrere zusammenfassen (glättet auch etwas)
        gruppe = max(1, math.ceil(len(punkte) / ((x1 - x0) // (2 * PX))))
        gruppen = [punkte[i:i + gruppe] for i in range(0, len(punkte), gruppe)]
        for spalte, farbe in ((4, ROT), (3, GRAU), (2, GRUEN)):        # Siege zuletzt, also obenauf
            linie = [(xpos(g[-1][0]), ypos(sum(p[spalte] for p in g) / len(g))) for g in gruppen]
            if len(linie) == 1:
                linie.append(linie[0])
            for a, b in zip(linie, linie[1:]):
                self.pixel_linie(a, b, farbe)
        schreibe(self.bild, "0", x0, y1 + 12, 2, KOHLE)
        schreibe(self.bild, str(xmax), x1, y1 + 12, 2, KOHLE, rechts=True)

    def zeichne_kurve(self, rect, punkte):
        """Balken: Siege pro 100 Spiele. Neue Farbe = neuer Gegner. Gestrichelt: Ziel für die nächste Kursstufe."""
        kasten(self.bild, rect.move(PX, PX), SCHWARZ, SCHWARZ)
        kasten(self.bild, rect, CREME)
        x0, x1, y0, y1 = rect.x + 55, rect.right - 20, rect.y + 20, rect.bottom - 35
        for wert in (0, 50, 100):
            y = einrasten(y1 - (y1 - y0) * wert / 100)
            schreibe(self.bild, str(wert), x0 - 10, y - 7, 2, KOHLE, rechts=True)
            if wert:
                for x in range(x0, x1, 4 * PX):
                    pygame.draw.rect(self.bild, GRAU_HELL, (x, y, PX, PX))
        pygame.draw.rect(self.bild, KOHLE, (x0, y1, x1 - x0, PX))
        if not punkte:
            return
        gruppe = math.ceil(len(punkte) / ((x1 - x0) // (2 * PX)))   # zu viele Balken? dann zusammenfassen
        balken = [punkte[i:i + gruppe] for i in range(0, len(punkte), gruppe)]
        schlitz = max(2 * PX, (x1 - x0) // len(balken) // PX * PX)
        stufe, letzter = 0, balken[0][-1][1]
        for k, b in enumerate(balken):
            if b[-1][1] != letzter:
                stufe, letzter = stufe + 1, b[-1][1]
            siege = sum(p[2] for p in b) / len(b)
            h = einrasten((y1 - y0) * siege / 100)
            if h:
                pygame.draw.rect(self.bild, GRUEN if stufe % 2 == 0 else GRUEN2,
                                 (x0 + k * schlitz, y1 - h, schlitz - PX, h))
        if any(p[1].startswith("fehler") for p in punkte):
            y = einrasten(y1 - (y1 - y0) * 0.7)
            for x in range(x0, x1, 4 * PX):
                pygame.draw.rect(self.bild, ROT, (x, y, 2 * PX, PX))
        schreibe(self.bild, "0", x0, y1 + 12, 2, KOHLE)
        schreibe(self.bild, str(punkte[-1][0]), x1, y1 + 12, 2, KOHLE, rechts=True)

    def zeichne_testtabelle(self, rect, test):
        kasten(self.bild, rect.move(PX, PX), SCHWARZ, SCHWARZ)
        kasten(self.bild, rect, CREME)
        spalten = (rect.x + 280, rect.x + 380, rect.x + 480)
        for x, kopf in zip(spalten, self.t("spalten")):
            schreibe(self.bild, kopf, x, rect.y + 25, 2, KOHLE, rechts=True)
        for j, gegner in enumerate(("zufall", "leicht", "mittel", "schwer")):
            y = rect.y + 65 + j * 52
            ergebnis = next((e for e in test if e[0] == gegner), None)
            schreibe(self.bild, self.name(gegner), rect.x + 25, y, 3, KOHLE)
            if ergebnis is None:
                if len(test) == j and not self.trainer.fertig:
                    schreibe(self.bild, "." * (self.jetzt() // 300 % 4), spalten[0], y, 3, KOHLE, rechts=True)
                continue
            for x, zahl in zip(spalten, ergebnis[1:]):
                schreibe(self.bild, str(zahl), x, y, 3, KOHLE, rechts=True)

    # ----- Zeichnen: Spiel -----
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
        schreibe(self.bild, self.name(name), x + 71, 28, passende_groesse(self.name(name), 160, 3), KOHLE)
        schreibe(self.bild, self.t("steine", hand=hand, brett=brett), x + 71, 58, 2, KOHLE)

    def meldung(self):
        ende = int(self.env.isFinished())
        punkte = "." * (self.jetzt() // 300 % 4)
        if self.zuschauen():
            if ende and not self.animationen:
                if ende == 2:
                    return self.t("remis")
                farbe = self.t("schwarz" if ende == DU else "gelb")
                return self.t("gewinnt", farbe=farbe, name=self.name(self.paarung[0] if ende == DU else self.paarung[1]))
            return self.t("ist_dran", farbe=self.t("schwarz" if self.env.isPlaying == DU else "gelb")) + punkte
        if ende and not self.animationen:
            return self.t({DU: "gewonnen", ER: "verloren", 2: "remis"}[ende])
        if ende or self.env.isPlaying == ER:
            return self.t("gegner_dran") + punkte
        if self.env.moveNeeded == 3:
            return self.t("nimm")
        if self.env.moveNeeded == 0:
            return self.t("setze")
        if self.auswahl is not None:
            return self.t("wohin")
        return self.t("springen" if self.env.gamePhase[1] == 2 else "waehle")

    def klammern(self, feld, farbe):
        """Vier blinkende Ecken um ein Feld."""
        x, y = BRETT_X + PUNKTE[feld][0] - 25, BRETT_Y + PUNKTE[feld][1] - 25
        for ex, ey in ((0, 0), (1, 0), (0, 1), (1, 1)):
            pygame.draw.rect(self.bild, farbe, (x + ex * 35, y + ey * 45, 15, PX))
            pygame.draw.rect(self.bild, farbe, (x + ex * 45, y + ey * 35, PX, 15))

    def zeichne_spiel(self):
        self.hintergrund()
        env, blink = self.env, self.jetzt() // 250 % 2 == 0
        self.zeichne_anzeige(30, DU, self.paarung[0], env.inHand[1], env.onBoard[1])
        self.zeichne_anzeige(288, ER, self.paarung[1], env.inHand[0], env.onBoard[0])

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
            anim.zeichne(self, min((self.jetzt() - self.anim_start) * self.tempo / anim.dauer, 1))

        kasten(self.bild, (20, 630, 520, 72), SCHWARZ, CREME)
        fertig = env.isFinished() != 0 and not self.animationen
        meldung = self.meldung()
        schreibe(self.bild, meldung, BREITE // 2, 648, passende_groesse(meldung, 500, 3), GELB if fertig else CREME,
                 mittig=True)
        teile = [self.t("stand", a=self.punkte[DU], b=self.punkte[ER])] if sum(self.punkte.values()) or self.zuschauen() else []
        esc = self.t("esc_zurueck")
        if fertig:
            teile += [self.t("nochmal"), esc]
        elif self.zuschauen():
            teile += [self.t("tempo", t=self.tempo), esc]
        else:
            teile += [esc, self.ton_text()]
        fuss = "  ".join(teile)
        if text_breite(fuss, 2) > 500:                         # z. B. bei Stand 10:10 auf Deutsch
            fuss = " ".join(teile)
        self.fusszeile(fuss, 680)

    def schritt(self):
        self.eingaben()
        self.aktualisiere()
        {"haupt": self.zeichne_haupt, "spielen": self.zeichne_spielen, "training": self.zeichne_training,
         "duell": self.zeichne_duell, "einstellungen": self.zeichne_einstellungen,
         "spiel": self.zeichne_spiel}[self.szene]()
        pygame.display.flip()

    def run(self):
        while self.laeuft:
            self.schritt()
            self.uhr.tick(60)
        if self.trainer.laeuft():                              # Training sauber beenden, damit es speichert
            self.lade_text(self.t("stoppt"))
            self.trainer.beenden()
        pygame.quit()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))       # damit Bilder und Modelle immer gefunden werden
    Spiel().run()
