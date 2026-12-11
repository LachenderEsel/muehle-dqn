"""DQN mit GANZEN ZÜGEN: das Netz entscheidet "von Feld A nach Feld B" in einem Schritt.

Unterschied zu dqn.py: Dort wählt das Netz erst einen Stein und dann eine Richtung, als zwei getrennte
Entscheidungen. Hier gibt es für jeden möglichen Zug einen eigenen Ausgang:
     0 ..  23   Stein auf Feld t setzen
    24 .. 599   Stein von Feld f nach Feld t ziehen oder springen  (24 + 24*f + t)
   600 .. 623   gegnerischen Stein auf Feld p wegnehmen            (600 + p)
Welche Züge erlaubt sind, kommt wie beim normalen DQN nur als Maske hinein. Ein Modell der Spielregeln,
um Stellungen im Kopf durchzuspielen, hat es nicht (anders als TD).

Trainieren:   python dqn_zuege.py train --spiele 10000
Weiter:       python dqn_zuege.py train --weiter --spiele 10000
Testen:       python dqn_zuege.py test
Lernparameter, Kurs und Rotation sind dieselben wie bei dqn.py.
"""
import random

import numpy as np
import torch

import dqn
import gemeinsam
from dqn import R_STEIN, beste_aktion, zustand
from gemeinsam import MAX_AKTIONEN, ergebnis, lade, teilaktionen, vorsprung
from MillEnv import MillEnv
from npcs import full_moves

METHODE = "dqn_zuege"
DATEI = "dqn_zuege.pt"
N_AKTIONEN = 624
ZIEHEN, WEGNEHMEN = 24, 600
GAMMA, LERNRATE = dqn.GAMMA, dqn.LERNRATE


def am_zug_beginn(env):
    """Muss jetzt eine neue Entscheidung fallen? (Sonst wird gerade ein schon gewählter Zug ausgeführt.)"""
    ich = 1 if env.isPlaying == 1 else 0
    return env.moveNeeded in (1, 3) or (env.moveNeeded == 0 and env.gamePhase[ich] != 2)


def erlaubt(env):
    """Maske mit 624 Einträgen für die aktuelle Entscheidung."""
    maske = np.zeros(N_AKTIONEN, dtype=bool)
    if env.moveNeeded == 3:
        maske[[WEGNEHMEN + int(p) for p in env.getValidMoves()]] = True
    elif env.moveNeeded == 0:
        maske[[int(t) for t in env.getValidMoves()]] = True
    else:
        ich = 1 if env.isPlaying == 1 else 0
        b = [int(x) for x in env.board]
        for f, t, _ in full_moves(b, int(env.isPlaying), 0, env.gamePhase[ich] == 2):
            maske[ZIEHEN + 24 * f + t] = True
    return maske


def plan(env, a):
    """Aktionsnummer -> Liste von MillEnv-Teilaktionen."""
    if a >= WEGNEHMEN:
        return [a - WEGNEHMEN]
    if a < ZIEHEN:
        return [a]
    return teilaktionen(env, (a - ZIEHEN) // 24, (a - ZIEHEN) % 24)


class Spieler:
    """Fertiges Modell, Benutzung wie ein NPC: env.makeMove(spieler.act(env))"""

    def __init__(self, netz):
        self.netz, self.rest = netz, []

    def act(self, env):
        if am_zug_beginn(env):
            self.rest = plan(env, beste_aktion(self.netz, zustand(env), erlaubt(env)))
        if not self.rest:                                      # jemand anderes hat den Zug begonnen
            return int(random.choice(list(env.getValidMoves())))
        return self.rest.pop(0)


def lade_spieler(datei=DATEI):
    netz = dqn.neues_netz(N_AKTIONEN)
    netz.load_state_dict(lade(datei)[0])
    return Spieler(netz)


def trainingsspiel(lerner, npc, farbe, eps):
    env, letzte, rest = MillEnv(), None, []
    for _ in range(MAX_AKTIONEN):
        if env.isFinished() != 0:
            break
        if env.isPlaying != farbe:
            env.makeMove(npc.act(env))
            continue
        if rest and not am_zug_beginn(env):                   # zweiter Teil eines schon gewählten Zuges
            env.makeMove(rest.pop(0))
            continue
        s, maske, v = zustand(env), erlaubt(env), vorsprung(env, farbe)
        if letzte:
            s0, a0, v0 = letzte
            lerner.merke(s0, a0, R_STEIN * (v - v0), s, maske, False)
        if random.random() < eps:
            a = int(random.choice(np.flatnonzero(maske)))
        else:
            a = beste_aktion(lerner.netz, s, maske)
        rest = plan(env, a)
        env.makeMove(rest.pop(0))
        letzte = (s, a, v)
    e = ergebnis(env, farbe)
    s0, a0, v0 = letzte
    lerner.merke(s0, a0, e + R_STEIN * (vorsprung(env, farbe) - v0), np.zeros_like(s0),
                 np.zeros(N_AKTIONEN, dtype=bool), True)
    return e


def train(gegner, spiele, start_datei, stopdatei=None, stufe=None):
    lerner = dqn.Lerner(N_AKTIONEN, GAMMA, LERNRATE)
    gemeinsam.trainieren(METHODE, lerner, trainingsspiel, gegner, spiele, start_datei,
                         dqn.epsilon_plan(gegner, spiele, start_datei),
                         {"gamma": GAMMA, "lernrate": LERNRATE}, stopdatei, stufe=stufe)


def test(spiele):
    gemeinsam.teste(lade_spieler(), spiele)


if __name__ == "__main__":
    x = gemeinsam.standard_argumente(__doc__, METHODE, ["zufall", "leicht", "mittel", "schwer"]).parse_args()
    GAMMA = x.gamma if x.gamma is not None else GAMMA
    LERNRATE = x.lernrate if x.lernrate is not None else LERNRATE
    torch.set_num_threads(1)
    if x.modus == "train":
        train(x.gegner, x.spiele or 3000, x.start or (DATEI if x.weiter else None), x.stopdatei, x.stufe)
    else:
        test(x.spiele or 100)
