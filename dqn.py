"""DQN für Mühle (Double DQN mit Replay Buffer, Target-Netz und ausgeblendeten verbotenen Zügen).

Das Netz entscheidet jede TEILAKTION einzeln: Stein setzen, Stein wählen, Richtung, Stein wegnehmen.

Automatisch steigern:  python dqn.py train --gegner kurs --spiele 10000
Weitertrainieren:      python dqn.py train --weiter --spiele 10000      (Kurs geht dort weiter, wo er war)
Von Modell starten:    python dqn.py train --start lauf3_gamma09.pt
Fester Gegner:         python dqn.py train --gegner leicht --spiele 3000 --weiter
Testen:                python dqn.py test
Eigene Werte:          python dqn.py train --gamma 0.95 --lernrate 5e-4

Kurs: Gegner mit 100 %, 90 %, ... 0 % Zufallszügen, dann "schwer". Danach Rotation:
100, schwer, 90, schwer, 10, schwer, 80, schwer, ... 50, schwer, und wieder von vorn.
Gewechselt wird bei 70 Siegen in 100 Spielen (in der Rotation spätestens nach 1000 Spielen).
Strg+C bricht das Training ab und speichert vorher. Alte Modelle und Logs werden nie überschrieben.
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

import gemeinsam
from MillEnv import MillEnv
from gemeinsam import MAX_AKTIONEN, ergebnis, lade, vorsprung

# ---------- Hyperparameter: hier kannst du experimentieren ----------
GAMMA = 0.9             # wie wichtig ist die Zukunft?
LERNRATE = 1e-4         # alpha
BATCH = 128             # Größe eines Mini-Batches
BUFFER = 100_000        # Größe des Replay Buffers
START = 1_000           # erst so viele Erfahrungen sammeln, dann lernen
LERNE_ALLE = 2          # ein Lernschritt pro 2 eigene Aktionen
TARGET_ALLE = 1_000     # Target-Netz so oft aktualisieren (in Lernschritten)
EPS_START, EPS_ENDE = 1.0, 0.05
R_STEIN = 0.1           # kleine Belohnung pro Stein Vorsprung (Sieg = +1, Niederlage = -1)

METHODE = "dqn"
DATEI = "dqn.pt"
N_ZUSTAND = 80
N_AKTIONEN = 76         # 24 setzen/springen + 24 Stein wählen + 24 wegnehmen + 4 Richtungen
OFFSET = {0: 0, 1: 24, 3: 48, 2: 72}   # moveNeeded -> wo die passenden Aktionen anfangen


# ---------- Spiel -> Zahlen ----------
def zustand(env):
    """Das Brett aus Sicht des Spielers, der dran ist (80 Zahlen)."""
    ich, er = (1, 0) if env.isPlaying == 1 else (0, 1)
    brett = env.board * env.isPlaying
    gewaehlt = np.zeros(24)
    if env.moveNeeded == 2 or (env.moveNeeded == 0 and env.gamePhase[ich] == 2):
        gewaehlt[env.selected] = 1
    phase = np.eye(4)[env.moveNeeded]
    rest = [env.inHand[ich] / 9, env.inHand[er] / 9, env.gamePhase[ich] == 2, env.gamePhase[er] == 2]
    return np.concatenate([brett == 1, brett == -1, gewaehlt, phase, rest]).astype(np.float32)


def erlaubt(env):
    """Maske mit 76 Einträgen: True = Aktion ist gerade erlaubt."""
    maske = np.zeros(N_AKTIONEN, dtype=bool)
    for m in env.getValidMoves():
        maske[OFFSET[env.moveNeeded] + int(m)] = True
    return maske


# ---------- Das Modell ----------
def neues_netz(n_aktionen=N_AKTIONEN, n_zustand=N_ZUSTAND):
    """Eingabe: Zustand. Ausgabe: ein Q-Wert pro Aktion."""
    return nn.Sequential(nn.Linear(n_zustand, 256), nn.ReLU(),
                         nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, n_aktionen))


def beste_aktion(netz, s, maske):
    with torch.no_grad():
        q = netz(torch.from_numpy(s)).numpy()
    q[~maske] = -np.inf                         # verbotene Züge ausblenden
    return int(q.argmax())


class DQNPlayer:
    """Fertig trainiertes Modell. Benutzung genau wie ein NPC: env.makeMove(spieler.act(env))"""

    def __init__(self, datei=DATEI):
        self.netz = neues_netz()
        self.netz.load_state_dict(lade(datei)[0])

    def act(self, env):
        return beste_aktion(self.netz, zustand(env), erlaubt(env)) - OFFSET[env.moveNeeded]


def lade_spieler(datei=DATEI):
    return DQNPlayer(datei)


# ---------- Lernen ----------
class Lerner:
    def __init__(self, n_aktionen=N_AKTIONEN, gamma=None, lernrate=None):
        self.gamma = GAMMA if gamma is None else gamma
        self.netz, self.target = neues_netz(n_aktionen), neues_netz(n_aktionen)
        self.target.load_state_dict(self.netz.state_dict())
        self.opt = torch.optim.Adam(self.netz.parameters(), lr=LERNRATE if lernrate is None else lernrate)
        self.buffer = deque(maxlen=BUFFER)
        self.aktionen = self.schritte = 0

    def lade(self, gewichte):
        self.netz.load_state_dict(gewichte)
        self.target.load_state_dict(gewichte)

    def merke(self, *erfahrung):
        """Eine Erfahrung (s, a, r, s', erlaubte Aktionen in s', Ende?) in den Replay Buffer legen."""
        self.buffer.append(erfahrung)
        self.aktionen += 1
        if len(self.buffer) >= max(START, BATCH) and self.aktionen % LERNE_ALLE == 0:
            self.lerne()

    def lerne(self):
        s, a, r, s2, maske2, ende = (np.array(x) for x in zip(*random.sample(self.buffer, BATCH)))
        s, s2, maske2 = torch.from_numpy(s), torch.from_numpy(s2), torch.from_numpy(maske2)
        a, r = torch.from_numpy(a).long(), torch.from_numpy(r).float()
        weiter = torch.from_numpy(~ende).float()
        q = self.netz(s).gather(1, a[:, None]).squeeze(1)                       # Q(s, a)
        with torch.no_grad():                                                   # Double DQN:
            a2 = self.netz(s2).masked_fill(~maske2, -1e9).argmax(1, keepdim=True)  # Netz wählt a' ...
            q2 = self.target(s2).gather(1, a2).squeeze(1)                       # ... Target-Netz bewertet
            ziel = r + self.gamma * q2 * weiter
        fehler = nn.functional.smooth_l1_loss(q, ziel)
        self.opt.zero_grad()
        fehler.backward()
        nn.utils.clip_grad_norm_(self.netz.parameters(), 10)
        self.opt.step()
        self.schritte += 1
        if self.schritte % TARGET_ALLE == 0:
            self.target.load_state_dict(self.netz.state_dict())


def trainingsspiel(lerner, npc, farbe, eps):
    env, letzte = MillEnv(), None
    for _ in range(MAX_AKTIONEN):
        if env.isFinished() != 0:
            break
        if env.isPlaying != farbe:
            env.makeMove(npc.act(env))          # Gegner gehört zur Umgebung
            continue
        s, maske, v = zustand(env), erlaubt(env), vorsprung(env, farbe)
        if letzte:
            s0, a0, v0 = letzte
            lerner.merke(s0, a0, R_STEIN * (v - v0), s, maske, False)
        if random.random() < eps:               # epsilon-greedy
            a = int(random.choice(np.flatnonzero(maske)))
        else:
            a = beste_aktion(lerner.netz, s, maske)
        env.makeMove(a - OFFSET[env.moveNeeded])
        letzte = (s, a, v)
    e = ergebnis(env, farbe)
    s0, a0, v0 = letzte
    lerner.merke(s0, a0, e + R_STEIN * (vorsprung(env, farbe) - v0), np.zeros_like(s0),
                 np.zeros(N_AKTIONEN, dtype=bool), True)
    return e


def epsilon_plan(gegner, spiele, start_datei):
    """(Start, Ende, Spiele): beim Weitertrainieren weniger erkunden, im Kurs schneller sinken."""
    eps_start = 0.2 if start_datei else EPS_START
    eps_spiele = (500 if start_datei else 1250) if gegner == "kurs" else spiele / 2
    return eps_start, EPS_ENDE, eps_spiele


def train(gegner, spiele, start_datei, stopdatei=None, stufe=None):
    gemeinsam.trainieren(METHODE, Lerner(), trainingsspiel, gegner, spiele, start_datei,
                         epsilon_plan(gegner, spiele, start_datei),
                         {"gamma": GAMMA, "lernrate": LERNRATE}, stopdatei, stufe=stufe)


def test(spiele):
    gemeinsam.teste(DQNPlayer(), spiele)


if __name__ == "__main__":
    p = gemeinsam.standard_argumente(__doc__, METHODE, ["zufall", "leicht", "mittel", "schwer"])
    x = p.parse_args()
    GAMMA = x.gamma if x.gamma is not None else GAMMA
    LERNRATE = x.lernrate if x.lernrate is not None else LERNRATE
    torch.set_num_threads(1)                    # bei so kleinem Netz schneller
    if x.modus == "train":
        train(x.gegner, x.spiele or 3000, x.start or (DATEI if x.weiter else None), x.stopdatei, x.stufe)
    else:
        test(x.spiele or 100)
