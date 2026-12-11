"""DQN mit FOLGESTELLUNGEN (Afterstates): das Netz bewertet die Stellung NACH einem Zug.

Die Leiter von dqn.py bis td.py, jeweils mit einem Unterschied mehr:
    dqn.py         Q(Zustand, Teilaktion)       Stein wählen und Richtung getrennt
    dqn_zuege.py   Q(Zustand, ganzer Zug)       ein Ausgang pro Zug
    dqn_folge.py   V(Stellung nach dem Zug)     probiert jeden Zug im Kopf aus, braucht also die Spielregeln
    td.py          wie dqn_folge, aber mit λ-Returns, Symmetrien und ohne Target-Netz

Alles andere bleibt wie beim DQN: Replay Buffer, Target-Netz, Double-DQN-Ziel, ein Schritt Bootstrapping,
Belohnung +1/-1 plus 0.1 pro Stein Vorsprung, gamma 0.9, Lernrate 1e-4, gleicher epsilon-Plan.
Lernziel für die gewählte Folgestellung x:
    r + gamma * V_target(beste eigene Folgestellung im nächsten Zug)   (welche die beste ist, sagt das Netz)

Trainieren:   python dqn_folge.py train --spiele 10000
Weiter:       python dqn_folge.py train --weiter --spiele 10000
Testen:       python dqn_folge.py test
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

import dqn
import gemeinsam
from dqn import R_STEIN
from gemeinsam import ergebnis, lade, spiele_partie, vorsprung
from npcs import NPC, do, full_moves, repeats, undo
from td import N_EINGABE, gewonnen, merkmale

METHODE = "dqn_folge"
DATEI = "dqn_folge.pt"
GAMMA, LERNRATE = dqn.GAMMA, dqn.LERNRATE
BATCH = dqn.BATCH
BUFFER = 20_000         # kleiner als beim DQN, weil jede Erfahrung alle Folgestellungen des nächsten Zuges enthält
START = dqn.START
LERNE_ALLE = dqn.LERNE_ALLE
TARGET_ALLE = dqn.TARGET_ALLE


def neues_netz():
    """Eingabe: Stellung nach dem eigenen Zug (54 Zahlen wie bei TD). Ausgabe: ihr Wert (ohne Begrenzung wie Q)."""
    return nn.Sequential(nn.Linear(N_EINGABE, 256), nn.ReLU(),
                         nn.Linear(256, 128), nn.ReLU(),
                         nn.Linear(128, 1))


def bewerte(netz, kandidaten, sieg, wiederholt):
    """Wert jeder Folgestellung. Ein Sieg wird immer genommen, eine Wiederholung (= Remis) höchstens mit 0."""
    with torch.no_grad():
        v = netz(torch.from_numpy(kandidaten.astype(np.float32))).numpy()[:, 0]
    v = np.where(wiederholt, np.minimum(v, 0), v)
    return np.where(sieg, np.inf, v)


class Spieler(NPC):
    """Spielt mit dem Netz. Benutzung wie ein NPC: env.makeMove(spieler.act(env))
    Beim Training merkt er sich jeden Zug: alle Folgestellungen, welche gewählt wurde, und den Steinvorsprung."""

    def __init__(self, netz, eps=0.0, merken=False):
        super().__init__()
        self.netz, self.eps, self.merken, self.zuege, self.vor = netz, eps, merken, [], 0

    def act(self, env):
        self.vor = vorsprung(env, env.isPlaying)             # Vorsprung VOR dem Zug, für die Belohnung
        return super().act(env)

    def choose(self, b, side, hand, hand_opp, fly, seen):
        zuege, rest = full_moves(b, side, hand, fly), max(hand - 1, 0)
        kandidaten, sieg, wiederholt = [], [], []
        for m in zuege:                                        # jeden Zug im Kopf ausprobieren
            wiederholt.append(m[2] is None and repeats(b, m, side, seen))
            do(b, m, side)
            kandidaten.append(merkmale(b, side, rest, hand_opp))
            sieg.append(gewonnen(b, side, hand_opp))
            undo(b, m, side)
        kandidaten, sieg, wiederholt = np.array(kandidaten, dtype=np.float16), np.array(sieg), np.array(wiederholt)
        if self.rng.random() < self.eps:                       # epsilon-greedy
            i = self.rng.randrange(len(zuege))
        else:
            i = int(bewerte(self.netz, kandidaten, sieg, wiederholt).argmax())
        if self.merken:
            self.zuege.append((kandidaten, sieg, wiederholt, i, self.vor))
        return zuege[i]


def lade_spieler(datei=DATEI):
    netz = neues_netz()
    netz.load_state_dict(lade(datei)[0])
    return Spieler(netz)


class Lerner:
    def __init__(self, gamma=None, lernrate=None):
        self.gamma = GAMMA if gamma is None else gamma
        self.netz, self.target = neues_netz(), neues_netz()
        self.target.load_state_dict(self.netz.state_dict())
        self.opt = torch.optim.Adam(self.netz.parameters(), lr=LERNRATE if lernrate is None else lernrate)
        self.buffer = deque(maxlen=BUFFER)
        self.neu = self.schritte = 0

    def lade(self, gewichte):
        self.netz.load_state_dict(gewichte)
        self.target.load_state_dict(gewichte)

    def merke(self, zuege, ausgang, vorsprung_ende):
        """Aus einer Partie die Erfahrungen (x, r, nächste Kandidaten, Ende?) bauen und dann lernen."""
        for t, (kandidaten, _, _, i, vor) in enumerate(zuege):
            if t + 1 < len(zuege):
                k2, s2, w2, _, vor2 = zuege[t + 1]
                self.buffer.append((kandidaten[i], R_STEIN * (vor2 - vor), (k2, s2, w2), False))
            else:
                self.buffer.append((kandidaten[i], ausgang + R_STEIN * (vorsprung_ende - vor), None, True))
        self.neu += len(zuege)
        if len(self.buffer) >= max(START, BATCH):
            for _ in range(self.neu // LERNE_ALLE):
                self.lerne()
            self.neu %= LERNE_ALLE

    def lerne(self):
        proben = random.sample(self.buffer, BATCH)
        x = torch.from_numpy(np.array([p[0] for p in proben], dtype=np.float32))
        r = torch.tensor([p[1] for p in proben], dtype=torch.float32)
        weiter = [j for j, p in enumerate(proben) if not p[3]]
        v2 = torch.zeros(BATCH)
        if weiter:                                             # alle nächsten Kandidaten in einen Block, aufgefüllt
            laenge = max(len(proben[j][2][0]) for j in weiter)
            k = np.zeros((len(weiter), laenge, N_EINGABE), dtype=np.float32)
            gueltig = np.zeros((len(weiter), laenge), dtype=bool)
            sieg, wiederholt = np.zeros_like(gueltig), np.zeros_like(gueltig)
            for zeile, j in enumerate(weiter):
                kk, ss, ww = proben[j][2]
                k[zeile, :len(kk)], gueltig[zeile, :len(kk)] = kk, True
                sieg[zeile, :len(kk)], wiederholt[zeile, :len(kk)] = ss, ww
            k = torch.from_numpy(k)
            gueltig, sieg, wiederholt = (torch.from_numpy(a) for a in (gueltig, sieg, wiederholt))
            with torch.no_grad():                              # Double DQN: Netz wählt ...
                online = self.netz(k)[..., 0]
                online = torch.where(wiederholt, online.clamp(max=0), online)
                online = online.masked_fill(sieg, 1e9).masked_fill(~gueltig, -1e9)
                beste = online.argmax(1, keepdim=True)
                wert = self.target(k)[..., 0]                  # ... Target-Netz bewertet
                wert = torch.where(wiederholt, wert.clamp(max=0), wert)
                v2[weiter] = wert.gather(1, beste)[:, 0]
        ziel = r + self.gamma * v2
        v = self.netz(x)[:, 0]
        fehler = nn.functional.smooth_l1_loss(v, ziel)
        self.opt.zero_grad()
        fehler.backward()
        nn.utils.clip_grad_norm_(self.netz.parameters(), 10)
        self.opt.step()
        self.schritte += 1
        if self.schritte % TARGET_ALLE == 0:
            self.target.load_state_dict(self.netz.state_dict())


def trainingsspiel(lerner, npc, farbe, eps):
    ich = Spieler(lerner.netz, eps, merken=True)
    env = spiele_partie({farbe: ich, -farbe: npc})
    e = ergebnis(env, farbe)
    if ich.zuege:
        lerner.merke(ich.zuege, e, vorsprung(env, farbe))
    return e


def train(gegner, spiele, start_datei, stopdatei=None, stufe=None):
    gemeinsam.trainieren(METHODE, Lerner(GAMMA, LERNRATE), trainingsspiel, gegner, spiele, start_datei,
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
