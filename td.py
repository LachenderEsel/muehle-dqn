"""TD(λ) für Mühle: lernt, wie gut eine STELLUNG ist (Idee wie bei TD-Gammon).

Anders als das DQN kennt dieses Verfahren die Spielregeln: Es probiert jeden möglichen Zug im Kopf aus,
bewertet die Stellung danach mit V(s) und nimmt die beste.

Trainieren:       python td.py train --spiele 10000                  (Gegner wird automatisch stärker)
Fester Gegner:    python td.py train --gegner mittel --spiele 3000 --weiter
Gegen sich selbst: python td.py train --gegner selbst --spiele 10000 --weiter
Testen:           python td.py test
Gegen das DQN:    python td.py duell
Eigene Werte:     python td.py train --lambda 0.5 --gamma 0.95 --lernrate 1e-3

--weiter setzt td.pt fort, --start datei.pt ein anderes Modell. Strg+C bricht ab und speichert vorher.
"""
import argparse
import csv
import os
import random
import shutil
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from dqn import KURS_ZIEL, MAX_AKTIONEN, DQNPlayer, ergebnis, kurs_gegner
from MillEnv import MillEnv
from npcs import NEIGHBORS, NPC, do, full_moves, make_npc, repeats, undo

# ---------- Hyperparameter: hier kannst du experimentieren ----------
LAMBDA = 0.8            # 0 = reines TD (lernt aus eigenen Schätzungen), 1 = Monte-Carlo (lernt nur vom Spielausgang)
GAMMA = 0.99            # Abzinsung pro eigenem Zug
LERNRATE = 5e-4         # alpha
BATCH = 256
BUFFER = 20_000         # so viele Stellungen merken
START = 1_000           # erst so viele Stellungen sammeln, dann lernen
LERNSCHRITTE = 6        # so oft lernen nach jedem Spiel
EPS_START, EPS_ENDE, EPS_SPIELE = 0.3, 0.05, 1250   # epsilon sinkt in den ersten EPS_SPIELE Spielen

DATEI = "td.pt"
N_EINGABE = 54
STOPDATEI = None        # gibt es diese Datei, hört das Training nach dem aktuellen Spiel auf (für die Oberfläche)


# ---------- Stellung -> Zahlen ----------
def merkmale(b, seite, hand, hand_er):
    """Eine Stellung aus Sicht von `seite`, direkt nachdem `seite` gezogen hat (54 Zahlen)."""
    ich, er = b.count(seite), b.count(-seite)
    x = np.zeros(N_EINGABE, dtype=np.float32)
    for p, stein in enumerate(b):
        if stein:
            x[p if stein == seite else 24 + p] = 1
    x[48:] = (hand / 9, hand_er / 9, (ich + hand) / 9, (er + hand_er) / 9,
              hand == 0 and ich == 3, hand_er == 0 and er == 3)
    return x


def gewonnen(b, seite, hand_er):
    """Hat `seite` mit dieser Stellung gewonnen? (Gegner hat unter 3 Steine oder kann nicht mehr ziehen)"""
    er = b.count(-seite)
    if er + hand_er < 3:
        return True
    return hand_er == 0 and er > 3 and not any(b[p] == -seite and any(b[q] == 0 for q in NEIGHBORS[p])
                                               for p in range(24))


def symmetrien():
    """Die 16 Arten, das Brett zu drehen, zu spiegeln und innen/außen zu tauschen, ohne dass sich das Spiel ändert."""
    ringe = [(0, 1, 2, 14, 23, 22, 21, 9), (3, 4, 5, 13, 20, 19, 18, 10), (6, 7, 8, 12, 17, 16, 15, 11)]
    alle = []
    for tausch in (False, True):
        for spiegel in (1, -1):
            for dreh in (0, 2, 4, 6):
                perm = [0] * 24
                for r in range(3):
                    for k in range(8):
                        perm[ringe[r][k]] = ringe[2 - r if tausch else r][(spiegel * k + dreh) % 8]
                alle.append(perm)
    return np.array(alle)


SYM = symmetrien()


# ---------- Das Modell ----------
def neues_netz():
    """Eingabe: Stellung. Ausgabe: eine Zahl von -1 (verloren) bis +1 (gewonnen)."""
    return nn.Sequential(nn.Linear(N_EINGABE, 256), nn.ReLU(),
                         nn.Linear(256, 128), nn.ReLU(),
                         nn.Linear(128, 1), nn.Tanh())


class TDPlayer(NPC):
    """Spielt mit dem Netz. Benutzung wie ein NPC: env.makeMove(spieler.act(env))"""

    def __init__(self, netz=None, eps=0.0):
        super().__init__()
        if netz is None:
            netz = neues_netz()
            netz.load_state_dict(torch.load(DATEI))
        self.netz, self.eps, self.verlauf = netz, eps, []

    def choose(self, b, side, hand, hand_opp, fly, seen):
        zuege, rest = full_moves(b, side, hand, fly), max(hand - 1, 0)
        stellungen, sieg, wiederholt = [], [], []
        for m in zuege:                                        # jeden Zug im Kopf ausprobieren
            wiederholt.append(m[2] is None and repeats(b, m, side, seen))
            do(b, m, side)
            stellungen.append(merkmale(b, side, rest, hand_opp))
            sieg.append(gewonnen(b, side, hand_opp))
            undo(b, m, side)
        with torch.no_grad():
            v = self.netz(torch.from_numpy(np.array(stellungen))).numpy()[:, 0]
        v[sieg] = 1.0                                          # Sieg muss man nicht schätzen
        bewertung = np.where(wiederholt, np.minimum(v, 0), v)  # Wiederholung führt zum Remis, also höchstens 0
        bester = int(bewertung.argmax())
        zufall = self.rng.random() < self.eps                  # epsilon-greedy
        i = self.rng.randrange(len(zuege)) if zufall else bester
        self.verlauf.append((stellungen[i], float(v[bester]), zufall))
        return zuege[i]


# ---------- Lernen ----------
def lambda_ziele(werte, zufall, ausgang):
    """Für jede eigene Stellung das Lernziel, rückwärts vom Spielende gerechnet:
    G[t] = γ · ((1-λ) · V[t+1] + λ · G[t+1]),  G[letzte] = Spielausgang (+1 / 0 / -1).
    War der nächste Zug ein Zufallszug, zählt nur V[t+1]: was danach kommt, lag ja nicht an der Strategie."""
    ziele, g = [ausgang], ausgang
    for t in range(len(werte) - 2, -1, -1):
        lam = 0 if zufall[t + 1] else LAMBDA
        g = GAMMA * ((1 - lam) * werte[t + 1] + lam * g)
        ziele.append(g)
    return ziele[::-1]


class Lerner:
    def __init__(self):
        self.netz = neues_netz()
        self.opt = torch.optim.Adam(self.netz.parameters(), lr=LERNRATE)
        self.buffer, self.fehler = deque(maxlen=BUFFER), deque(maxlen=500)

    def merke(self, verlauf, ausgang):
        if verlauf:
            x, werte, zufall = zip(*verlauf)
            self.buffer.extend(zip(x, lambda_ziele(werte, zufall, ausgang)))

    def lerne(self):
        x, g = (np.array(a, dtype=np.float32) for a in zip(*random.sample(self.buffer, BATCH)))
        perm = SYM[np.random.randint(16, size=BATCH)]          # jede Stellung zufällig drehen/spiegeln
        x[:, :24], x[:, 24:48] = np.take_along_axis(x[:, :24], perm, 1), np.take_along_axis(x[:, 24:48], perm, 1)
        v = self.netz(torch.from_numpy(x))[:, 0]
        fehler = nn.functional.mse_loss(v, torch.from_numpy(g))     # V(s) in Richtung Lernziel schieben
        self.opt.zero_grad()
        fehler.backward()
        self.opt.step()
        self.fehler.append(fehler.item())


def spiele_partie(spieler):
    """spieler = {1: ..., -1: ...}"""
    env = MillEnv()
    for _ in range(MAX_AKTIONEN):
        if env.isFinished() != 0:
            break
        env.makeMove(spieler[env.isPlaying].act(env))
    return env


def trainingsspiel(lerner, gegner, farbe, eps):
    ich = TDPlayer(lerner.netz, eps)
    er = TDPlayer(lerner.netz, eps) if gegner is None else gegner
    env = spiele_partie({farbe: ich, -farbe: er})
    lerner.merke(ich.verlauf, ergebnis(env, farbe))
    if gegner is None:                                         # gegen sich selbst: aus beiden Seiten lernen
        lerner.merke(er.verlauf, ergebnis(env, -farbe))
    if len(lerner.buffer) >= START:
        for _ in range(LERNSCHRITTE):
            lerner.lerne()
    return ergebnis(env, farbe)


def train(gegner, spiele, start_datei):
    lerner, kurs, stufe = Lerner(), gegner == "kurs", 100
    name, npc = kurs_gegner(stufe) if kurs else (gegner, None if gegner == "selbst" else make_npc(gegner))
    if start_datei:
        lerner.netz.load_state_dict(torch.load(start_datei))
    print("Starte mit", f"dem Modell {start_datei}" if start_datei else "einem NEUEN, untrainierten Modell")
    zeit = time.strftime("%Y%m%d_%H%M%S")
    if os.path.exists(DATEI):
        shutil.copy(DATEI, f"td_alt_{zeit}.pt")
        print(f"Bisheriges {DATEI} gesichert als td_alt_{zeit}.pt")
    letzte, start = deque(maxlen=100), time.time()
    eps_start = 0.1 if start_datei else EPS_START
    with open(f"td_log_{zeit}.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["gegner", "spiel", "siege", "remis", "niederlagen", "epsilon", "lernfehler", "lambda", "gamma",
                      "lernrate"])
        print(f"Einstellungen: lambda={LAMBDA} gamma={GAMMA} lernrate={LERNRATE} spiele={spiele} gegner={gegner}",
              flush=True)
        try:
            for i in range(1, spiele + 1):
                eps = max(EPS_ENDE, eps_start - (eps_start - EPS_ENDE) * i / EPS_SPIELE)
                letzte.append(trainingsspiel(lerner, npc, 1 if i % 2 else -1, eps))
                if STOPDATEI and os.path.exists(STOPDATEI):           # die Oberfläche bittet ums Aufhören
                    print("Gestoppt.", flush=True)
                    break
                if i % 100 == 0:
                    z = [letzte.count(1), letzte.count(0), letzte.count(-1)]
                    fehler = np.mean(lerner.fehler) if lerner.fehler else 0
                    print(f"Spiel {i:5d}/{spiele} gegen {name} | letzte 100: {z[0]} Siege, {z[1]} Remis, {z[2]} "
                          f"Niederlagen | epsilon {eps:.2f} | Fehler {fehler:.3f} | {time.time() - start:.0f} s", flush=True)
                    log.writerow([name, i, *z, round(eps, 3), round(float(fehler), 4), LAMBDA, GAMMA, LERNRATE])
                    f.flush()
                    torch.save(lerner.netz.state_dict(), DATEI)
                    if kurs and z[0] >= KURS_ZIEL and stufe >= 0:       # Stufe geschafft
                        torch.save(lerner.netz.state_dict(), f"td_kurs_{zeit}_{name}.pt")
                        stufe -= 10
                        name, npc = kurs_gegner(stufe)
                        letzte.clear()
                        print(f"   >>> Stufe geschafft! Naechster Gegner: {name}", flush=True)
        except KeyboardInterrupt:
            print("Abgebrochen.")
    torch.save(lerner.netz.state_dict(), DATEI)
    print("Modell gespeichert:", DATEI, "| Log:", f"td_log_{zeit}.csv")


def zaehle(name, e):
    print(f"gegen {name:7s}: {e.count(1)} Siege, {e.count(0)} Remis, {e.count(-1)} Niederlagen", flush=True)


def test(spiele):
    td = TDPlayer()
    for gegner in ["zufall", "leicht", "mittel", "schwer"]:
        e = []
        for i in range(spiele):
            farbe = 1 if i % 2 else -1
            e.append(ergebnis(spiele_partie({farbe: td, -farbe: make_npc(gegner)}), farbe))
        zaehle(gegner, e)


class ZufallsStart:
    """Macht die ersten 3 Züge zufällig. Sonst liefe jedes Duell gleich ab, weil beide Modelle nie variieren."""

    def __init__(self, spieler):
        self.spieler, self.rest = spieler, 3

    def act(self, env):
        if self.rest > 0 and env.moveNeeded in (0, 3):
            self.rest -= env.moveNeeded == 0
            return int(random.choice(list(env.getValidMoves())))
        return self.spieler.act(env)


def duell(spiele):
    td, dqn, e = TDPlayer(), DQNPlayer(), []
    for i in range(spiele):
        farbe = 1 if i % 2 else -1
        e.append(ergebnis(spiele_partie({farbe: ZufallsStart(td), -farbe: ZufallsStart(dqn)}), farbe))
    print("TD aus eigener Sicht:")
    zaehle("DQN", e)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modus", choices=["train", "test", "duell"])
    p.add_argument("--gegner", default="kurs", choices=["kurs", "selbst", "zufall", "leicht", "mittel", "schwer"])
    p.add_argument("--spiele", type=int, default=None)
    p.add_argument("--weiter", action="store_true", help="vorhandenes td.pt weitertrainieren")
    p.add_argument("--start", help="mit diesem Modell starten")
    p.add_argument("--lambda", dest="lam", type=float, help=f"0 = TD, 1 = Monte-Carlo (Standard {LAMBDA})")
    p.add_argument("--gamma", type=float, help=f"Diskontfaktor (Standard {GAMMA})")
    p.add_argument("--lernrate", type=float, help=f"Lernrate alpha (Standard {LERNRATE})")
    p.add_argument("--stopdatei", help="aufhören, sobald es diese Datei gibt")
    a = p.parse_args()
    LAMBDA = a.lam if a.lam is not None else LAMBDA
    GAMMA = a.gamma if a.gamma is not None else GAMMA
    LERNRATE = a.lernrate if a.lernrate is not None else LERNRATE
    STOPDATEI = a.stopdatei
    torch.set_num_threads(1)
    if a.modus == "train":
        train(a.gegner, a.spiele or 10000, a.start or (DATEI if a.weiter else None))
    elif a.modus == "test":
        test(a.spiele or 100)
    else:
        duell(a.spiele or 100)
