"""DQN für Mühle (Double DQN mit Replay Buffer, Target-Netz und ausgeblendeten verbotenen Zügen).

Automatisch steigern:  python dqn.py train --gegner kurs --spiele 10000
Von Modell starten:    python dqn.py train --gegner kurs --spiele 10000 --start lauf3_gamma09.pt
Fester Gegner:         python dqn.py train --gegner leicht --spiele 3000 --start lauf3_gamma09.pt
Testen:                python dqn.py test
Eigene Werte:          python dqn.py train --gamma 0.95 --lernrate 5e-4

--weiter ist dasselbe wie --start dqn.pt. Ohne --start/--weiter fängt das Modell bei null an.
Strg+C bricht das Training ab und speichert vorher. Alte Modelle und Logs werden nie überschrieben.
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

from MillEnv import MillEnv
from npcs import EasyNPC, make_npc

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
KURS_ZIEL = 70          # Kurs: ab so vielen Siegen in 100 Spielen wird der Gegner stärker
MAX_AKTIONEN = 400
STOPDATEI = None        # gibt es diese Datei, hört das Training nach dem aktuellen Spiel auf (für die Oberfläche)      # danach zählt das Spiel als Remis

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


def vorsprung(env, farbe):
    ich, er = (1, 0) if farbe == 1 else (0, 1)
    return env.onBoard[ich] + env.inHand[ich] - env.onBoard[er] - env.inHand[er]


# ---------- Das Modell ----------
def neues_netz():
    """Eingabe: Zustand. Ausgabe: ein Q-Wert pro Aktion."""
    return nn.Sequential(nn.Linear(N_ZUSTAND, 256), nn.ReLU(),
                         nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, N_AKTIONEN))


def beste_aktion(netz, s, maske):
    with torch.no_grad():
        q = netz(torch.from_numpy(s)).numpy()
    q[~maske] = -np.inf                         # verbotene Züge ausblenden
    return int(q.argmax())


class DQNPlayer:
    """Fertig trainiertes Modell. Benutzung genau wie ein NPC: env.makeMove(spieler.act(env))"""

    def __init__(self, datei=DATEI):
        self.netz = neues_netz()
        self.netz.load_state_dict(torch.load(datei))

    def act(self, env):
        return beste_aktion(self.netz, zustand(env), erlaubt(env)) - OFFSET[env.moveNeeded]


# ---------- Lernen ----------
class Lerner:
    def __init__(self):
        self.netz, self.target = neues_netz(), neues_netz()
        self.target.load_state_dict(self.netz.state_dict())
        self.opt = torch.optim.Adam(self.netz.parameters(), lr=LERNRATE)
        self.buffer = deque(maxlen=BUFFER)
        self.aktionen = self.schritte = 0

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
            ziel = r + GAMMA * q2 * weiter
        fehler = nn.functional.smooth_l1_loss(q, ziel)
        self.opt.zero_grad()
        fehler.backward()
        nn.utils.clip_grad_norm_(self.netz.parameters(), 10)
        self.opt.step()
        self.schritte += 1
        if self.schritte % TARGET_ALLE == 0:
            self.target.load_state_dict(self.netz.state_dict())


def ergebnis(env, farbe):
    w = env.isFinished()
    return 1 if w == farbe else -1 if w == -farbe else 0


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


def kurs_gegner(fehler):
    """Gegner mit einstellbarer Fehlerquote: 100 % = zufall, 50 % = leicht, 0 % = mittel, danach schwer."""
    if fehler < 0:
        return "schwer", make_npc("schwer")
    return f"fehler{fehler}", EasyNPC(fehler / 100)


def train(gegner, spiele, start_datei):
    lerner, kurs, fehler = Lerner(), gegner == "kurs", 100
    name, npc = kurs_gegner(fehler) if kurs else (gegner, make_npc(gegner))
    if start_datei:
        lerner.netz.load_state_dict(torch.load(start_datei))
        lerner.target.load_state_dict(lerner.netz.state_dict())
        print("Starte mit dem Modell", start_datei)
    else:
        print("Starte mit einem NEUEN, untrainierten Modell")
    zeit = time.strftime("%Y%m%d_%H%M%S")
    if os.path.exists(DATEI):
        shutil.copy(DATEI, f"alt_{zeit}.pt")
        print(f"Bisheriges {DATEI} gesichert als alt_{zeit}.pt")
    eps_start = 0.2 if start_datei else EPS_START
    eps_spiele = (500 if start_datei else 1250) if kurs else spiele / 2    # so lange sinkt epsilon
    letzte, start = deque(maxlen=100), time.time()
    with open(f"log_{zeit}.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["gegner", "spiel", "siege", "remis", "niederlagen", "epsilon", "gamma", "lernrate"])
        print(f"Einstellungen: gamma={GAMMA} lernrate={LERNRATE} spiele={spiele} gegner={gegner}", flush=True)
        try:
            for i in range(1, spiele + 1):
                eps = max(EPS_ENDE, eps_start - (eps_start - EPS_ENDE) * i / eps_spiele)
                letzte.append(trainingsspiel(lerner, npc, 1 if i % 2 else -1, eps))
                if STOPDATEI and os.path.exists(STOPDATEI):           # die Oberfläche bittet ums Aufhören
                    print("Gestoppt.", flush=True)
                    break
                if i % 100 == 0:
                    z = [letzte.count(1), letzte.count(0), letzte.count(-1)]
                    print(f"Spiel {i:5d}/{spiele} gegen {name} | letzte 100: {z[0]} Siege, {z[1]} Remis, "
                          f"{z[2]} Niederlagen | epsilon {eps:.2f} | {time.time() - start:.0f} s", flush=True)
                    log.writerow([name, i, *z, round(eps, 3), GAMMA, LERNRATE])
                    f.flush()
                    torch.save(lerner.netz.state_dict(), DATEI)
                    if kurs and z[0] >= KURS_ZIEL and fehler >= 0:      # Stufe geschafft
                        torch.save(lerner.netz.state_dict(), f"kurs_{zeit}_{name}.pt")
                        fehler -= 10
                        name, npc = kurs_gegner(fehler)
                        print(f"   >>> Stufe geschafft! Naechster Gegner: {name}", flush=True)
        except KeyboardInterrupt:
            print("Abgebrochen.")
    torch.save(lerner.netz.state_dict(), DATEI)
    print("Modell gespeichert:", DATEI, "| Log:", f"log_{zeit}.csv")


def test(spiele):
    spieler = DQNPlayer()
    for gegner in ["zufall", "leicht", "mittel", "schwer"]:
        e = []
        for i in range(spiele):
            env, npc, farbe = MillEnv(), make_npc(gegner), 1 if i % 2 else -1
            for _ in range(MAX_AKTIONEN):
                if env.isFinished() != 0:
                    break
                env.makeMove((spieler if env.isPlaying == farbe else npc).act(env))
            e.append(ergebnis(env, farbe))
        print(f"gegen {gegner:7s}: {e.count(1)} Siege, {e.count(0)} Remis, {e.count(-1)} Niederlagen", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modus", choices=["train", "test"])
    p.add_argument("--gegner", default="kurs", choices=["kurs", "zufall", "leicht", "mittel", "schwer"])
    p.add_argument("--spiele", type=int, default=None)
    p.add_argument("--weiter", action="store_true", help="vorhandenes dqn.pt weitertrainieren")
    p.add_argument("--start", help="mit diesem Modell starten, z. B. lauf3_gamma09.pt")
    p.add_argument("--gamma", type=float, help=f"Diskontfaktor (Standard {GAMMA})")
    p.add_argument("--lernrate", type=float, help=f"Lernrate alpha (Standard {LERNRATE})")
    p.add_argument("--stopdatei", help="aufhören, sobald es diese Datei gibt")
    x = p.parse_args()
    GAMMA = x.gamma if x.gamma is not None else GAMMA
    LERNRATE = x.lernrate if x.lernrate is not None else LERNRATE
    STOPDATEI = x.stopdatei
    torch.set_num_threads(1)                    # bei so kleinem Netz schneller
    if x.modus == "train":
        train(x.gegner, x.spiele or 3000, x.start or (DATEI if x.weiter else None))
    else:
        test(x.spiele or 100)
