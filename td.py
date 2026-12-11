"""TD(λ) für Mühle: lernt, wie gut eine STELLUNG ist (Idee wie bei TD-Gammon).

Anders als das DQN kennt dieses Verfahren die Spielregeln: Es probiert jeden möglichen Zug im Kopf aus,
bewertet die Stellung danach mit V(s) und nimmt die beste.

Trainieren:       python td.py train --spiele 10000                  (Gegner wird automatisch stärker)
Fester Gegner:    python td.py train --gegner mittel --spiele 3000 --weiter
Gegen sich selbst: python td.py train --gegner selbst --spiele 10000 --weiter
Testen:           python td.py test
Gegen das DQN:    python td.py duell
Eigene Werte:     python td.py train --lambda 0.5 --gamma 0.95 --lernrate 1e-3

Ohne Symmetrie:   python td.py train --ohne-symmetrie                (zum Vergleich: lernt nur aus echten Stellungen)

--weiter setzt td.pt fort (auch den Kurs), --start datei.pt ein anderes Modell. Strg+C bricht ab und speichert vorher.
Kurs und Rotation sind dieselben wie beim DQN (siehe gemeinsam.py).
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

import gemeinsam
from gemeinsam import ergebnis, lade, spiele_partie
from npcs import NEIGHBORS, NPC, do, full_moves, repeats, undo

# ---------- Hyperparameter: hier kannst du experimentieren ----------
LAMBDA = 0.8            # 0 = reines TD (lernt aus eigenen Schätzungen), 1 = Monte-Carlo (lernt nur vom Spielausgang)
GAMMA = 0.99            # Abzinsung pro eigenem Zug
LERNRATE = 5e-4         # alpha
BATCH = 256
BUFFER = 20_000         # so viele Stellungen merken
START = 1_000           # erst so viele Stellungen sammeln, dann lernen
LERNSCHRITTE = 6        # so oft lernen nach jedem Spiel
EPS_START, EPS_ENDE, EPS_SPIELE = 0.3, 0.05, 1250   # epsilon sinkt in den ersten EPS_SPIELE Spielen
SYMMETRIE = True        # jede gelernte Stellung zufällig drehen/spiegeln (16 gleichwertige Bretter)

METHODE = "td"
DATEI = "td.pt"
N_EINGABE = 54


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
            netz.load_state_dict(lade(DATEI)[0])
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

    def lade(self, gewichte):
        self.netz.load_state_dict(gewichte)

    def merke(self, verlauf, ausgang):
        if verlauf:
            x, werte, zufall = zip(*verlauf)
            self.buffer.extend(zip(x, lambda_ziele(werte, zufall, ausgang)))

    def lerne(self):
        x, g = (np.array(a, dtype=np.float32) for a in zip(*random.sample(self.buffer, BATCH)))
        if SYMMETRIE:
            perm = SYM[np.random.randint(16, size=BATCH)]      # jede Stellung zufällig drehen/spiegeln
            x[:, :24], x[:, 24:48] = np.take_along_axis(x[:, :24], perm, 1), np.take_along_axis(x[:, 24:48], perm, 1)
        v = self.netz(torch.from_numpy(x))[:, 0]
        fehler = nn.functional.mse_loss(v, torch.from_numpy(g))     # V(s) in Richtung Lernziel schieben
        self.opt.zero_grad()
        fehler.backward()
        self.opt.step()
        self.fehler.append(fehler.item())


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


def lade_spieler(datei=DATEI):
    netz = neues_netz()
    netz.load_state_dict(lade(datei)[0])
    return TDPlayer(netz)


def train(gegner, spiele, start_datei, stopdatei=None, stufe=None):
    lerner = Lerner()

    def lernfehler():
        f = float(np.mean(lerner.fehler)) if lerner.fehler else 0.0
        return f" | Fehler {f:.3f}", [round(f, 4)]

    eps = (0.1 if start_datei else EPS_START, EPS_ENDE, EPS_SPIELE)
    params = {"lambda": LAMBDA, "gamma": GAMMA, "lernrate": LERNRATE, "symmetrie": int(SYMMETRIE)}
    gemeinsam.trainieren(METHODE, lerner, trainingsspiel, gegner, spiele, start_datei, eps, params, stopdatei,
                         (["lernfehler"], lernfehler), stufe)


def zaehle(name, e):
    print(f"gegen {name:7s}: {e.count(1)} Siege, {e.count(0)} Remis, {e.count(-1)} Niederlagen", flush=True)


def test(spiele):
    gemeinsam.teste(TDPlayer(), spiele)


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
    from dqn import DQNPlayer
    td, dqn, e = TDPlayer(), DQNPlayer(), []
    for i in range(spiele):
        farbe = 1 if i % 2 else -1
        e.append(ergebnis(spiele_partie({farbe: ZufallsStart(td), -farbe: ZufallsStart(dqn)}), farbe))
    print("TD aus eigener Sicht:")
    zaehle("DQN", e)


if __name__ == "__main__":
    p = gemeinsam.standard_argumente(__doc__, METHODE, ["selbst", "zufall", "leicht", "mittel", "schwer"], ["duell"])
    p.add_argument("--lambda", dest="lam", type=float, help=f"0 = TD, 1 = Monte-Carlo (Standard {LAMBDA})")
    p.add_argument("--ohne-symmetrie", action="store_true", help="Stellungen beim Lernen nicht drehen/spiegeln")
    a = p.parse_args()
    LAMBDA = a.lam if a.lam is not None else LAMBDA
    GAMMA = a.gamma if a.gamma is not None else GAMMA
    LERNRATE = a.lernrate if a.lernrate is not None else LERNRATE
    SYMMETRIE = not a.ohne_symmetrie
    torch.set_num_threads(1)
    if a.modus == "train":
        train(a.gegner, a.spiele or 10000, a.start or (DATEI if a.weiter else None), a.stopdatei, a.stufe)
    elif a.modus == "test":
        test(a.spiele or 100)
    else:
        duell(a.spiele or 100)
