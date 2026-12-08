"""Drei NPCs für Muele_AI (https://github.com/42kangaroo/Muele_AI, GPL-3.0).

Datei neben MillEnv.py legen. Braucht nur numpy (kein TensorFlow, keine GUI).

    from MillEnv import MillEnv
    from npcs import make_npc
    env, npc = MillEnv(), make_npc("mittel")
    env.makeMove(npc.act(env))          # eine Teilaktion

MillEnv zerlegt einen Zug in Teilaktionen (Stein wählen -> Richtung -> evtl. Stein wegnehmen).
Die NPCs planen immer den GANZEN Zug (von, nach, wegnehmen) und geben ihn Schritt für Schritt aus.

Turnier:  python npcs.py 200
"""
import random
import sys
import time

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23),
         (0, 9, 21), (3, 10, 18), (6, 11, 15), (1, 4, 7), (16, 19, 22), (8, 12, 17), (5, 13, 20), (2, 14, 23)]
LINES_OF = [[l for l in LINES if p in l] for p in range(24)]
HORIZONTAL = {p: l for l in LINES[:8] for p in l}
NEIGHBORS = [[] for _ in range(24)]
for a, b, c in LINES:
    NEIGHBORS[a].append(b); NEIGHBORS[b] += [a, c]; NEIGHBORS[c].append(b)


# ---------- Spielregeln auf einem einfachen Brett (Liste mit 24 Werten: 1, -1, 0) ----------
def in_mill(b, p):
    return any(b[x] == b[y] == b[z] for x, y, z in LINES_OF[p])


def full_moves(b, side, hand, fly):
    """Alle ganzen Züge als (von, nach, wegnehmen). von=None: Setzen, wegnehmen=None: keine Mühle."""
    empty = [p for p in range(24) if b[p] == 0]
    if hand > 0:
        steps = [(None, t) for t in empty]
    elif fly:
        steps = [(f, t) for f in range(24) if b[f] == side for t in empty]
    else:
        steps = [(f, t) for f in range(24) if b[f] == side for t in NEIGHBORS[f] if b[t] == 0]
    moves = []
    for f, t in steps:
        if f is not None: b[f] = 0
        b[t] = side
        if in_mill(b, t):
            targets = [p for p in range(24) if b[p] == -side and not in_mill(b, p)]
            moves += [(f, t, r) for r in targets] or [(f, t, None)]
        else:
            moves.append((f, t, None))
        b[t] = 0
        if f is not None: b[f] = side
    return moves


def random_move(b, side, hand, fly, rng):
    """Fairer Zufallszug: erst Setzen/Ziehen auslosen, dann erst den Stein zum Wegnehmen.
    (Direkt aus full_moves zu losen würde Mühlen bevorzugen: jede zählt dort einmal pro Stein.)"""
    moves = full_moves(b, side, hand, fly)
    f, t = rng.choice(sorted({m[:2] for m in moves}, key=str))
    return rng.choice([m for m in moves if m[:2] == (f, t)])


def do(b, m, side):
    f, t, r = m
    if f is not None: b[f] = 0
    b[t] = side
    if r is not None: b[r] = 0


def undo(b, m, side):
    f, t, r = m
    if r is not None: b[r] = -side
    b[t] = 0
    if f is not None: b[f] = side


def repeats(b, m, side, seen):
    """MillEnv wertet die ERSTE Wiederholung einer Stellung sofort als Remis, sogar wenn der Zug
    eine Mühle schließt (geprüft wird vor dem Wegnehmen). Solche Züge also wie Remis behandeln."""
    f, t, _ = m
    if f is None: return False
    b[f], b[t] = 0, side
    hit = tuple(b) in seen
    b[f], b[t] = side, 0
    return hit


def threats(b, side, hand):
    """Wie viele verschiedene Felder könnte `side` im nächsten Zug zur Mühle schließen?"""
    fly, n = b.count(side) == 3, 0
    for t in range(24):
        if b[t]: continue
        for line in LINES_OF[t]:
            if sum(b[p] == side for p in line) == 2:
                if hand > 0 or fly or any(b[q] == side and q not in line for q in NEIGHBORS[t]):
                    n += 1
                    break
    return n


def open_twos(b, side):
    return sum(b[x] + b[y] + b[z] == 2 * side and 0 in (b[x], b[y], b[z]) for x, y, z in LINES)


def evaluate(b, side, hand, hand_opp):
    """Heuristik aus Sicht von `side`: Material > Mühlen > offene Zweier > Beweglichkeit."""
    score = 10.0 * (b.count(side) + hand - b.count(-side) - hand_opp)
    for x, y, z in LINES:
        s = (b[x] + b[y] + b[z]) * side
        if s == 3: score += 3
        elif s == -3: score -= 3
        elif s == 2: score += 2
        elif s == -2: score -= 2
    for p in range(24):
        if b[p]:
            score += 0.3 * b[p] * side * sum(b[q] == 0 for q in NEIGHBORS[p])
    return score


# ---------- NPCs ----------
class NPC:
    """Basisklasse: übersetzt einen ganzen Zug in MillEnv-Teilaktionen."""

    def __init__(self, seed=None):
        self.rng, self.plan = random.Random(seed), []

    def choose(self, b, side, hand, hand_opp, fly, seen):
        raise NotImplementedError

    def act(self, env):
        side = int(env.isPlaying)
        me, opp = (1, 0) if side == 1 else (0, 1)
        mid_move = env.moveNeeded in (2, 3) or (env.moveNeeded == 0 and env.gamePhase[me] == 2)
        if not mid_move:                                  # neuer Zug -> neu planen
            b = [int(x) for x in env.board]
            seen = {tuple(int(x) for x in s) for s in env.previusStates[1:]} | {tuple(b)}
            f, t, r = self.choose(b, side, env.inHand[me], env.inHand[opp], env.gamePhase[me] == 2, seen)
            if f is None:
                self.plan = [t]
            elif env.gamePhase[me] == 2:
                self.plan = [f, t]
            else:                                         # Richtung: 0 hoch, 1 rechts, 2 runter, 3 links
                self.plan = [f, (1 if t > f else 3) if t in HORIZONTAL[f] else (2 if t > f else 0)]
            if r is not None:
                self.plan.append(r)
        if not self.plan:                                 # jemand anderes hat den Zug begonnen
            return int(self.rng.choice(list(env.getValidMoves())))
        return int(self.plan.pop(0))


class RandomNPC(NPC):
    """Baseline: irgendein erlaubter Zug."""

    def choose(self, b, side, hand, hand_opp, fly, seen):
        return random_move(b, side, hand, fly, self.rng)


class RuleNPC(NPC):
    """MITTEL: feste Prioritäten, schaut nur einen Zug weit.
    0. kein Remis durch Wiederholung  1. Mühle schließen  2. möglichst wenige Mühlen-Drohungen des Gegners übrig lassen
    3. eigene Drohungen / Zweier aufbauen  4. Zufall bei Gleichstand"""

    def choose(self, b, side, hand, hand_opp, fly, seen):
        def rank(m):
            ok = not repeats(b, m, side, seen)
            do(b, m, side)
            h = max(hand - 1, 0)
            key = (ok, m[2] is not None, -threats(b, -side, hand_opp), threats(b, side, h), open_twos(b, side),
                   self.rng.random())
            undo(b, m, side)
            return key
        return max(full_moves(b, side, hand, fly), key=rank)


class EasyNPC(RuleNPC):
    """LEICHT: wie MITTEL, macht aber mit Wahrscheinlichkeit eps einen Zufallszug."""

    def __init__(self, eps=0.5, seed=None):
        super().__init__(seed)
        self.eps = eps

    def choose(self, b, side, hand, hand_opp, fly, seen):
        if self.rng.random() < self.eps:
            return random_move(b, side, hand, fly, self.rng)
        return super().choose(b, side, hand, hand_opp, fly, seen)


class AlphaBetaNPC(NPC):
    """SCHWER: Minimax mit Alpha-Beta-Pruning, `depth` ganze Züge voraus."""
    WIN = 1000.0

    def __init__(self, depth=3, seed=None):
        super().__init__(seed)
        self.depth = depth

    def search(self, b, side, hand, hand_opp, depth, alpha, beta):
        stones = b.count(side)
        if hand == 0 and stones < 3:
            return -self.WIN - depth
        if depth == 0:
            return evaluate(b, side, hand, hand_opp)
        moves = full_moves(b, side, hand, stones == 3)
        if not moves:
            return -self.WIN - depth
        moves.sort(key=lambda m: m[2] is None)            # Mühlen zuerst -> mehr Pruning
        for m in moves:
            do(b, m, side)
            v = -self.search(b, -side, hand_opp, max(hand - 1, 0), depth - 1, -beta, -alpha)
            undo(b, m, side)
            if v > alpha:
                alpha = v
                if alpha >= beta: break
        return alpha

    def choose(self, b, side, hand, hand_opp, fly, seen):
        moves = full_moves(b, side, hand, fly)
        self.rng.shuffle(moves)                           # sonst spielt der NPC immer dieselbe Partie
        moves.sort(key=lambda m: m[2] is None)
        best, alpha = moves[0], -1e9
        for m in moves:
            draw = repeats(b, m, side, seen)
            do(b, m, side)
            if draw:
                v = 0.0
            else:
                v = -self.search(b, -side, hand_opp, max(hand - 1, 0), self.depth - 1, -1e9, -alpha)
            undo(b, m, side)
            if v > alpha:
                best, alpha = m, v
        return best


def make_npc(level, seed=None):
    return {"zufall": lambda: RandomNPC(seed), "leicht": lambda: EasyNPC(0.5, seed),
            "mittel": lambda: RuleNPC(seed), "schwer": lambda: AlphaBetaNPC(3, seed)}[level]()


# ---------- Turnier ----------
def play(job):
    from MillEnv import MillEnv
    a, b, seed = job
    env = MillEnv()                                       # pro Spiel neu: reset() leert previusStates nicht
    color = 1 if seed % 2 == 0 else -1                    # Farben abwechseln
    npcs = {color: make_npc(a, seed), -color: make_npc(b, seed + 10 ** 6)}
    n, spent, calls = 0, 0.0, 0
    while env.isFinished() == 0 and n < 1000:
        side = env.isPlaying
        t = time.perf_counter()
        m = npcs[side].act(env)
        if side == color:
            spent += time.perf_counter() - t; calls += 1
        valid, _ = env.makeMove(m)
        assert valid, (a, b, seed, m, env.moveNeeded)
        n += 1
    w = env.isFinished()
    return (1 if w == color else -1 if w == -color else 0), n, spent / calls


if __name__ == "__main__":
    from itertools import combinations
    from multiprocessing import Pool
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with Pool() as pool:
        for a, b in combinations(["schwer", "mittel", "leicht", "zufall"], 2):
            r = pool.map(play, [(a, b, s) for s in range(n)], chunksize=2)
            w, d = sum(x[0] == 1 for x in r), sum(x[0] == 0 for x in r)
            print(f"{a:7s} vs {b:7s}: {w:3d} Siege {d:3d} Remis {n - w - d:3d} Niederlagen"
                  f" | {1000 * sum(x[2] for x in r) / n:6.1f} ms/Teilaktion | Ø {sum(x[1] for x in r) / n:.0f} Teilaktionen", flush=True)
