"""Was macht das Modell falsch? Spielt nur, trainiert nichts.

    python diagnose.py              (nimmt dqn.pt)
    python diagnose.py lauf1.pt     (nimmt ein anderes Modell)
"""
import random
import sys

import numpy as np
import torch

import dqn
from MillEnv import MillEnv
from npcs import full_moves, in_mill, make_npc

SPIELE = 100
EPS = 0.05              # wie am Ende des Trainings


def muehlen_zuege(env):
    """Alle (von, nach), mit denen der Spieler am Zug gerade eine Mühle schließen kann."""
    seite = int(env.isPlaying)
    ich = 1 if seite == 1 else 0
    b = [int(x) for x in env.board]
    zuege = set()
    for f, t, _ in full_moves(b, seite, env.inHand[ich], env.gamePhase[ich] == 2):
        b2 = b[:]
        if f is not None:
            b2[f] = 0
        b2[t] = seite
        if in_mill(b2, t):
            zuege.add((f, t))
    return zuege


def miss(netz, art):
    """art: 'netz' = höchster Q-Wert, 'zufall' = alles zufällig"""
    z = dict(siege=0, remis=0, niederlagen=0, wiederholung=0, zeitlimit=0)
    moeglich = geschlossen = schiebezuege = zurueck = 0
    q_werte, echte = [], []
    for spiel in range(SPIELE):
        env, npc, farbe = MillEnv(), make_npc("zufall"), 1 if spiel % 2 else -1
        ich = 1 if farbe == 1 else 0
        verlauf, vorher, letzter_zug = [], None, None
        for _ in range(dqn.MAX_AKTIONEN):
            if env.isFinished() != 0:
                break
            if env.isPlaying != farbe:
                env.makeMove(npc.act(env))
                continue
            fliegt = env.gamePhase[ich] == 2
            if env.moveNeeded == 1 or (env.moveNeeded == 0 and not fliegt):     # neuer Zug beginnt
                vorher = (bool(muehlen_zuege(env)), env.board.copy(), env.moveNeeded)
            s, maske = dqn.zustand(env), dqn.erlaubt(env)
            with torch.no_grad():
                q = netz(torch.from_numpy(s)).numpy()
            q[~maske] = -np.inf
            if art == "zufall" or random.random() < EPS:
                a = int(random.choice(np.flatnonzero(maske)))
            else:
                a = int(q.argmax())
            verlauf.append((float(q.max()), dqn.vorsprung(env, farbe)))
            nahm_weg = env.moveNeeded == 3
            env.makeMove(a - dqn.OFFSET[env.moveNeeded])
            zu_ende = env.isPlaying != farbe or env.moveNeeded == 3 or env.isFinished() != 0
            if vorher and zu_ende and not nahm_weg:                             # Zug fertig
                konnte, brett, start = vorher
                if konnte:
                    moeglich += 1
                    geschlossen += env.isPlaying == farbe and env.moveNeeded == 3
                if start == 1:
                    weg = np.flatnonzero((brett == farbe) & (env.board != farbe))
                    hin = np.flatnonzero((brett != farbe) & (env.board == farbe))
                    if len(weg) == 1 and len(hin) == 1:
                        zug = (int(weg[0]), int(hin[0]))
                        schiebezuege += 1
                        zurueck += letzter_zug == zug[::-1]
                        letzter_zug = zug
                vorher = None
        e = dqn.ergebnis(env, farbe)
        z["siege" if e == 1 else "niederlagen" if e == -1 else "remis"] += 1
        if e == 0:
            z["zeitlimit" if env.isFinished() == 0 else "wiederholung"] += 1
        # tatsächlich erreichte (abgezinste) Belohnung ab jeder Entscheidung
        g, v_danach = float(e), dqn.vorsprung(env, farbe)
        for k, (q_max, v) in enumerate(reversed(verlauf)):
            g = dqn.R_STEIN * (v_danach - v) + (g if k == 0 else dqn.GAMMA * g)
            v_danach = v
            q_werte.append(q_max)
            echte.append(g)
    print(f"  Ergebnis:                 {z['siege']} Siege, {z['remis']} Remis, {z['niederlagen']} Niederlagen")
    print(f"  Remis durch:              {z['wiederholung']}x Wiederholung, {z['zeitlimit']}x Zeitlimit")
    print(f"  Muehle moeglich:          {moeglich}x, davon geschlossen {100 * geschlossen / max(moeglich, 1):.0f} %")
    print(f"  Zug sofort zurueckgenommen: {100 * zurueck / max(schiebezuege, 1):.0f} % der Schiebezuege")
    if art == "netz":
        print(f"  Q-Wert (erwartet):        {np.mean(q_werte):+.2f}")
        print(f"  Tatsaechlich erreicht:    {np.mean(echte):+.2f}", flush=True)


if __name__ == "__main__":
    datei = sys.argv[1] if len(sys.argv) > 1 else dqn.DATEI
    torch.set_num_threads(1)
    modell = dqn.neues_netz()
    modell.load_state_dict(dqn.lade(datei)[0])          # neues und altes Speicherformat
    print(f"1) Dein Modell ({datei})", flush=True)
    miss(modell, "netz")
    print("2) Untrainiertes Netz", flush=True)
    miss(dqn.neues_netz(), "netz")
    print("3) Reiner Zufall", flush=True)
    miss(dqn.neues_netz(), "zufall")
