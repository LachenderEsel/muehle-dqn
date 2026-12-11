"""Was alle lernenden Verfahren gemeinsam haben: Gegner und Kurs, Trainingsschleife, Speichern, Testen.

Die Methoden (dqn.py, dqn_zuege.py, dqn_folge.py, td.py) liefern nur noch ihr Netz, ihren Lerner und ihr
Trainingsspiel. Alles andere passiert hier, damit alle unter genau denselben Bedingungen trainieren.
"""
import csv
import os
import shutil
import time
from collections import deque

import torch

from MillEnv import MillEnv
from npcs import HORIZONTAL, EasyNPC, make_npc

# ---------- Kurs: der Gegner wächst mit ----------
KURS_ZIEL = 70          # ab so vielen Siegen in 100 Spielen kommt der nächste Gegner
PHASE_MAX = 1000        # in der Rotation: spätestens nach so vielen Spielen wird trotzdem gewechselt
MAX_AKTIONEN = 400      # danach zählt ein Spiel als Remis

# 1. Kurs: von 100 % Zufallszügen bis 0 % (= "mittel"), danach "schwer"
STUFEN = [f"fehler{p}" for p in range(100, -1, -10)] + ["schwer"]
# 2. Rotation, sobald "schwer" geschafft ist: abwechselnd schwächer und "schwer", damit nichts verlernt wird
ROTATION = [name for p in (100, 90, 10, 80, 20, 70, 30, 60, 40, 50) for name in (f"fehler{p}", "schwer")]


def gegner(name):
    """fehlerNN = feste Regeln mit NN % Zufallszügen (fehler100 = Zufall, fehler50 = leicht, fehler0 = mittel)."""
    if name.startswith("fehler"):
        return EasyNPC(int(name[6:]) / 100)
    return make_npc(name)


class Kurs:
    """Merkt sich, wo das Training gerade steht. Wird mit dem Modell gespeichert, damit "weiter" dort weitermacht."""

    def __init__(self, stand=None):
        self.phase, self.index, self.spiele = "kurs", 0, 0
        if stand and stand.get("phase") in ("kurs", "rotation"):
            self.phase, self.spiele = stand["phase"], int(stand.get("spiele", 0))
            self.index = int(stand.get("index", 0)) % len(self.liste())
        self.npc = gegner(self.name)

    def liste(self):
        return STUFEN if self.phase == "kurs" else ROTATION

    @property
    def name(self):
        return self.liste()[self.index]

    def stand(self):
        return {"phase": self.phase, "index": self.index, "spiele": self.spiele}

    def weiter(self, siege, spiele=100):
        """Nach jeweils 100 Spielen aufrufen. Gibt eine Meldung zurück, wenn der Gegner wechselt, sonst None."""
        self.spiele += spiele
        if self.phase == "kurs":
            if siege < KURS_ZIEL:
                return None
            if self.index + 1 < len(STUFEN):
                self.index += 1
                meldung = "Stufe geschafft!"
            else:
                self.phase, self.index = "rotation", 0
                meldung = "Kurs geschafft! Ab jetzt Rotation."
        else:
            if siege < KURS_ZIEL and self.spiele < PHASE_MAX:
                return None
            self.index = (self.index + 1) % len(ROTATION)
            meldung = "Rotation: Gegner geschafft!" if siege >= KURS_ZIEL else "Rotation: Zeit um."
        self.spiele, self.npc = 0, gegner(self.name)
        return f"{meldung} Naechster Gegner: {self.name}"


# ---------- Spielen ----------
def ergebnis(env, farbe):
    w = env.isFinished()
    return 1 if w == farbe else -1 if w == -farbe else 0


def vorsprung(env, farbe):
    """Eigene Steine minus gegnerische Steine (auf dem Brett und in der Hand)."""
    ich, er = (1, 0) if farbe == 1 else (0, 1)
    return env.onBoard[ich] + env.inHand[ich] - env.onBoard[er] - env.inHand[er]


def spiele_partie(spieler):
    """spieler = {1: ..., -1: ...}, jeder mit act(env)"""
    env = MillEnv()
    for _ in range(MAX_AKTIONEN):
        if env.isFinished() != 0:
            break
        env.makeMove(spieler[env.isPlaying].act(env))
    return env


def teilaktionen(env, von, nach):
    """Ein ganzer Zug (von -> nach) als MillEnv-Aktionen: Stein wählen, dann Richtung oder Zielfeld."""
    ich = 1 if env.isPlaying == 1 else 0
    if env.gamePhase[ich] == 2:                                # springen
        return [von, nach]
    if nach in HORIZONTAL[von]:
        return [von, 1 if nach > von else 3]                   # rechts / links
    return [von, 2 if nach > von else 0]                       # runter / hoch


# ---------- Modelle speichern und laden ----------
def speichere(datei, netz, **info):
    torch.save({"netz": netz.state_dict(), **info}, datei)


def lade(datei):
    """Gibt (Gewichte, Zusatzinfos) zurück. Ältere Modelle bestehen nur aus den Gewichten."""
    daten = torch.load(datei)
    if isinstance(daten, dict) and "netz" in daten:
        return daten["netz"], daten
    return daten, {}


# ---------- Trainieren und testen ----------
def trainieren(methode, lerner, spiel, gegner_name, spiele, start_datei, eps, params, stopdatei=None, zusatz=None,
               stufe=None):
    """Die Trainingsschleife für alle Methoden.

    lerner:  hat .netz und .lade(gewichte)
    spiel:   spiel(lerner, gegner, farbe, epsilon) -> +1 / 0 / -1; gegner ist None beim Spiel gegen sich selbst
    eps:     (Start, Ende, Anzahl Spiele, in denen epsilon sinkt)
    params:  Lernparameter, kommen in jede Zeile des Logs
    zusatz:  (Spaltennamen, Funktion -> (Text, Werte)), z. B. der Lernfehler bei TD
    stufe:   Kurs an dieser Stelle beginnen ("fehler30", "schwer" oder "rotation"), z. B. für alte Modelle
    """
    datei, kurs, info = f"{methode}.pt", Kurs() if gegner_name == "kurs" else None, {}
    if start_datei:
        gewichte, info = lade(start_datei)
        lerner.lade(gewichte)
        print("Starte mit dem Modell", start_datei, flush=True)
        if kurs and info.get("kurs"):
            kurs = Kurs(info["kurs"])
            print("Kurs geht weiter bei:", kurs.name, flush=True)
    else:
        print("Starte mit einem NEUEN, untrainierten Modell", flush=True)
    if kurs and stufe:
        kurs = Kurs({"phase": "rotation", "index": 0} if stufe == "rotation" else {"phase": "kurs", "index": STUFEN.index(stufe)})
        print("Kurs beginnt bei:", kurs.name, flush=True)
    name = kurs.name if kurs else gegner_name
    npc = kurs.npc if kurs else None if gegner_name == "selbst" else gegner(gegner_name)
    zeit = time.strftime("%Y%m%d_%H%M%S")
    if os.path.exists(datei):
        shutil.copy(datei, f"{methode}_alt_{zeit}.pt")
        print(f"Bisheriges {datei} gesichert als {methode}_alt_{zeit}.pt", flush=True)

    def sichern(ziel):                                         # Kursstand mitspeichern, damit "weiter" weitermacht
        speichere(ziel, lerner.netz, methode=methode, kurs=kurs.stand() if kurs else info.get("kurs"))

    eps_start, eps_ende, eps_spiele = eps
    spalten, zusatz_funktion = zusatz or ([], None)
    logdatei, letzte, start = f"{methode}_log_{zeit}.csv", deque(maxlen=100), time.time()
    with open(logdatei, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["gegner", "spiel", "siege", "remis", "niederlagen", "epsilon", *spalten, *params])
        print("Einstellungen:", " ".join(f"{k}={v}" for k, v in params.items()),
              f"spiele={spiele} gegner={gegner_name}", flush=True)
        try:
            for i in range(1, spiele + 1):
                epsilon = max(eps_ende, eps_start - (eps_start - eps_ende) * i / eps_spiele)
                letzte.append(spiel(lerner, npc, 1 if i % 2 else -1, epsilon))
                if stopdatei and os.path.exists(stopdatei):    # die Oberfläche bittet ums Aufhören
                    print("Gestoppt.", flush=True)
                    break
                if i % 100:
                    continue
                z = [letzte.count(1), letzte.count(0), letzte.count(-1)]
                text, werte = zusatz_funktion() if zusatz_funktion else ("", [])
                print(f"Spiel {i:5d}/{spiele} gegen {name} | letzte 100: {z[0]} Siege, {z[1]} Remis, {z[2]} "
                      f"Niederlagen | epsilon {epsilon:.2f}{text} | {time.time() - start:.0f} s", flush=True)
                log.writerow([name, i, *z, round(epsilon, 3), *werte, *params.values()])
                f.flush()
                if kurs:
                    vorher, phase = kurs.name, kurs.phase
                    meldung = kurs.weiter(z[0])
                    if meldung:
                        if phase == "kurs":                    # Modell nach jeder geschafften Kursstufe aufheben
                            sichern(f"{methode}_kurs_{zeit}_{vorher}.pt")
                        name, npc = kurs.name, kurs.npc
                        letzte.clear()
                        print("   >>>", meldung, flush=True)
                sichern(datei)
        except KeyboardInterrupt:
            print("Abgebrochen.")
    sichern(datei)
    print("Modell gespeichert:", datei, "| Log:", logdatei, flush=True)


def teste(spieler, spiele=100):
    """spiele Spiele gegen jeden NPC, abwechselnd mit Schwarz und Weiß. Gelernt wird dabei nichts."""
    for name in ["zufall", "leicht", "mittel", "schwer"]:
        e = []
        for i in range(spiele):
            farbe = 1 if i % 2 else -1
            e.append(ergebnis(spiele_partie({farbe: spieler, -farbe: make_npc(name)}), farbe))
        print(f"gegen {name:7s}: {e.count(1)} Siege, {e.count(0)} Remis, {e.count(-1)} Niederlagen", flush=True)


def standard_argumente(beschreibung, methode, gegner_liste, extra=None):
    """Kommandozeile, die alle Methoden gleich verstehen."""
    import argparse
    p = argparse.ArgumentParser(description=beschreibung)
    p.add_argument("modus", choices=["train", "test"] + (extra or []))
    p.add_argument("--gegner", default="kurs", choices=["kurs"] + gegner_liste)
    p.add_argument("--spiele", type=int, default=None)
    p.add_argument("--weiter", action="store_true", help=f"vorhandenes {methode}.pt weitertrainieren")
    p.add_argument("--start", help="mit diesem Modell starten")
    p.add_argument("--gamma", type=float, help="Diskontfaktor")
    p.add_argument("--lernrate", type=float, help="Lernrate alpha")
    p.add_argument("--stufe", choices=STUFEN + ["rotation"],
                   help="Kurs hier beginnen lassen, z. B. --stufe schwer für Modelle ohne gespeicherten Kursstand")
    p.add_argument("--stopdatei", help="aufhören, sobald es diese Datei gibt (für die Oberfläche)")
    return p
