"""
Virtual instrument: transfer function (Bode plot) measurement
Rigol DG1022 function generator + Rigol DS1054Z oscilloscope
Python + tkinter + tkinter.ttk + matplotlib + pyvisa

WIRING
  Generator CH1 output  -> input of the circuit under test
  Scope CH1             -> input of the circuit  (what goes in)
  Scope CH2             -> output of the circuit (what comes out)
  All grounds connected together.

HOW IT WORKS
  For every frequency of the sweep the program:
    1. sets the generator to a sine at that frequency,
    2. sets the scope time base to show about 5 periods,
    3. adjusts the vertical scale of CH1 and CH2 so the signals fill the screen,
    4. reads both waveforms and fits a sine on each one,
    5. gain  = amplitude CH2 / amplitude CH1  (plotted in dB),
       phase = phase CH2 - phase CH1          (plotted in degrees).
  The waits are done with win.after() so the window never freezes.

  Choose "test" in both Connection lists to try the program without any
  instrument: it then simulates an RC low-pass filter with fc = 1 kHz.
"""

import time
import csv
import tkinter as tk
import tkinter.ttk as ttk
from tkinter import filedialog
import numpy as np
import pyvisa
import matplotlib as mpl
mpl.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
SCOPE_ADDR = 'USB0::0x1AB1::0x04CE::DS1ZA192712223::INSTR'   # Rigol DS1054Z
GEN_ADDR = 'USB0::0x0400::0x09C4::DG1D194204274::INSTR'      # Rigol DG1022
TEST = 'test'          # name used in the lists for the simulated instruments

PROBE = 1              # probe ratio set on CH1 and CH2 when connecting.
                       # 1 = BNC cable or probe switched to 1X
                       # 10 = probe switched to 10X

PERIODS_ON_SCREEN = 5  # periods shown on the scope during a measurement
UNITS = {"Hz": 1, "kHz": 1e3, "MHz": 1e6}
SHAPE = {"SIN": "SIN", "SQU": "SQU", "TRI": "RAMP", "NOIS": "NOIS"}

GREEN = '#2e9d2e'
RED = '#d22020'


# ------------------------------------------------------------------
# Simulated instruments (used when "test" is selected)
# ------------------------------------------------------------------
class FakeGenerator:
    """Behaves like the DG1022 for the few commands used here."""
    def __init__(self):
        self.freq = 1000.0
        self.amp = 1.0

    def write(self, cmd):
        word, _, value = cmd.partition(' ')
        if word == 'FREQ':
            self.freq = float(value)
        elif word == 'VOLT':
            self.amp = float(value)

    def query(self, cmd):
        return 'SIMULATED,DG1022,test'

    def close(self):
        pass


class FakeScope:
    """Behaves like the DS1054Z: CH1 = generator, CH2 = RC low-pass (fc = 1 kHz)."""
    FC = 1000.0

    def __init__(self, gen):
        self.gen = gen
        self.tscale = 1e-3
        self.vscale = {1: 1.0, 2: 1.0}
        self.source = 1
        self.running = True

    @staticmethod
    def _125(x):
        """Round to the 1-2-5 steps used by real scopes."""
        steps = np.array([1, 2, 5, 10])
        dec = 10 ** np.floor(np.log10(x))
        return float(steps[np.argmin(abs(steps * dec - x))] * dec)

    def write(self, cmd):
        word, _, value = cmd.partition(' ')
        if word == ':TIM:MAIN:SCAL':
            self.tscale = self._125(float(value))
        elif word in (':CHAN1:SCAL', ':CHAN2:SCAL'):
            self.vscale[int(word[5])] = min(10.0, max(1e-3, self._125(float(value))))
        elif word == ':WAV:SOUR':
            self.source = int(value[-1])
        elif word == ':STOP':
            self.running = False
        elif word == ':RUN':
            self.running = True

    def query(self, cmd):
        if cmd == '*IDN?':
            return 'SIMULATED,DS1054Z,test'
        if cmd == ':TRIG:STAT?':
            return 'AUTO' if self.running else 'STOP'
        if cmd == ':TIM:MAIN:SCAL?':
            return str(self.tscale)
        if cmd in (':CHAN1:SCAL?', ':CHAN2:SCAL?'):
            return str(self.vscale[int(cmd[5])])
        if cmd == ':WAV:XINC?':
            return str(12 * self.tscale / 1200)
        if cmd == ':WAV:XOR?':
            return str(-6 * self.tscale)
        if cmd == ':WAV:YINC?':
            return str(self.vscale[self.source] / 25)
        if cmd == ':WAV:YOR?':
            return '0'
        if cmd == ':WAV:YREF?':
            return '127'
        return '0'

    def query_binary_values(self, cmd, datatype='B', container=np.array):
        f = self.gen.freq
        t = -6 * self.tscale + np.arange(1200) * 12 * self.tscale / 1200
        h = 1 / (1 + 1j * f / self.FC) if self.source == 2 else 1
        v = abs(h) * self.gen.amp / 2 * np.cos(2 * np.pi * f * t + np.angle(h))
        v = v + np.random.normal(0, 0.003, v.size)
        raw = np.round(v / (self.vscale[self.source] / 25) + 127)
        return np.clip(raw, 0, 255).astype(np.uint8)

    def close(self):
        pass


# ------------------------------------------------------------------
# Small helper functions
# ------------------------------------------------------------------
def fit_sine(t, v, f):
    """Least-squares fit of v = A cos(wt) + B sin(wt) + C at the known frequency f.
    Returns (z, quality): the modulus of the complex number z is the amplitude and its
    angle the phase; quality goes from 0 (only noise) to 1 (perfect sine at f)."""
    w = 2 * np.pi * f
    M = np.column_stack((np.cos(w * t), np.sin(w * t), np.ones_like(t)))
    (a, b, c), *_ = np.linalg.lstsq(M, v, rcond=None)
    residual = v - M @ np.array([a, b, c])
    var = np.var(v)
    quality = 1 - np.var(residual) / var if var > 0 else 0.0
    return complex(a, -b), quality


def volts_per_div(vpp):
    """Smallest 1-2-5 scope step (V/div) that keeps a vpp signal within 6 of the 8 divisions."""
    target = max(vpp, 0.006) / 6
    for dec in 10.0 ** np.arange(-3, 2):
        for step in (1, 2, 5):
            if step * dec >= target * 0.999:
                return step * dec
    return 10.0


def log_freqs(fmin, fmax, n):
    """n frequencies evenly spaced on a log scale between fmin and fmax."""
    return np.logspace(np.log10(fmin), np.log10(fmax), int(n))


def estimated_time(freqs):
    """Rough measurement time in seconds (scope must capture a few screens per point)."""
    return sum(1.5 + 3 * PERIODS_ON_SCREEN / f for f in freqs)


def fmt_freq(f):
    if f >= 1e6:
        return "%g MHz" % (f / 1e6)
    if f >= 1e3:
        return "%g kHz" % (f / 1e3)
    return "%g Hz" % f


# ------------------------------------------------------------------
# Main application
# ------------------------------------------------------------------
class App(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Bode plot analyzer - Rigol DG1022 + Rigol DS1054Z")
        self.protocol("WM_DELETE_WINDOW", self.quit_app)

        self.gen = None
        self.scope = None
        self.running = False          # True while a sweep is in progress
        self.freqs = []               # frequencies of the current sweep
        self.idx = 0                  # index of the frequency being measured
        self.tries = 0                # vertical scale adjustments for this point
        self.results = []             # (f, gain, gain_dB, phase_deg)
        self.active_button = None

        try:
            self.rm = pyvisa.ResourceManager()
            resources = list(self.rm.list_resources())
        except Exception as e:
            print("VISA not available:", e)
            self.rm = None
            resources = []
        print("VISA resources found:", resources)

        left = tk.Frame(self)
        left.grid(row=0, column=0, padx=5, pady=5, sticky=tk.N)
        self.build_connection(left, resources)
        self.build_decade(left)
        self.build_interval(left)
        self.build_state(left)

        notebook = ttk.Notebook(self)
        notebook.grid(row=0, column=1, padx=5, pady=5, sticky=tk.NSEW)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self.build_bode_tab(notebook)
        self.build_manual_tab(notebook)

        self.update_estimates()

    # ---------------- user interface ----------------
    def build_connection(self, master, resources):
        fr = tk.LabelFrame(master, text="Connection", padx=5, pady=5)
        fr.grid(row=0, column=0, padx=5, pady=5, sticky=tk.EW)

        choices = tuple(resources) + (TEST,)
        tk.Label(fr, text="Generator:").grid(row=0, column=0, sticky=tk.E, padx=5, pady=3)
        self.cbGen = ttk.Combobox(fr, state="readonly", values=choices, width=34)
        self.cbGen.set(GEN_ADDR if GEN_ADDR in resources else TEST)
        self.cbGen.grid(row=0, column=1, padx=5, pady=3)

        tk.Label(fr, text="Scope:").grid(row=1, column=0, sticky=tk.E, padx=5, pady=3)
        self.cbScope = ttk.Combobox(fr, state="readonly", values=choices, width=34)
        self.cbScope.set(SCOPE_ADDR if SCOPE_ADDR in resources else TEST)
        self.cbScope.grid(row=1, column=1, padx=5, pady=3)

        tk.Label(fr, text="Amplitude (Vpp):").grid(row=2, column=0, sticky=tk.E, padx=5, pady=3)
        self.spSweepAmp = ttk.Spinbox(fr, from_=0.1, to=20, increment=0.5, width=8)
        self.spSweepAmp.set("2")
        self.spSweepAmp.grid(row=2, column=1, sticky=tk.W, padx=5, pady=3)

        ttk.Button(fr, text="Connect", command=self.connect).grid(row=3, column=0, columnspan=2, pady=5)

    def build_decade(self, master):
        fr = tk.LabelFrame(master, text="Sweep by decade", padx=5, pady=5)
        fr.grid(row=1, column=0, padx=5, pady=5, sticky=tk.EW)

        tk.Label(fr, text="Low frequency:").grid(row=0, column=0, sticky=tk.E, padx=5, pady=3)
        self.cbDecLow = ttk.Combobox(fr, state="readonly", width=9,
                                     values=("1 Hz", "10 Hz", "100 Hz", "1 kHz", "10 kHz", "100 kHz"))
        self.cbDecLow.current(newindex=1)
        self.cbDecLow.grid(row=0, column=1, sticky=tk.W, padx=5, pady=3)

        tk.Label(fr, text="Decades:").grid(row=1, column=0, sticky=tk.E, padx=5, pady=3)
        self.cbDecN = ttk.Combobox(fr, state="readonly", width=4, values=("1", "2", "3", "4", "5"))
        self.cbDecN.current(newindex=3)
        self.cbDecN.grid(row=1, column=1, sticky=tk.W, padx=5, pady=3)

        tk.Label(fr, text="Points/decade:").grid(row=2, column=0, sticky=tk.E, padx=5, pady=3)
        self.cbDecPts = ttk.Combobox(fr, state="readonly", width=4, values=("5", "10", "20", "50"))
        self.cbDecPts.current(newindex=1)
        self.cbDecPts.grid(row=2, column=1, sticky=tk.W, padx=5, pady=3)

        self.lbDecTime = tk.Label(fr, text="", fg='gray')
        self.lbDecTime.grid(row=3, column=0, columnspan=2, pady=3)

        self.btnDec = ttk.Button(fr, text="Start", command=lambda: self.start_stop('decade'))
        self.btnDec.grid(row=4, column=0, columnspan=2, pady=5)

        for cb in (self.cbDecLow, self.cbDecN, self.cbDecPts):
            cb.bind("<<ComboboxSelected>>", self.update_estimates)

    def build_interval(self, master):
        fr = tk.LabelFrame(master, text="Sweep by interval", padx=5, pady=5)
        fr.grid(row=2, column=0, padx=5, pady=5, sticky=tk.EW)

        tk.Label(fr, text="Low frequency (Hz):").grid(row=0, column=0, sticky=tk.E, padx=5, pady=3)
        self.spIntLow = ttk.Spinbox(fr, from_=1, to=20e6, increment=10, width=10,
                                    command=self.update_estimates)
        self.spIntLow.set("100")
        self.spIntLow.grid(row=0, column=1, sticky=tk.W, padx=5, pady=3)

        tk.Label(fr, text="High frequency (Hz):").grid(row=1, column=0, sticky=tk.E, padx=5, pady=3)
        self.spIntHigh = ttk.Spinbox(fr, from_=1, to=20e6, increment=100, width=10,
                                     command=self.update_estimates)
        self.spIntHigh.set("10000")
        self.spIntHigh.grid(row=1, column=1, sticky=tk.W, padx=5, pady=3)

        tk.Label(fr, text="Points:").grid(row=2, column=0, sticky=tk.E, padx=5, pady=3)
        self.cbIntPts = ttk.Combobox(fr, state="readonly", width=4, values=("5", "10", "20", "50", "100"))
        self.cbIntPts.current(newindex=2)
        self.cbIntPts.grid(row=2, column=1, sticky=tk.W, padx=5, pady=3)

        self.lbIntTime = tk.Label(fr, text="", fg='gray')
        self.lbIntTime.grid(row=3, column=0, columnspan=2, pady=3)

        self.btnInt = ttk.Button(fr, text="Start", command=lambda: self.start_stop('interval'))
        self.btnInt.grid(row=4, column=0, columnspan=2, pady=5)

        self.cbIntPts.bind("<<ComboboxSelected>>", self.update_estimates)
        self.spIntLow.bind("<KeyRelease>", self.update_estimates)
        self.spIntHigh.bind("<KeyRelease>", self.update_estimates)

    def build_state(self, master):
        fr = tk.LabelFrame(master, text="State", padx=5, pady=5)
        fr.grid(row=3, column=0, padx=5, pady=5, sticky=tk.EW)

        self.pbar = ttk.Progressbar(fr, length=280, mode='determinate')
        self.pbar.grid(row=0, column=0, columnspan=2, padx=5, pady=5)

        self.ledGen = tk.Label(fr, width=2, bg=RED)
        self.ledGen.grid(row=1, column=0, padx=5, pady=2)
        tk.Label(fr, text="Generator connection").grid(row=1, column=1, sticky=tk.W)

        self.ledScope = tk.Label(fr, width=2, bg=RED)
        self.ledScope.grid(row=2, column=0, padx=5, pady=2)
        tk.Label(fr, text="Oscilloscope connection").grid(row=2, column=1, sticky=tk.W)

        self.lbStatus = tk.Label(fr, text="Not connected", wraplength=280, justify=tk.LEFT)
        self.lbStatus.grid(row=3, column=0, columnspan=2, padx=5, pady=5, sticky=tk.W)

        ttk.Button(fr, text="Save data (CSV)", command=self.save_csv).grid(row=4, column=0, columnspan=2, pady=5)

    def build_bode_tab(self, notebook):
        frPlt = tk.Frame(notebook)
        notebook.add(frPlt, text="Bode plot")

        self.fgBode = Figure(figsize=(6, 6), dpi=100)
        self.fgBode.suptitle('Bode plot', fontsize=12)
        self.fgBode.subplots_adjust(hspace=0.35)
        self.spAmpl = self.fgBode.add_subplot(211)
        self.spPhas = self.fgBode.add_subplot(212)
        self.clear_bode()

        self.cvBode = FigureCanvasTkAgg(self.fgBode, master=frPlt)
        self.cvBode.draw()
        self.cvBode.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        tb = NavigationToolbar2Tk(self.cvBode, frPlt)
        tb.update()

    def build_manual_tab(self, notebook):
        """Your earlier interface: manual generator settings + one scope capture."""
        tab = tk.Frame(notebook)
        notebook.add(tab, text="Manual / waveform")

        frGen = tk.LabelFrame(tab, text="Generator", padx=5, pady=5)
        frGen.grid(row=0, column=0, padx=5, pady=5, sticky=tk.NW)

        tk.Label(frGen, text="Signal").grid(row=0, column=0, padx=5, pady=5)
        self.cbSignal = ttk.Combobox(frGen, state="readonly", values=tuple(SHAPE), width=6)
        self.cbSignal.current(newindex=0)
        self.cbSignal.grid(row=0, column=1, padx=5, pady=5)

        tk.Label(frGen, text="Frequency").grid(row=0, column=2, padx=5, pady=5)
        self.spFreq = ttk.Spinbox(frGen, from_=0, to=80000, increment=1, width=8)
        self.spFreq.set("1")
        self.spFreq.grid(row=0, column=3, padx=5, pady=5)
        self.cbUnit = ttk.Combobox(frGen, state="readonly", values=tuple(UNITS), width=5)
        self.cbUnit.current(newindex=1)        # kHz
        self.cbUnit.grid(row=0, column=4, sticky=tk.W, padx=5, pady=5)

        tk.Label(frGen, text="Amplitude").grid(row=1, column=2, padx=5, pady=5)
        self.spAmp = ttk.Spinbox(frGen, from_=0, to=20, increment=1, width=8)
        self.spAmp.set("2")
        self.spAmp.grid(row=1, column=3, padx=5, pady=5)
        tk.Label(frGen, text="Vpp").grid(row=1, column=4, sticky=tk.W, padx=5, pady=5)

        tk.Label(frGen, text="Offset").grid(row=2, column=2, padx=5, pady=5)
        self.spOFF = ttk.Spinbox(frGen, from_=-10, to=10, increment=1, width=8)
        self.spOFF.set("0")
        self.spOFF.grid(row=2, column=3, padx=5, pady=5)
        tk.Label(frGen, text="V").grid(row=2, column=4, sticky=tk.W, padx=5, pady=5)

        ttk.Button(frGen, text="Configure", command=self.configure_gen).grid(
            row=3, column=0, columnspan=5, padx=5, pady=10)

        frScope = tk.LabelFrame(tab, text="Oscilloscope", padx=5, pady=5)
        frScope.grid(row=0, column=1, padx=5, pady=5, sticky=tk.NW)
        ttk.Button(frScope, text="Acquire", command=self.acquire).grid(row=0, column=0, padx=5, pady=5)
        self.btnRun = ttk.Button(frScope, text="Stop", command=self.toggle_run)
        self.btnRun.grid(row=1, column=0, padx=5, pady=5)
        ttk.Button(frScope, text="Autoset", command=self.autoset).grid(row=2, column=0, padx=5, pady=5)

        frPlt = tk.Frame(tab)
        frPlt.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky=tk.NSEW)
        tab.rowconfigure(1, weight=1)
        tab.columnconfigure(1, weight=1)

        self.fgWave = Figure(figsize=(6, 3.5), dpi=100)
        self.spWave = self.fgWave.add_subplot(111)
        self.spWave.set_xlabel('Time (ms)')
        self.spWave.set_ylabel('Voltage (V)')
        self.spWave.grid(True)
        self.cvWave = FigureCanvasTkAgg(self.fgWave, master=frPlt)
        self.cvWave.draw()
        self.cvWave.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        tb = NavigationToolbar2Tk(self.cvWave, frPlt)
        tb.update()

    def status(self, text, ok=True):
        self.lbStatus.config(text=text, fg=GREEN if ok else RED)

    # ---------------- connection ----------------
    def connect(self):
        if self.running:
            return
        for inst in (self.gen, self.scope):
            if inst is not None:
                inst.close()
        self.gen = self.scope = None
        self.ledGen.config(bg=RED)
        self.ledScope.config(bg=RED)
        msg = ""

        # Generator (settings that work with the DG1022)
        try:
            if self.cbGen.get() == TEST:
                self.gen = FakeGenerator()
                idn_gen = "simulated generator"
            else:
                self.gen = self.rm.open_resource(self.cbGen.get())
                self.gen.timeout = 10000
                self.gen.write_termination = '\n'
                self.gen.read_termination = '\n'
                self.gen.query_delay = 0.3
                try:
                    idn_gen = self.gen.query('*IDN?').strip()
                except Exception:
                    idn_gen = "DG1022 (no IDN reply)"
            self.ledGen.config(bg=GREEN)
            msg += "Generator: " + idn_gen
        except Exception as e:
            self.gen = None
            msg += "Generator error: " + str(e)

        # Oscilloscope
        try:
            if self.cbScope.get() == TEST:
                if not isinstance(self.gen, FakeGenerator):
                    raise ValueError("choose 'test' for the generator too")
                self.scope = FakeScope(self.gen)
            else:
                self.scope = self.rm.open_resource(self.cbScope.get())
                self.scope.timeout = 5000
            idn = self.scope.query('*IDN?').strip()
            try:
                amp = float(self.spSweepAmp.get())
            except ValueError:
                amp = 2.0
            self.setup_scope(amp, 0, 1000)
            self.btnRun.config(text="Run" if self.scope.query(':TRIG:STAT?').strip() == 'STOP' else "Stop")
            self.ledScope.config(bg=GREEN)
            msg += "\nScope: " + idn
        except Exception as e:
            self.scope = None
            msg += "\nScope error: " + str(e)

        self.status(msg, ok=self.gen is not None and self.scope is not None)

    def setup_scope(self, amp, offs, freq):
        """Set the scope so both channels show the generator signal correctly:
        CH1 and CH2 on, same probe ratio, DC coupling, centred, V/div chosen so the
        signal fills about 6 of the 8 divisions, trigger on CH1, time base ~5 periods."""
        s = self.scope
        s.write(':RUN')
        for ch in (1, 2):
            s.write(':CHAN%d:DISP ON' % ch)
            s.write(':CHAN%d:PROB %g' % (ch, PROBE))
            s.write(':CHAN%d:COUP DC' % ch)
            s.write(':CHAN%d:BWL OFF' % ch)
            s.write(':CHAN%d:INV OFF' % ch)
            s.write(':CHAN%d:SCAL %.3e' % (ch, volts_per_div(amp)))
            s.write(':CHAN%d:OFFS %g' % (ch, -offs))
        s.write(':TRIG:MODE EDGE')
        s.write(':TRIG:EDG:SOUR CHAN1')
        s.write(':TRIG:EDG:SLOP POS')
        s.write(':TRIG:EDG:LEV %g' % offs)
        s.write(':TRIG:SWE AUTO')
        if freq > 0:
            s.write(':TIM:MAIN:SCAL %.3e' % (PERIODS_ON_SCREEN / (12 * freq)))

    def send(self, cmd):
        """Send a command to the generator (the DG1022 drops commands sent too fast)."""
        self.gen.write(cmd)
        if not isinstance(self.gen, FakeGenerator):
            time.sleep(0.1)

    # ---------------- frequency lists ----------------
    def decade_freqs(self):
        value, unit = self.cbDecLow.get().split()
        fmin = float(value) * UNITS[unit]
        n_dec = int(self.cbDecN.get())
        pts = int(self.cbDecPts.get())
        return log_freqs(fmin, fmin * 10 ** n_dec, n_dec * pts + 1)

    def interval_freqs(self):
        fmin = float(self.spIntLow.get())
        fmax = float(self.spIntHigh.get())
        if fmin <= 0 or fmax <= fmin:
            raise ValueError("High frequency must be bigger than low frequency (both > 0)")
        return log_freqs(fmin, fmax, int(self.cbIntPts.get()))

    def update_estimates(self, event=None):
        self.lbDecTime.config(text="Estimated time: %d s" % estimated_time(self.decade_freqs()))
        try:
            self.lbIntTime.config(text="Estimated time: %d s" % estimated_time(self.interval_freqs()))
        except ValueError:
            self.lbIntTime.config(text="Estimated time: -")

    # ---------------- sweep ----------------
    def start_stop(self, kind):
        """One button per sweep: it reads 'Start' when idle and 'Stop' while running."""
        if self.running:
            self.finish("Sweep stopped by user", ok=False)
            return
        if self.gen is None or self.scope is None:
            self.status("Connect the generator and the scope first", ok=False)
            return
        try:
            self.freqs = self.decade_freqs() if kind == 'decade' else self.interval_freqs()
            amp = float(self.spSweepAmp.get())
        except ValueError as e:
            self.status("Wrong value: " + str(e), ok=False)
            return

        try:
            self.send("FUNC SIN")
            self.send("VOLT:UNIT VPP")
            self.send("VOLT " + str(amp))
            self.send("VOLT:OFFS 0")
            self.send("FREQ " + str(self.freqs[0]))
            self.send("OUTP ON")
            self.setup_scope(amp, 0, self.freqs[0])
        except Exception as e:
            self.status("Instrument error: " + str(e), ok=False)
            return

        self.results = []
        self.idx = 0
        self.running = True
        self.active_button = self.btnDec if kind == 'decade' else self.btnInt
        other = self.btnInt if kind == 'decade' else self.btnDec
        self.active_button.config(text="Stop")
        other.state(['disabled'])
        self.pbar.config(maximum=len(self.freqs), value=0)
        self.clear_bode()
        self.cvBode.draw()
        self.after(300, self.set_frequency)

    def set_frequency(self):
        """Step 1 of a point: new frequency on the generator, new time base on the scope."""
        if not self.running:
            return
        f = self.freqs[self.idx]
        try:
            self.send("FREQ %.6g" % f)
            self.scope.write(':RUN')
            self.scope.write(':TIM:MAIN:SCAL %.3e' % (PERIODS_ON_SCREEN / (12 * f)))
            self.tscale = float(self.scope.query(':TIM:MAIN:SCAL?'))
        except Exception as e:
            self.finish("Instrument error: " + str(e), ok=False)
            return
        self.tries = 0
        self.status("Measuring %s  (%d/%d)" % (fmt_freq(f), self.idx + 1, len(self.freqs)))
        self.after(self.wait_ms(), self.measure)

    def wait_ms(self):
        """Time for the scope to capture new screens after a change."""
        return int(1000 * (0.4 + 2 * 12 * self.tscale))

    def read_channel(self, ch):
        """Read the screen data of one channel. Returns (raw bytes, time, volts)."""
        s = self.scope
        s.write(':WAV:SOUR CHAN%d' % ch)
        s.write(':WAV:MODE NORM')
        s.write(':WAV:FORM BYTE')
        xinc = float(s.query(':WAV:XINC?'))
        xor = float(s.query(':WAV:XOR?'))
        yinc = float(s.query(':WAV:YINC?'))
        yor = float(s.query(':WAV:YOR?'))
        yref = float(s.query(':WAV:YREF?'))
        raw = s.query_binary_values(':WAV:DATA?', datatype='B', container=np.array)
        raw = np.asarray(raw, dtype=float)
        volts = (raw - yor - yref) * yinc
        t = xor + np.arange(len(volts)) * xinc
        return raw, t, volts

    def measure(self):
        """Step 2 of a point: read CH1 and CH2, fix their vertical scale if needed, compute H(f)."""
        if not self.running:
            return
        f = self.freqs[self.idx]
        try:
            self.scope.write(':STOP')          # both channels come from the same capture
            data = {ch: self.read_channel(ch) for ch in (1, 2)}

            # Vertical scale check: signal clipped or too small -> change scale and retry
            rescale = False
            for ch, (raw, t, v) in data.items():
                scale = float(self.scope.query(':CHAN%d:SCAL?' % ch))
                span = raw.max() - raw.min()           # about 25 counts per division
                if raw.max() >= 250 or raw.min() <= 5:
                    new = scale * 3                    # clipped: zoom out
                elif span < 50 and scale > 0.0011:
                    new = max(0.001, (v.max() - v.min()) / 5)   # too small: zoom in
                else:
                    continue
                self.scope.write(':CHAN%d:SCAL %.3e' % (ch, min(new, 10 * PROBE)))
                rescale = True
            if rescale and self.tries < 4:
                self.tries += 1
                self.scope.write(':RUN')
                self.after(self.wait_ms(), self.measure)
                return

            c1, q1 = fit_sine(data[1][1], data[1][2], f)
            c2, q2 = fit_sine(data[2][1], data[2][2], f)
        except Exception as e:
            self.finish("Measurement error: " + str(e), ok=False)
            return

        vpp1, vpp2 = 2 * abs(c1), 2 * abs(c2)
        print("f = %-12s  CH1 = %.4g Vpp (quality %.2f)   CH2 = %.4g Vpp (quality %.2f)"
              % (fmt_freq(f), vpp1, q1, vpp2, q2))

        # Signal checks: stop with a clear message instead of plotting noise
        if q1 < 0.8:
            self.finish("CH1 shows no clean sine at %s (%.3g Vpp). Check that the generator "
                        "output is ON and that its cable goes to the circuit input and to scope CH1."
                        % (fmt_freq(f), vpp1), ok=False)
            return
        if q2 < 0.5 and self.idx == 0:
            self.finish("CH2 shows only noise at %s (%.3g Vpp). Check that scope CH2 is "
                        "connected to the circuit output, and that the circuit is fed by the "
                        "generator. Use the 'Manual / waveform' tab, Acquire, to see both channels."
                        % (fmt_freq(f), vpp2), ok=False)
            return

        h = c2 / c1
        gain = abs(h)
        phase = np.degrees(np.angle(h))
        self.results.append((f, gain, 20 * np.log10(gain), phase))
        print("        gain = %8.3f dB   phase = %7.1f deg%s"
              % (20 * np.log10(gain), phase, "   (CH2 noisy, point not reliable)" if q2 < 0.5 else ""))
        self.plot_bode()
        self.pbar.config(value=self.idx + 1)

        self.idx += 1
        if self.idx < len(self.freqs):
            self.after(10, self.set_frequency)
        else:
            self.finish("Sweep finished: %d points" % len(self.results))

    def finish(self, text, ok=True):
        self.running = False
        if self.active_button is not None:
            self.active_button.config(text="Start")
        self.btnDec.state(['!disabled'])
        self.btnInt.state(['!disabled'])
        try:
            self.scope.write(':RUN')
        except Exception:
            pass
        self.status(text, ok)

    # ---------------- plots ----------------
    def clear_bode(self):
        self.spAmpl.clear()
        self.spAmpl.set_title('Amplitude', fontdict={'fontsize': 10})
        self.spAmpl.set_ylabel('Gain (dB)')
        self.spAmpl.grid(True, which='both')
        self.spPhas.clear()
        self.spPhas.set_title('Phase', fontdict={'fontsize': 10})
        self.spPhas.set_ylabel('Phase (deg)')
        self.spPhas.set_xlabel('Frequency (Hz)')
        self.spPhas.grid(True, which='both')

    def plot_bode(self):
        r = np.array(self.results)
        self.clear_bode()
        self.spAmpl.semilogx(r[:, 0], r[:, 2], 'o-', markersize=3)
        self.spPhas.semilogx(r[:, 0], r[:, 3], 'o-', markersize=3, color='tab:orange')
        self.cvBode.draw()

    def save_csv(self):
        if not self.results:
            self.status("No data to save yet", ok=False)
            return
        name = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")],
                                            initialfile="bode.csv")
        if not name:
            return
        with open(name, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(["frequency_Hz", "gain", "gain_dB", "phase_deg"])
            w.writerows(self.results)
        self.status("Data saved to " + name)

    # ---------------- manual tab (your earlier script) ----------------
    def configure_gen(self):
        if self.gen is None:
            self.status("Connect the generator first", ok=False)
            return
        try:
            freq = float(self.spFreq.get()) * UNITS[self.cbUnit.get()]
            amp = float(self.spAmp.get())
            offs = float(self.spOFF.get())
        except ValueError:
            self.status("Enter numbers only", ok=False)
            return
        signal = self.cbSignal.get()
        try:
            self.send("FUNC " + SHAPE[signal])
            if signal == "TRI":
                self.send("FUNC:RAMP:SYMM 50")
            self.send("FREQ " + str(freq))
            self.send("VOLT:UNIT VPP")
            self.send("VOLT " + str(amp))
            self.send("VOLT:OFFS " + str(offs))
            self.send("OUTP ON")
            if self.scope is not None:
                self.setup_scope(amp, offs, freq if signal != "NOIS" else 1000)
                self.btnRun.config(text="Stop")
            self.status("Generator and scope configured")
        except Exception as e:
            self.status("Generator error: " + str(e), ok=False)

    def toggle_run(self):
        if self.scope is None:
            self.status("Connect the scope first", ok=False)
            return
        try:
            if self.scope.query(':TRIG:STAT?').strip() == 'STOP':
                self.scope.write(':RUN')
                self.btnRun.config(text="Stop")
                self.status("Scope running")
            else:
                self.scope.write(':STOP')
                self.btnRun.config(text="Run")
                self.status("Scope stopped")
        except Exception as e:
            self.status("Run/Stop error: " + str(e), ok=False)

    def autoset(self):
        if self.scope is None:
            self.status("Connect the scope first", ok=False)
            return
        try:
            self.scope.write(':AUT')
            self.status("Autoset sent, wait 2-3 s then Acquire")
        except Exception as e:
            self.status("Autoset error: " + str(e), ok=False)

    def acquire(self):
        """Read CH1 and CH2 and plot them."""
        if self.scope is None:
            self.status("Connect the scope first", ok=False)
            return
        if self.running:
            self.status("Wait for the sweep to finish", ok=False)
            return
        try:
            self.spWave.clear()
            for ch in (1, 2):
                raw, t, volts = self.read_channel(ch)
                self.spWave.plot(t * 1e3, volts, label='CH%d' % ch)
        except Exception as e:
            self.status("Acquisition error: " + str(e), ok=False)
            return
        self.spWave.set_xlabel('Time (ms)')
        self.spWave.set_ylabel('Voltage (V)')
        self.spWave.legend(loc='upper right')
        self.spWave.grid(True)
        self.cvWave.draw()
        self.status("Acquired %d points per channel" % len(volts))

    # ---------------- closing ----------------
    def quit_app(self):
        self.running = False
        for inst in (self.gen, self.scope):
            if inst is not None:
                try:
                    inst.close()
                except Exception:
                    pass
        self.destroy()


if __name__ == '__main__':
    App().mainloop()
