# bode-bench

Python Tkinter app that drives a **Rigol DG1022** function generator and a **Rigol DS1054Z** oscilloscope over USB with **PyVISA**, then measures a circuit's **transfer function** and plots the result.

<!-- Add a screenshot of the interface here: ![Interface](screenshot.png) -->

## Features

- Set the generator: signal type (sine, square, triangle, noise), frequency, amplitude and offset
- Connect to both instruments from one window and see their `*IDN?` replies
- Run / Stop the scope with one button, and Autoset
- Acquire channel 1 and plot the waveform (matplotlib)
- Compute the transfer function of a circuit (gain vs frequency) from generator and scope data

## Hardware

- Rigol DG1022 function generator (USB)
- Rigol DS1054Z oscilloscope (USB)
- BNC cable from the generator **CH1 output** to the scope **CH1 input**
- For a transfer function: generator output to the circuit input, circuit output to the scope (**adjust** to your wiring)

## Requirements

- Python 3.9 or newer
- A VISA library on the PC (for example NI-VISA)
- Python packages:

```bash
pip install pyvisa numpy matplotlib
```

## Setup

1. Plug in both instruments and power them on.
2. List the instrument addresses:

```python
import pyvisa
print(pyvisa.ResourceManager().list_resources())
```

3. Copy your addresses into the top of `interface_scope.py` (and `test_instruments.py`):

```python
SCOPE_ADDR = 'USB0::0x1AB1::0x04CE::<your scope serial>::INSTR'
GEN_ADDR   = 'USB0::0x0400::0x09C4::<your generator serial>::INSTR'
```

## Usage

Test the connection first:

```bash
python test_instruments.py
```

You should see both instruments' `*IDN?` replies, then a square wave measured on the scope.

Start the interface:

```bash
python interface_scope.py
```

1. Click **Connect**.
2. Choose signal, frequency, amplitude and offset, then click **Configure**.
3. Click **Autoset**, wait a few seconds, then **Acquire** to plot the waveform.
4. Use **Stop / Run** to freeze or release the scope screen.

### Transfer function (adjust)

The generator applies a sine at each frequency of a sweep to the circuit input. For each frequency the scope measures the input and output amplitudes. The gain is `|H(f)| = Vout / Vin`, shown in dB as `20·log10(Vout / Vin)`, and plotted against frequency.

## Files

| File | Purpose |
|------|---------|
| `Bode_analyzer(2).py` | Main Tkinter application |

## Notes on the Rigol DG1022

- Use the long SCPI forms, for example `APPLy:SQUare 1000,2,0` (shape, frequency, amplitude in Vpp, offset).
- Send commands with short pauses; the generator can drop commands sent too fast.
- The generator assumes a 50 Ω load. Into the scope's high-impedance input the amplitude doubles, unless the generator is set to **High Z**.
- If the front panel is locked (**RMT** on the screen), press **Local**.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `VI_ERROR_IO` on the generator | Power-cycle the generator, replug USB, and test `*IDN?` in NI MAX |
| `InvalidSession` | The instrument was closed. Reopen it with `rm.open_resource(...)` |
| Scope shows no signal | Check the cable (generator CH1 to scope CH1) and that the generator output is on |
| Resource busy | Close other programs using the instrument (NI MAX, other Python shells) |



## Author

Atamnia Mondher

## Author

Your name
