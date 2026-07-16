# GPS M1 Python — Run Order

## Setup
```
pip install numpy matplotlib
```

## Files
| File | Purpose |
|---|---|
| `01_acquire.py` | Acquisition — finds satellites in client data |
| `02_track.py` | Tracking — FLL+PLL+DLL on client data |
| `results/` | Output JSON and plots |

## Run
```
cd D:\GPS_M1\m1_python
python 01_acquire.py
python 02_track.py
```

## Signal parameters
- File: `L1_20211202_084700_4MHz_IQ.bin`
- Format: int8 interleaved IQ (I0,Q0,I1,Q1,...)
- Sample rate: 4.092 MHz
- IF: 0 Hz (zero-IF / direct conversion)
- Duration: 500 ms

## Key difference from 12MHz reference code
Zero-IF means no carrier wipeoff against an intermediate frequency.
Carrier wipeoff = remove only the Doppler shift.
Complex IQ input: I = real, Q = imaginary, combined as I + jQ.
