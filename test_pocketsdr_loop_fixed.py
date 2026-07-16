import numpy as np

DATA_FILE = r'D:\GPS_M1\client_data\L1_20211202_084700_4MHz_IQ.bin'
FS = 4.000e6
F_CODE = 1.023e6
N_CHIPS = 1023
N_1MS = int(FS / 1000)
CPS = F_CODE / FS
T = 1e-3

def gen_ca(prn):
    G2_TAPS = {
         1:(2,6),  2:(3,7),  3:(4,8),  4:(5,9),  5:(1,9),  6:(2,10),
         7:(1,8),  8:(2,9),  9:(3,10),10:(2,3), 11:(3,4), 12:(5,6),
        13:(6,7), 14:(7,8), 15:(8,9), 16:(9,10),17:(1,4), 18:(2,5),
        19:(3,6), 20:(4,7), 21:(5,8), 22:(6,9), 23:(1,3), 24:(4,6),
        25:(5,7), 26:(6,8), 27:(7,9), 28:(8,10),29:(1,6), 30:(2,7),
        31:(3,8), 32:(4,9),
    }
    t1,t2 = G2_TAPS[prn]; t1-=1; t2-=1
    g1=[1]*10; g2=[1]*10
    c=np.empty(N_CHIPS, dtype=np.float32)
    for i in range(N_CHIPS):
        chip=(g1[9]^g2[t1]^g2[t2])&1
        c[i]=1.0-2.0*chip
        g1=[(g1[2]^g1[9])&1]+g1[:9]
        g2=[(g2[1]^g2[2]^g2[5]^g2[7]^g2[8]^g2[9])&1]+g2[:9]
    return c

def rep(code, phase, off, n):
    return code[((np.arange(n)*CPS + phase + off) % N_CHIPS).astype(int)]

def load_samples(path):
    raw = np.fromfile(path, dtype=np.int8)
    I = raw[0::2].astype(np.float32)
    Q = raw[1::2].astype(np.float32)
    return (I - 1j*Q).astype(np.complex64)

samples = load_samples(DATA_FILE)
code = gen_ca(31)

# Initialize channel tracking parameters matching the official run
prn = 31
fd = -226.7  # Doppler frequency Hz from SIGNAL FOUND
coff = 0.28975e-3  # code offset in seconds from SIGNAL FOUND
adr = 0.0
T_total = 500 * T

ch_lock = 0
prev_Ip = 0.0
prev_Qp = 0.0
err_phas_prev = 0.0

# Loop parameters
B_FLL = 5.0
B_PLL = 15.0
B_DLL = 1.0

history = []

for ep in range(500):
    tau = T
    fc = fd
    adr += fd * tau
    coff -= fd / 1.57542e9 * tau
    
    # Large sample integer offset and fractional sample offset
    i = int(coff * FS) % N_1MS
    j = (coff * FS) % 1.0  # fractional sample offset
    
    phi = adr + fc * i / FS
    
    start_idx = ep * N_1MS + i
    if start_idx + N_1MS > len(samples):
        break
    seg = samples[start_idx : start_idx + N_1MS]
    n = len(seg)
    
    t = np.arange(n, dtype=np.float32) / FS
    ci = np.cos(2*np.pi*(fc*t + phi)).astype(np.float32)
    cq = -np.sin(2*np.pi*(fc*t + phi)).astype(np.float32)
    
    bi = seg.real*ci - seg.imag*cq
    bq = seg.real*cq + seg.imag*ci
    
    # Generate code replica using only the sub-sample fractional phase
    dp_frac = j * CPS
    
    ce = rep(code, dp_frac, -0.5, n)
    cpp = rep(code, dp_frac, 0.0, n)
    cl = rep(code, dp_frac, +0.5, n)
    
    Ip = float(bi@cpp)/n
    Qp = float(bq@cpp)/n
    Ie = float(bi@ce)/n
    Qe = float(bq@ce)/n
    Il = float(bi@cl)/n
    Ql = float(bq@cl)/n
    
    E = float(np.sqrt(Ie*Ie+Qe*Qe))
    L = float(np.sqrt(Il*Il+Ql*Ql))
    
    ch_lock += 1
    
    # FLL / PLL Loop Filter
    if ch_lock < 50:
        if ch_lock >= 2:
            dot = Ip * prev_Ip + Qp * prev_Qp
            cross = Ip * prev_Qp - Qp * prev_Ip
            if dot != 0.0:
                err_freq = np.arctan(cross / dot) / (2.0 * np.pi)
                fd -= B_FLL / 0.25 * err_freq
        pe = float(np.arctan2(Qp, Ip))
    else:
        if Ip != 0.0:
            err_phas = np.arctan(Qp / IP) / (2.0 * np.pi) if 'IP' in locals() else np.arctan(Qp / Ip) / (2.0 * np.pi)
            W = B_PLL / 0.53
            fd += 1.4 * W * (err_phas - err_phas_prev) + W * W * err_phas * T
            err_phas_prev = err_phas
        pe = float(np.arctan2(Qp, Ip))
        
    # DLL Loop Filter
    if E + L > 0.0:
        err_code = (E - L) / (E + L) / 2.0 * T / N_CHIPS
        coff -= B_DLL / 0.25 * err_code * T
        
    prev_Ip = Ip
    prev_Qp = Qp
    
    history.append((ep, coff * 1e3, fd, Ip, Qp, pe))

print("Epoch | Code Offset (ms) | Carrier Freq (Hz) |   Ip    |   Qp    | Phase Err (deg)")
print("-" * 80)
for ep, coff_val, cf_val, Ip_val, Qp_val, pe_val in history[:10]:
    print(f"{ep:5d} | {coff_val:16.7f} | {cf_val:17.2f} | {Ip_val:7.4f} | {Qp_val:7.4f} | {np.degrees(pe_val):15.1f}")
print("...")
for ep, coff_val, cf_val, Ip_val, Qp_val, pe_val in history[-10:]:
    print(f"{ep:5d} | {coff_val:16.7f} | {cf_val:17.2f} | {Ip_val:7.4f} | {Qp_val:7.4f} | {np.degrees(pe_val):15.1f}")

pe_std = np.std([np.degrees(h[5]) for h in history[-100:]])
print(f"\nFinal PLL Phase Error Std (last 100 epochs): {pe_std:.2f} deg")
