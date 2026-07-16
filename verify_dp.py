import numpy as np

DATA_FILE = r'D:\GPS_M1\client_data\L1_20211202_084700_4MHz_IQ.bin'
FS = 4.000e6
F_CODE = 1.023e6
N_CHIPS = 1023
N_1MS = int(FS / 1000)
CPS = F_CODE / FS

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

dp_init = 296.5
cf_sweep = np.arange(-1000, 1001, 50)

print("Doppler (Hz) | Integrated Power (20 epochs)")
print("-" * 45)

for cf in cf_sweep:
    total_power = 0.0
    for ep in range(20):
        seg = samples[ep*N_1MS:(ep+1)*N_1MS]
        n = len(seg)
        # Note: in each epoch, the phase of the carrier starts at the accumulated phase
        # Let's compute the cumulative phase properly!
        ph = (2 * np.pi * cf * (ep * n / FS)) % (2 * np.pi)
        
        t = np.arange(n, dtype=np.float32) / FS
        ci = np.cos(2*np.pi*cf*t + ph).astype(np.float32)
        cq = -np.sin(2*np.pi*cf*t + ph).astype(np.float32)
        
        bi = seg.real*ci - seg.imag*cq
        bq = seg.real*cq + seg.imag*ci
        
        cpp = rep(code, dp_init, 0.0, n)
        
        Ip = float(bi@cpp)/n
        Qp = float(bq@cpp)/n
        total_power += Ip*Ip + Qp*Qp
    print(f"{cf:12.1f} | {total_power:12.6f}")
