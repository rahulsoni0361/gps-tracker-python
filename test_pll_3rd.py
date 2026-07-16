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

class PLL2:
    def __init__(self, Bn=25.0, T=1e-3):
        zeta=0.707; wn=Bn/(zeta+1/(4*zeta))
        self.a2=2*zeta*wn; self.a3=wn*wn; self.T=T
        self.s1=0.0
    def update(self, e):
        self.s1+=self.T*e
        return self.a2*e+self.a3*self.s1

class DLL1:
    def __init__(self, Bn=2.0, T=1e-3):
        self.g=2*Bn*T; self.s=0.0
    def update(self, e):
        self.s+=self.g*e
        return self.s

samples = load_samples(DATA_FILE)
N_epochs = len(samples) // N_1MS

# PRN 31
prn = 31
cf = -200.0
dp = 296.41
cp_rad = 0.0
pll = PLL2()
dll = DLL1()

code = gen_ca(prn)
history = []

for ep in range(N_epochs):
    seg = samples[ep*N_1MS:(ep+1)*N_1MS]
    n = len(seg)
    
    t = np.arange(n, dtype=np.float32) / FS
    ph = 2*np.pi*cf*t + cp_rad
    ci = np.cos(ph).astype(np.float32)
    cq = -np.sin(ph).astype(np.float32)
    
    bi = seg.real*ci - seg.imag*cq
    bq = seg.real*cq + seg.imag*ci
    
    ce = rep(code, dp, -0.5, n)
    cpp = rep(code, dp, 0.0, n)
    cl = rep(code, dp, +0.5, n)
    
    Ip = float(bi@cpp)/n
    Qp = float(bq@cpp)/n
    Ie = float(bi@ce)/n
    Qe = float(bq@ce)/n
    Il = float(bi@cl)/n
    Ql = float(bq@cl)/n
    
    E = float(np.sqrt(Ie*Ie+Qe*Qe))
    L = float(np.sqrt(Il*Il+Ql*Ql))
    
    pe = float(np.arctan2(Qp, Ip)) if abs(Ip)>1e-12 else 0.0
    de = float(0.5*(E-L)/(E+L)) if (E+L)>1e-12 else 0.0
    
    fc = pll.update(pe) / (2 * np.pi)
    dc = dll.update(de)
    
    cp_rad = (cp_rad + 2*np.pi*cf*(n/FS)) % (2*np.pi)
    cf += fc
    dp = (dp + n*CPS + dc) % N_CHIPS
    
    history.append((ep, dp, cf, Ip, Qp, pe))

pe_std = np.std([np.degrees(h[5]) for h in history[-100:]])
print(f"Final Doppler: {cf:.1f} Hz | PLL Phase Error Std (last 100 epochs): {pe_std:.2f} deg")

print("\nEpoch | Code Phase | Carrier Freq (Hz) |   Ip    |   Qp    | Phase Err (deg)")
print("-" * 75)
for ep, dp_val, cf_val, Ip_val, Qp_val, pe_val in history[:10]:
    print(f"{ep:5d} | {dp_val:10.2f} | {cf_val:17.2f} | {Ip_val:7.4f} | {Qp_val:7.4f} | {np.degrees(pe_val):15.1f}")
print("...")
for ep, dp_val, cf_val, Ip_val, Qp_val, pe_val in history[-10:]:
    print(f"{ep:5d} | {dp_val:10.2f} | {cf_val:17.2f} | {Ip_val:7.4f} | {Qp_val:7.4f} | {np.degrees(pe_val):15.1f}")
