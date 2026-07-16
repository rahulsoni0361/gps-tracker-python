"""
Try Q,I order instead of I,Q order.
Also try: use only I channel, only Q channel.
PocketSDR may output Q0,I0,Q1,I1 or have other byte ordering.
"""
import numpy as np

raw = np.fromfile(r'..\client_data\L1_20211202_084700_4MHz_IQ.bin', dtype=np.int8)
FS=4.092e6; F_CODE=1.023e6; N_CHIPS=1023; N1MS=int(FS/1e3); CPS=F_CODE/FS

G2_TAPS={1:(2,6),5:(1,9),13:(6,7),15:(8,9),20:(4,7),
         8:(2,9),9:(3,10),16:(9,10),26:(6,8)}
def gen_ca(prn):
    t1,t2=G2_TAPS[prn]; t1-=1; t2-=1
    g1=[1]*10; g2=[1]*10; c=np.empty(N_CHIPS,dtype=np.float32)
    for i in range(N_CHIPS):
        chip=(g1[9]^g2[t1]^g2[t2])&1; c[i]=1.0-2.0*chip
        g1=[(g1[2]^g1[9])&1]+g1[:9]
        g2=[(g2[1]^g2[2]^g2[5]^g2[7]^g2[8]^g2[9])&1]+g2[:9]
    return c

t=np.arange(N1MS,dtype=np.float64)/FS

def best_snr(samples_cx, label):
    best=0; bp=0; bf=0
    for prn in G2_TAPS:
        ca=gen_ca(prn)[(np.arange(N1MS)*CPS).astype(int)%N_CHIPS]
        ca_fft=np.conj(np.fft.fft(ca.astype(np.complex64)))
        for fd in np.arange(-5000,5001,500):
            w=np.exp(-1j*2*np.pi*fd*t).astype(np.complex64)
            power=np.zeros(N1MS)
            for ep in range(10):
                seg=samples_cx[ep*N1MS:(ep+1)*N1MS]
                corr=np.abs(np.fft.ifft(np.fft.fft(seg*w)*ca_fft))
                power+=corr**2
            snr=power.max()/power.mean()
            if snr>best: best=snr; bp=prn; bf=fd
    print(f'{label}: best={best:.2f}x  PRN{bp}  fd={bf:+.0f}Hz')

# Q first, then I
QI = (raw[1::2].astype(np.float32)+1j*raw[0::2].astype(np.float32)).astype(np.complex64)
best_snr(QI, "Q,I order (Q first)")

# I only
I_only = raw[0::2].astype(np.float32).astype(np.complex64)
best_snr(I_only, "I channel only")

# Q only  
Q_only = raw[1::2].astype(np.float32).astype(np.complex64)
best_snr(Q_only, "Q channel only")

# Conjugate: I - jQ
IQ_conj = (raw[0::2].astype(np.float32)-1j*raw[1::2].astype(np.float32)).astype(np.complex64)
best_snr(IQ_conj, "I - jQ (conjugate)")
