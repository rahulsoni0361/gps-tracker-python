"""
Try exact 4.000MHz sample rate (not 4.092MHz).
The filename says 4MHz, not 4.092MHz.
At exactly 4MHz: N_1MS=4000, CPS=1.023/4.0=0.25575 chips/sample
"""
import numpy as np

raw = np.fromfile(r'..\client_data\L1_20211202_084700_4MHz_IQ.bin', dtype=np.int8)
F_CODE=1.023e6; N_CHIPS=1023

G2_TAPS={1:(2,6),5:(1,9),13:(6,7),15:(8,9),20:(4,7),8:(2,9)}
def gen_ca(prn):
    t1,t2=G2_TAPS[prn]; t1-=1; t2-=1
    g1=[1]*10; g2=[1]*10; c=np.empty(N_CHIPS,dtype=np.float32)
    for i in range(N_CHIPS):
        chip=(g1[9]^g2[t1]^g2[t2])&1; c[i]=1.0-2.0*chip
        g1=[(g1[2]^g1[9])&1]+g1[:9]
        g2=[(g2[1]^g2[2]^g2[5]^g2[7]^g2[8]^g2[9])&1]+g2[:9]
    return c

for FS in [4.000e6, 4.096e6, 4.092e6]:
    N1MS=int(FS/1e3); CPS=F_CODE/FS
    I=(raw[0::2].astype(np.float32)+1j*raw[1::2].astype(np.float32)).astype(np.complex64)
    t=np.arange(N1MS,dtype=np.float64)/FS
    best=0; bp=0; bf=0
    for prn in G2_TAPS:
        ca=gen_ca(prn)[(np.arange(N1MS)*CPS).astype(int)%N_CHIPS]
        ca_fft=np.conj(np.fft.fft(ca.astype(np.complex64)))
        for fd in np.arange(-5000,5001,500):
            w=np.exp(-1j*2*np.pi*fd*t).astype(np.complex64)
            power=np.zeros(N1MS)
            for ep in range(10):
                seg=I[ep*N1MS:(ep+1)*N1MS]
                corr=np.abs(np.fft.ifft(np.fft.fft(seg*w)*ca_fft))
                power+=corr**2
            snr=power.max()/power.mean()
            if snr>best: best=snr; bp=prn; bf=fd
    dur=len(raw)/2/FS*1000
    print(f'Fs={FS/1e6:.3f}MHz N1MS={N1MS} dur={dur:.0f}ms: best={best:.2f}x PRN{bp} fd={bf:+.0f}Hz')
