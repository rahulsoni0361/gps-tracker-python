"""
Verify: treat file as I-only real samples at 4.092MHz with F_IF=0.
Run proper acquisition with non-coherent multi-epoch averaging.
"""
import numpy as np

raw = np.fromfile(r'..\client_data\L1_20211202_084700_4MHz_IQ.bin', dtype=np.int8)
FS = 4.092e6; F_CODE = 1.023e6; N_CHIPS = 1023
N1MS = int(FS/1e3)  # 4092
CPS = F_CODE/FS

# Treat as real I-only (same as GitHub file but at 4MHz instead of 12MHz)
samples = raw.astype(np.float32)
print(f'Samples: {len(samples):,}  Duration: {len(samples)/FS*1000:.0f}ms')

G2_TAPS = {5:(1,9),13:(6,7),15:(8,9),20:(4,7),1:(2,6),
            9:(3,10),16:(9,10),26:(2,5),27:(3,6)}
def gen_ca(prn):
    t1,t2=G2_TAPS[prn]; t1-=1; t2-=1
    g1=[1]*10; g2=[1]*10; c=np.empty(N_CHIPS,dtype=np.float32)
    for i in range(N_CHIPS):
        chip=(g1[9]^g2[t1]^g2[t2])&1; c[i]=1.0-2.0*chip
        g1=[(g1[2]^g1[9])&1]+g1[:9]
        g2=[(g2[1]^g2[2]^g2[5]^g2[7]^g2[8]^g2[9])&1]+g2[:9]
    return c

t = np.arange(N1MS, dtype=np.float64)/FS

# Non-coherent 5-epoch acquisition
print('\nNon-coherent 5-epoch acquisition (I-only, zero-IF):')
print(f'{"PRN":>4}  {"Best Doppler":>14}  {"Code phase":>12}  {"SNR":>6}')
for prn in G2_TAPS:
    idx=(np.arange(N1MS)*CPS).astype(int)%N_CHIPS
    ca=gen_ca(prn)[idx]
    ca_fft=np.conj(np.fft.fft(ca.astype(np.complex64)))
    best=0; bfd=0; bchip=0
    for fd in np.arange(-5000,5001,500):
        w=np.exp(-1j*2*np.pi*fd*t).astype(np.complex64)
        power=np.zeros(N1MS)
        for ep in range(5):
            seg=samples[ep*N1MS:(ep+1)*N1MS].astype(np.complex64)
            corr=np.abs(np.fft.ifft(np.fft.fft(seg*w)*ca_fft))
            power+=corr**2
        snr=power.max()/power.mean()
        if snr>best: best=snr; bfd=fd; bchip=int(power.argmax())
    cp=bchip*CPS
    print(f'{prn:4d}  {bfd:+14.0f} Hz  {cp:9.2f} chips  {best:6.2f}x')
