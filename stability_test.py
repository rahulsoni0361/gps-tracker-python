"""
Statistical test: is 4.84x SNR a real GPS signal or noise?

With non-coherent averaging over K epochs, each epoch contributing
|correlation|^2, the noise follows chi-squared distribution.

For N=1023 samples, K=10 epochs:
- Under H0 (noise only): each |corr[i]|^2 ~ exponential
- Sum of K exponentials ~ gamma(K, theta)
- Peak/mean ratio for N=1023 bins, K epochs

Also: check if PRN8 at 0Hz Doppler with chip=176 is consistent
across multiple epochs (real signal is stable, noise peak moves).
"""
import numpy as np

raw = np.fromfile(r'..\client_data\L1_20211202_084700_4MHz_IQ.bin', dtype=np.int8)
FS=4.092e6; F_CODE=1.023e6; N_CHIPS=1023; N1MS=int(FS/1e3); CPS=F_CODE/FS
samples=raw.astype(np.float32)

G2_TAPS={8:(2,9)}
def gen_ca(prn):
    t1,t2=G2_TAPS[prn]; t1-=1; t2-=1
    g1=[1]*10; g2=[1]*10; c=np.empty(N_CHIPS,dtype=np.float32)
    for i in range(N_CHIPS):
        chip=(g1[9]^g2[t1]^g2[t2])&1; c[i]=1.0-2.0*chip
        g1=[(g1[2]^g1[9])&1]+g1[:9]
        g2=[(g2[1]^g2[2]^g2[5]^g2[7]^g2[8]^g2[9])&1]+g2[:9]
    return c

t=np.arange(N1MS,dtype=np.float64)/FS
ca=gen_ca(8)[(np.arange(N1MS)*CPS).astype(int)%N_CHIPS]
ca_fft=np.conj(np.fft.fft(ca.astype(np.complex64)))
w=np.exp(-1j*2*np.pi*0*t).astype(np.complex64)  # fd=0

print('PRN8, fd=0Hz: peak chip index across 20 individual epochs')
print('(real signal: peak stays near same chip; noise: peak wanders)')
for ep in range(20):
    seg=samples[ep*N1MS:(ep+1)*N1MS].astype(np.complex64)
    corr=np.abs(np.fft.ifft(np.fft.fft(seg*w)*ca_fft))
    peak_chip=int(corr.argmax())
    snr=corr.max()/corr.mean()
    print(f'  ep{ep:2d}: peak_chip={peak_chip:4d}  ({peak_chip*CPS:.1f} chips)  SNR={snr:.2f}x')

print()
print('Expected noise peak chip: random (uniform over 0-4091)')
print('Real signal peak chip: stable within ~2 chips across epochs')
