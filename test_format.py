"""
Test different interpretations of the 4MHz IQ file format.
The file has 4M bytes of 2-bit quantised data {-3,-1,+1,+3}.

Possibilities:
A) Interleaved IQ: I0,Q0,I1,Q1... -> 2M complex samples at 4MHz = 500ms
B) I-only real: all 4M are I samples at 4MHz = 1000ms (no Q channel)
C) Interleaved IQ but at 8.184MHz real rate (4.092MHz each I and Q)

Try acquisition with each interpretation and compare peak SNR.
"""
import numpy as np

raw = np.fromfile(r'..\client_data\L1_20211202_084700_4MHz_IQ.bin', dtype=np.int8)
F_CODE = 1.023e6; N_CHIPS = 1023

G2_TAPS = {
    5:(1,9), 13:(6,7), 15:(8,9), 20:(4,7), 1:(2,6)
}
def gen_ca(prn):
    t1,t2=G2_TAPS[prn]; t1-=1; t2-=1
    g1=[1]*10; g2=[1]*10; c=np.empty(N_CHIPS,dtype=np.float32)
    for i in range(N_CHIPS):
        chip=(g1[9]^g2[t1]^g2[t2])&1; c[i]=1.0-2.0*chip
        g1=[(g1[2]^g1[9])&1]+g1[:9]
        g2=[(g2[1]^g2[2]^g2[5]^g2[7]^g2[8]^g2[9])&1]+g2[:9]
    return c

def test_acq(samples_cx, FS, label):
    N1MS = int(FS/1e3)
    CPS = F_CODE/FS
    seg = samples_cx[:N1MS]
    t = np.arange(N1MS, dtype=np.float64)/FS
    best_overall = 0; best_prn = 0; best_fd = 0
    for prn in [1, 5, 13, 15, 20]:
        idx = (np.arange(N1MS)*CPS).astype(int)%N_CHIPS
        ca = gen_ca(prn)[idx].astype(np.complex64)
        ca_fft = np.conj(np.fft.fft(ca))
        for fd in np.arange(-5000,5001,500):
            w = np.exp(-1j*2*np.pi*fd*t).astype(np.complex64)
            corr = np.abs(np.fft.ifft(np.fft.fft(seg*w)*ca_fft))
            snr = corr.max()/corr.mean()
            if snr > best_overall:
                best_overall=snr; best_prn=prn; best_fd=fd
    print(f'{label}: best SNR={best_overall:.2f}x  PRN{best_prn}  fd={best_fd:+.0f}Hz')

print("Testing file format interpretations...")
print()

# A: Interleaved IQ at 4.092MHz
I = raw[0::2].astype(np.float32)
Q = raw[1::2].astype(np.float32)
sA = (I + 1j*Q).astype(np.complex64)
test_acq(sA, 4.092e6, "A) IQ interleaved 4.092MHz")

# B: I-only real at 4.092MHz (treat Q as independent I stream)
sB = raw[:int(4.092e3)].astype(np.complex64)  # just I channel
test_acq(raw[:len(raw)].astype(np.float32).astype(np.complex64), 4.092e6, "B) All samples as real 4.092MHz")

# C: IQ at 2.046MHz (each channel at half rate)
sC = (raw[0::2].astype(np.float32)+1j*raw[1::2].astype(np.float32)).astype(np.complex64)
test_acq(sC, 2.046e6, "C) IQ interleaved 2.046MHz (half rate)")

# D: IQ interleaved but F_IF=1.023MHz (not zero-IF)
print()
print("Testing with F_IF = 1.023 MHz on interpretation A:")
N1MS = int(4.092e3)
t = np.arange(N1MS, dtype=np.float64)/4.092e6
for prn in [1,5,13,15,20]:
    idx=(np.arange(N1MS)*F_CODE/4.092e6).astype(int)%N_CHIPS
    ca=gen_ca(prn)[idx].astype(np.complex64)
    ca_fft=np.conj(np.fft.fft(ca))
    best=0; bfd=0
    for fd in np.arange(-5000,5001,500):
        w=np.exp(-1j*2*np.pi*(1.023e6+fd)*t).astype(np.complex64)
        corr=np.abs(np.fft.ifft(np.fft.fft(sA[:N1MS]*w)*ca_fft))
        snr=corr.max()/corr.mean()
        if snr>best: best=snr; bfd=fd
    print(f'  PRN{prn:2d}  SNR={best:.2f}  fd={bfd:+.0f}Hz')
