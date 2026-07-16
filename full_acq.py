import numpy as np

raw = np.fromfile(r'..\client_data\L1_20211202_084700_4MHz_IQ.bin', dtype=np.int8)
FS = 4.092e6; F_CODE = 1.023e6; N_CHIPS = 1023
N1MS = int(FS/1e3); CPS = F_CODE/FS
samples = raw.astype(np.float32)
t = np.arange(N1MS, dtype=np.float64)/FS

G2_TAPS = {1:(2,6),2:(3,7),3:(4,8),4:(5,9),5:(1,9),6:(2,10),
           7:(1,8),8:(2,9),9:(3,10),10:(2,3),11:(3,4),12:(5,6),
           13:(6,7),14:(7,8),15:(8,9),16:(9,10),17:(1,4),18:(2,5),
           19:(3,6),20:(4,7),21:(5,8),22:(6,9),23:(1,3),24:(4,6),
           25:(5,7),26:(6,8),27:(7,9),28:(8,10),29:(1,6),30:(2,7),
           31:(3,8),32:(4,9)}
def gen_ca(prn):
    t1,t2=G2_TAPS[prn]; t1-=1; t2-=1
    g1=[1]*10; g2=[1]*10; c=np.empty(N_CHIPS,dtype=np.float32)
    for i in range(N_CHIPS):
        chip=(g1[9]^g2[t1]^g2[t2])&1; c[i]=1.0-2.0*chip
        g1=[(g1[2]^g1[9])&1]+g1[:9]
        g2=[(g2[1]^g2[2]^g2[5]^g2[7]^g2[8]^g2[9])&1]+g2[:9]
    return c

# Full 32-PRN acquisition, 10 epochs, 500Hz steps
print('Full acquisition: 32 PRNs, 10 epochs, 500Hz Doppler step')
results=[]
for prn in range(1,33):
    idx=(np.arange(N1MS)*CPS).astype(int)%N_CHIPS
    ca=gen_ca(prn)[idx]
    ca_fft=np.conj(np.fft.fft(ca.astype(np.complex64)))
    best=0; bfd=0; bchip=0
    for fd in np.arange(-5000,5001,500):
        w=np.exp(-1j*2*np.pi*fd*t).astype(np.complex64)
        power=np.zeros(N1MS)
        for ep in range(10):
            seg=samples[ep*N1MS:(ep+1)*N1MS].astype(np.complex64)
            corr=np.abs(np.fft.ifft(np.fft.fft(seg*w)*ca_fft))
            power+=corr**2
        snr=power.max()/power.mean()
        if snr>best: best=snr; bfd=fd; bchip=int(power.argmax())
    results.append((prn,best,bfd,bchip*CPS))

results.sort(key=lambda x:-x[1])
print(f'{"PRN":>4}  {"SNR":>6}  {"Doppler":>10}  {"Code":>10}')
for prn,snr,fd,cp in results:
    flag=' <-- STRONG' if snr>5.5 else ''
    print(f'{prn:4d}  {snr:6.2f}x  {fd:+10.0f}Hz  {cp:7.2f}chips{flag}')
