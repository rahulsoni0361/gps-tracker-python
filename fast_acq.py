import numpy as np
import time, os

DATA_FILE = r'D:\GPS_M1\client_data\L1_20211202_084700_4MHz_IQ.bin'
F_CODE = 1.023e6
N_CHIPS = 1023

G2_TAPS = {
     1:(2,6),  2:(3,7),  3:(4,8),  4:(5,9),  5:(1,9),  6:(2,10),
     7:(1,8),  8:(2,9),  9:(3,10),10:(2,3), 11:(3,4), 12:(5,6),
    13:(6,7), 14:(7,8), 15:(8,9), 16:(9,10),17:(1,4), 18:(2,5),
    19:(3,6), 20:(4,7), 21:(5,8), 22:(6,9), 23:(1,3), 24:(4,6),
    25:(5,7), 26:(6,8), 27:(7,9), 28:(8,10),29:(1,6), 30:(2,7),
    31:(3,8), 32:(4,9),
}

def gen_ca(prn):
    t1, t2 = G2_TAPS[prn]
    t1 -= 1
    t2 -= 1
    g1 = [1] * 10
    g2 = [1] * 10
    c = np.empty(N_CHIPS, dtype=np.float32)
    for i in range(N_CHIPS):
        chip = (g1[9] ^ g2[t1] ^ g2[t2]) & 1
        c[i] = 1.0 - 2.0 * chip
        g1 = [(g1[2] ^ g1[9]) & 1] + g1[:9]
        g2 = [(g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]) & 1] + g2[:9]
    return c

def run_search(fs, iq_sign, num_epochs=10):
    raw = np.fromfile(DATA_FILE, dtype=np.int8)
    I = raw[0::2].astype(np.float32)
    Q = raw[1::2].astype(np.float32)
    
    # Apply sign
    samples = (I + iq_sign * 1j * Q).astype(np.complex64)
    
    n_1ms = int(fs / 1000)
    cps = F_CODE / fs
    
    # Generate CA code replicas upsampled
    ca_ffts = {}
    for prn in range(1, 33):
        code = gen_ca(prn)
        idx = (np.arange(n_1ms) * cps).astype(int) % N_CHIPS
        ca_up = code[idx]
        ca_ffts[prn] = np.conj(np.fft.fft(ca_up.astype(np.complex64)))
        
    doppler_bins = np.arange(-5000, 5001, 250)
    t = np.arange(n_1ms, dtype=np.float64) / fs
    
    # Vectorized carrier wipeoff generation
    # shape: (len(doppler_bins), n_1ms)
    wipeoffs = np.exp(-2j * np.pi * doppler_bins[:, np.newaxis] * t).astype(np.complex64)
    
    results = []
    
    for prn in range(1, 33):
        ca_fft = ca_ffts[prn]
        # We will sum the power of correlation across num_epochs
        corr_power_sum = np.zeros((len(doppler_bins), n_1ms), dtype=np.float32)
        
        for ep in range(num_epochs):
            start_idx = ep * n_1ms
            if start_idx + n_1ms > len(samples):
                break
            seg = samples[start_idx : start_idx + n_1ms]
            
            # Wipeoff: (len(doppler_bins), n_1ms)
            bb = seg * wipeoffs
            
            # FFT along axis 1 (time dimension)
            bb_fft = np.fft.fft(bb, axis=1)
            
            # Correlation in freq domain
            corr_fft = bb_fft * ca_fft[np.newaxis, :]
            
            # IFFT back to time domain
            corr = np.fft.ifft(corr_fft, axis=1)
            
            corr_power_sum += np.abs(corr).astype(np.float32) ** 2
            
        # Find peak
        peak_idx = np.unravel_index(np.argmax(corr_power_sum), corr_power_sum.shape)
        peak_val = corr_power_sum[peak_idx]
        mean_val = corr_power_sum.mean()
        snr = peak_val / mean_val if mean_val > 0 else 0.0
        
        results.append({
            'prn': prn,
            'snr': snr,
            'doppler': doppler_bins[peak_idx[0]],
            'code_phase': peak_idx[1]
        })
        
    return results

def main():
    print("Testing combinations of Sample Rate and IQ Sign...")
    configs = [
        ("4.000 MHz, I + jQ", 4.000e6, 1),
        ("4.000 MHz, I - jQ (PocketSDR)", 4.000e6, -1),
        ("4.092 MHz, I + jQ", 4.092e6, 1),
        ("4.092 MHz, I - jQ (PocketSDR)", 4.092e6, -1),
    ]
    
    for label, fs, iq_sign in configs:
        t0 = time.time()
        results = run_search(fs, iq_sign, num_epochs=10)
        t_el = time.time() - t0
        
        snrs = [r['snr'] for r in results]
        max_snr = max(snrs)
        best_r = results[np.argmax(snrs)]
        mean_snr = np.mean(snrs)
        
        print(f"\nConfiguration: {label}")
        print(f"  Time taken: {t_el:.2f}s")
        print(f"  Max SNR: {max_snr:.2f}x (PRN {best_r['prn']}, Doppler {best_r['doppler']} Hz, Code Phase {best_r['code_phase']})")
        print(f"  Mean SNR: {mean_snr:.2f}x")
        
        # Print all PRNs that exceed mean + 3 * std
        std_snr = np.std(snrs)
        threshold = mean_snr + 3.0 * std_snr
        strong = [r for r in results if r['snr'] > threshold and r['snr'] > 6.0]
        if strong:
            print("  Strong signals detected:")
            for r in strong:
                print(f"    PRN {r['prn']:2d}: SNR={r['snr']:.2f}x, Doppler={r['doppler']:+5d} Hz, phase={r['code_phase']}")
        else:
            print("  No strong signals detected (above threshold).")

if __name__ == '__main__':
    main()
