import json, numpy as np
with open('results/acquisition_results.json') as f:
    d=json.load(f)
snrs = sorted([r['snr'] for r in d['all_prns']], reverse=True)
print('Top 10 SNRs:', [round(s,2) for s in snrs[:10]])
print('Mean SNR:', round(float(np.mean(snrs)),2))
print('Max SNR:', round(max(snrs),2))
print('Std SNR:', round(float(np.std(snrs)),2))
print()
# Check if any PRN stands out more than 2 sigma above mean
mean_snr = float(np.mean(snrs))
std_snr = float(np.std(snrs))
print(f'Mean={mean_snr:.2f}  Std={std_snr:.2f}  Threshold at mean+2std={mean_snr+2*std_snr:.2f}')
strong = [r for r in d['all_prns'] if r['snr'] > mean_snr + 2*std_snr]
print(f'Satellites above mean+2std: {len(strong)}')
for r in strong:
    print(f"  PRN{r['prn']:2d}  SNR={r['snr']:.2f}  Doppler={r['doppler_hz']:+.0f}Hz  code={r['code_phase_chips']:.2f}")
