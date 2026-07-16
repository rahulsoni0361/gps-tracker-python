import numpy as np

path = r'..\client_data\L1_20211202_084700_4MHz_IQ.bin'
raw = np.fromfile(path, dtype=np.int8)
print(f'Total bytes: {len(raw):,}')
print(f'First 20 values: {raw[:20].tolist()}')
print(f'Unique values: {sorted(np.unique(raw).tolist())}')
print(f'Value counts:')
vals, counts = np.unique(raw, return_counts=True)
for v,c in zip(vals,counts):
    print(f'  {v:4d}: {c:8d}  ({100*c/len(raw):.1f}%)')
print(f'Mean: {raw.mean():.3f}  Std: {raw.std():.3f}')

# Check if it might be 2-bit packed (values only -3,-1,+1,+3)
print()
print('If 2-bit sign-mag: expect only {-3,-1,+1,+3}')
print('If int8 IQ: expect gaussian ~N(0,30) range')
