Data format: NumPy compressed .npz archives.
raw_fields.npz: coarse (100,16,16), fine (100,32,32).
prepared_fields.npz: K (7,7), psi_f (100,32,32), sublattices (100,4,16,16), train (80,4,16,16), validation (10,4,16,16), test (10,4,16,16).
generated_fields.npz: generated (100,32,32), coarse (100,16,16).
Sector order: 00, 01, 10, 11.
Use numpy.load(filename) and inspect archive.files.
observable_comparison.csv contains the recorded notebook output, not independently rerun statistics.
