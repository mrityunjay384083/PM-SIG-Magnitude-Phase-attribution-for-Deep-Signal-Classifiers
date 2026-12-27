# Set BONN_DIR and ECG5000_DIR before running (see README).
python eval3.py bonn 0 20 rand
python eval3.py ECG5000 0 20 rand datarand
python eval3.py GunPoint 0 20 rand datarand
python eval3.py ECG5000 1 20 rand
python eval3.py GunPoint 1 20 rand
python eval3.py ECG5000 2 20 rand
python eval3.py GunPoint 2 20 rand
for s in 0 1 2; do python eval3.py synthP $s 20; python eval3.py synthM $s 20; done
