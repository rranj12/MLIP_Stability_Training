# data/

Not tracked in git. On Modal this folder is the `data/` directory of the `mlipstab` volume.

## Final study: original MD17 with the splits of Fu et al.

`cloud/modal/fane_train.py` unpacks the authors' archive (Zenodo record 7196767, md5-checked) before training:

```
data/forces_not_enough/md17/
    <molecule>/10k/{train,val,test}/   9,500 / 500 / 10,000 frames, LMDB + nequip_npz.npz
    <molecule>/10k/tune/               1,000 tuning frames used by no other split (scripts/sweep_lambda.py prepare-tune)
    md17_<molecule>.npz                full original MD17 trajectory: bond reference for the 300 ps test, source of the tuning frames
```

## Earlier pipeline: rMD17 and MD22

`scripts/prepare_rmd17.py` and `scripts/prepare_md22.py` write the layout used for the milestone and by the
MD22 configs:

```
data/raw/rmd17/                  rmd17_<mol>.npz + official split CSVs (md5-checked)
data/processed/md17/<mol>/
    1k/{train,val,test}/         950 / 50 / 1,000 frames (official split 1), LMDB + nequip_npz.npz
    n100/, n250/                 nested low-data training subsets (val/test link to 1k)
    10k/                         StABlE's reference-h(r) split (symlink to 1k by default)
data/processed/contiguous-md17/  only so StABlE's logged VACF runs; not meaningful on rMD17
data/raw/md22/                   md22_<molecule>.npz from quantum-machine.org (not checksummed)
data/processed/md22/<mol>/1k/{train,val,test}/   950 / 50 / 1,000 random frames, same file formats
```

The on-disk name stays `md17` because StABlE's code branches on it; the labels are rMD17.
