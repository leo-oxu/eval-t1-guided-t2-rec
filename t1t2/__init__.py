"""Shared code for the T1-assisted T2 reconstruction project.

The notebooks in ``notebooks/`` only call functions from here, so every
experiment uses the same forward model, masks, alignment, metrics and models.
Modules (import them as ``from t1t2 import evaluate``; nothing is imported eagerly,
so a CPU notebook does not load PyTorch):

========================  =====================================================  ==============
module                    what it does                                           used by
========================  =====================================================  ==============
``paths``                 Drive / local folders, ``smoke/`` trial outputs        all notebooks
``m4raw``                 M4Raw download (Zenodo), file index, raw loading        01, 02
``fft``                   centred orthonormal 2D FFT, RSS                         everywhere
``masks``                 1D undersampling masks along phase encoding             02, ``evaluate``
``coils``                 ESPIRiT coil maps, SENSE combination                    02
``align``                 T1 -> T2 sub-pixel translation                          01, 02
``preprocess``            raw files -> one processed file per subject             01, 02
``add_t2_sense``          one-off migration of pre-0.2 processed files            (by hand)
``evaluate``              the evaluation protocol: input, reference, masks,       03, MoDL, 04
                          normalisation, scoring
``metrics``               SSIM / PSNR / NRMSE inside the head mask                everywhere
``recon``                 forward model ``A = M F S``, zero-filled, FISTA-TV      03, MoDL
``checks``                diagnostics (scale, phase stability, convergence)       03, 03b
``modl``                  MoDL with or without T1: data, model, training          T2_only, T1_assisted
``experiments``           evaluation of the frozen models (E1-E5), figures        04
``report``                report images and the report bundle                     04
========================  =====================================================  ==============

Arrays follow ``[slice, coil, FE, PE]`` (frequency encode, phase encode); images are 256 x 256.
"""

__version__ = "0.2.0"
