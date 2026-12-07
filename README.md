# Forensic Fingerprint Workbench

A Streamlit research demo for ranking 2D fingerprint candidates. No training, learned weights, external inference service, or network database is required. **Do not use the scores to make forensic, legal, or identity decisions.**

## Run locally

Use Python 3.12 or 3.13. From this directory:

```shell
python -m venv .venv
# macOS / Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit. Choose **Identify → Bundled demo** to test a full, cropped or simulated damaged image immediately. Alternatively upload a PNG, JPEG, BMP, TIFF or WebP, or select **Mobile / webcam** and permit camera access. Remote camera capture generally requires HTTPS. Photograph a flat impression with diffuse lighting, not the surface of a live finger. Crop background clutter and use polarity inversion if ridges are lighter than the background. Physically testing a mobile device is separate from the automated tests.

## Admin and SQLite

Run `python make_password.py`, then paste the printed assignment into `.streamlit/secrets.toml` (create it if missing). Restart the local server and sign in from **Admin**. There is no default password. Secrets can also be injected through environment variables. Sessions expire after 30 minutes on the next interaction. The retry delay is per session, not a distributed rate limit.

Add a person or alias, record ID, finger designation, optional notes, and an enrollment image. Update metadata without replacing the template, or upload a new image to replace it. Delete requires confirmation. Demo entries are read-only. Public users can only search synthetic entries; signed-in admins can also search private entries. One row represents one fingerprint enrollment; use separate record IDs for multiple fingers or impressions.

SQLite defaults to `forensic-fingerprint-workbench/registry.sqlite3` under the OS temporary directory. For persistent local storage (or to reuse a database from the prior version), explicitly set `FP_DB_PATH = "instance/registry.sqlite3"` in local secrets. The app stores metadata and minutiae templates, not raw enrolled images or probe images in SQLite. Templates are sensitive biometric data and are **not** encrypted by the app. SQLite deletion is a logical removal, not a guaranteed secure erase. Use only synthetic data on a public deployment; do not commit the database, credentials or private biometrics. Use private infrastructure with appropriate access controls, retention rules, backups, audit logs and abuse protections for any authorized sensitive use.

## Free Streamlit Community Cloud

1. Copy this project directory's contents, including the hidden `.streamlit` folder, to the root of a GitHub repository. Before pushing the supplied dataset, check your redistribution rights. If you cannot publish it, omit both dataset files and configure `FP_ENABLE_DEMO = "false"` before running the app. This also hides demo rows in an already seeded registry.
2. In Streamlit Community Cloud create an app from that repository, select `app.py` and use Python 3.12 or 3.13. The headless OpenCV dependency does not require GUI packages.
3. In app settings, paste the scrypt verifier under **Secrets** to enable admin access. Do not put the plaintext password in secrets or source code.
4. Open the HTTPS app and test a demo search. Treat Cloud's local SQLite file as disposable: records can disappear after redeploy or a runtime reset. Synthetic records are recreated on an empty filesystem from `data/demo_seed.npz`. This compact seed contains the same 10 base images and is sufficient for deployment; the original ZIP is needed only to run the archive-variant benchmark. Commit the seed as a normal Git file (not a Git LFS pointer), or disable demo mode. If startup fails, check the app logs for the exact exception. Remove any old `FP_DB_PATH` Cloud secret unless it points to a writable file. Use a host with durable storage if persistence matters. The ZIP is deployable source; no Cloud deployment has been performed.

## Dataset and paper-inspired method

The supplied archive contains a processed `dataset_FVC2000_DB4_B` directory. Its base array has 10 grayscale images of 160 × 160 pixels labeled 0–9; its `train` array has 80 variants per label. The base images seed the demo templates. The variant split is used only for evaluation, never for fitting or selecting matcher weights. The UI uses synthetic identities, not real names. These files are the supplied derivative, not a claim that this is the official unprocessed FVC2000 distribution.

Design reference: *Test-Time Image Reconstruction for Cross-Device OCT Fingerprint Extraction*. The project borrows the broad idea of adapting reconstruction to the incoming image at test time instead of assuming fixed contrast or ridge spacing. It is an independent classical 2D adaptation, not an implementation of the paper's OCT pipeline or a replication of its results. It does not process OCT volumes, infer missing ridges, or establish cross-device equivalence.

- OpenCV applies local contrast enhancement and estimates ridge orientation and coherence using image gradients. A multiscale Gabor bank selects ridge spacing from the current image and reconstructs visible ridge contrast. Pixels with weak ridge evidence are masked.
- Skeletonization and crossing numbers locate ridge endings and bifurcations. Boundary suppression and point spacing reduce some false minutiae.
- Minutiae vote for rotation, translation and scale hypotheses; one-to-one spatial and angular agreement scores each hypothesis. Scoring uses the smaller usable template size rather than requiring the entire reference to overlap. Very small fragments and heavily degraded prints are often inconclusive.
- Candidate flags require a heuristic similarity of at least 45, at least 10 paired minutiae, and a 9-point lead over the runner-up. These cutoffs are not calibrated and the score is not a probability. Matching scans every record; the system is intended for a small registry.

## Tests and measured limitations

```shell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python evaluate.py
```

Six automated tests cover archive integration, extraction, matching, geometric transforms, SQLite CRUD and access separation, and Streamlit demo search plus admin login/logout. The included benchmark output records 10/10 top-ranked for same-image full, partial and simulated damaged probes. For one supplied archive variant per subject (zero-based variant 15), only 4/10 ranked first and only one produced a correct review flag. These are small, related-image smoke checks, not independent accuracy estimates. No detached-device or latent-print validation was performed. For operational research, use independently captured genuine/impostor probes, include absent-from-gallery subjects and report error rates across devices and quality groups.
