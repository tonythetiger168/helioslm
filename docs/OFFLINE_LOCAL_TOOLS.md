# Offline local artifact checks

These standard-library tools do not install packages, download weights, load model code, or call services.

```powershell
python examples/local_doctor.py --json
python examples/local_doctor.py --json --checkpoint C:/models/model.pt --checkpoint-sha256 "REPLACE_WITH_TRUSTED_64_HEX_SHA256"
python examples/local_manifest.py C:/models C:/models/manifest.json --require-file model.pt --require-file tokenizer.json
```

Replace paths and the SHA placeholder with trusted values. Run the doctor using the same Python environment as inference. Do not pass `-S`: it hides installed package metadata and can incorrectly report PyTorch as missing. The doctor never imports PyTorch. Exit 0 only means prerequisites were found; `ready` and `model_load_verified` remain false. Exit 1 means missing or invalid prerequisites; invalid arguments exit 2.

Manifest schema: `schema_version` is 1 and `files` is a nonempty list of objects containing a relative `path`, nonnegative integer `bytes`, and 64-hex `sha256`. Supply expected sizes and digests from a trusted source. Repeat `--require-file` for every required artifact, matching exact case. Missing required entries fail verification even when all listed files match. Per-file failures are preserved.

Manifest success checks listed bytes and caller-specified requirements only. It does not authenticate the manifest, discover omitted requirements, verify model/tokenizer compatibility, provide an atomic snapshot, or certify inference quality/hardware capacity. Portable paths reject traversal, Windows device names, trailing spaces/dots and invalid characters. This is a development tool, not a trained model release.

Validation: `python -B -m unittest helioslm_v5.tests.test_local_doctor helioslm_v5.tests.test_local_manifest`.
