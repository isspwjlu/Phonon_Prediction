# Pushing M3GNet_Phonon to GitHub

## Option 1: Create on GitHub web, then push

1. Go to https://github.com/new
2. Repository name: `M3GNet_Phonon`
3. Description: "Phonon property calculations using MatGL M3GNet universal ML interatomic potential"
4. Choose **Public** (or Private)
5. **DO NOT** initialize with README, .gitignore, or license
6. Click "Create repository"

Then run from the project root:

```bash
cd f:/vs_projects/GraphPhonon/M3GNet_Phonon
git remote add origin https://github.com/<your-username>/M3GNet_Phonon.git
git branch -M main
git push -u origin main
```

## Option 2: Using GitHub CLI

```bash
gh repo create M3GNet_Phonon --public --description "Phonon property calculations using MatGL M3GNet universal ML interatomic potential" --source=. --remote=origin --push
```

## What gets pushed

- All source code (10 Python modules)
- Test suite (36 unit tests + 8 integration tests)
- Configuration files (pyproject.toml, default.yaml)
- Example structures (Si.cif, NaCl.cif)
- Documentation (README.md, MANUAL.md)
- Model files in `models/` (1.2 MB - small enough for git)

## Note on HuggingFace model

The M3GNet model files in `models/` are downloaded from:
- `https://hf-mirror.com/materialyze/M3GNet-PES-MatPES-PBE-2025.2`

Users can also re-download via:
```bash
export HF_ENDPOINT=https://hf-mirror.com
python -c "import matgl; m = matgl.load_model('M3GNet-PES-MatPES-PBE-2025.2')"
```

## After pushing

1. Add topics on GitHub: `phonon`, `m3gnet`, `matgl`, `machine-learning`, `materials-science`, `first-principles`
2. Update repository description
3. Add a website link (if applicable)
4. Create a release: `git tag v0.1.0 && git push --tags`
