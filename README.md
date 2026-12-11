# EFM — Inspection autonome en zone poussiéreuse par apprentissage par renforcement

Un agent Q-learning apprend à inspecter les points d'intérêt d'une grille 2D
(carrière, cimenterie, chantier) malgré une observation brouillée par la poussière.
Il est comparé à deux baselines : aléatoire et glouton.

## Installation (Windows)

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si l'activation est bloquée dans PowerShell :
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (une seule fois), ou utiliser cmd.

## Structure

```
efm-rl-inspection/
├── config.yaml
├── env/        # inspection_env.py, dust.py, render.py
├── agents/     # baselines.py, qlearning.py, train.py
├── tests/
├── models/
├── results/
├── evaluate.py
├── requirements.txt
└── README.md
```

## Avancement

- [x] 1. Cadrage (config.yaml)
- [x] 2. Environnement sans poussière (`env/inspection_env.py`, tests : `python -m pytest`)
- [ ] 3. Poussière
- [ ] 4. Baselines
- [ ] 5. Entraînement Q-learning
- [ ] 6. Évaluation
- [ ] 7. Rapport et présentation
