# Medical Multimodal Agent — suite 04 à 08

Projet académique ISIC 2017, prototype non clinique. Extraire le contenu de cette archive dans la racine **existante** `Medical_Multimodal_Agent` (ne pas créer de dossier imbriqué). Conserver les notebooks 01, 02, 03 et 03b et le dossier models. Si un `.gitignore` existe déjà, fusionner ses règles avec celles du fichier fourni.

## Installation (PowerShell VS Code)

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-suite.txt
python -c "import torch, torchvision, transformers, langgraph; print(torch.__version__, torchvision.__version__)"
```

Sur Windows, PyTorch et torchvision doivent avoir des versions compatibles. En cas d'erreur, suivre https://pytorch.org/get-started/locally/. Pour les notebooks 03b et OCR seulement, `python -m pip install ultralytics easyocr`. Les poids ImageNet et SmolVLM sont téléchargés au premier usage. Le VLM est local, mais le téléchargement initial nécessite Internet. Ne pas utiliser de données patients.

## Ordre et fichiers nécessaires

- 04 : réutilise `models/segmentation/unet_isic2017.pt` et son `config.json` (03). Décodage des JSON et superpixels natifs ; ResNet18 spatial + mesures OpenCV. Produit `models/features/resnet_features.pt` et `config.json`.
- 05 : classification deux cibles, produit `models/classification/resnet_classification.pt` et `config.json`.
- 06 : expérience VLM seul, indépendant des entraînements 04–05.
- 07 : agent LangGraph, mêmes VLM et outils spécialisés. Routes par mots-clés ; OCR optionnel ; YOLO-seg étudié séparément dans 03b (non utilisé par défaut).
- 08 : pilote comparatif validation, puis test final seulement après gel des choix. Par défaut 5 images validation, 20 images test si activé ; choisir la taille avant test. Les sept questions fermées mesurent une partie de la compréhension ; compléter par une analyse qualitative des descriptions et de l'OCR/YOLO si utilisés.

04–05 peuvent être entraînés en parallèle par les deux membres ; 06 peut commencer immédiatement. `QUICK=True` dans 04 et 05 permet un essai technique, et `TRAIN_MODEL=False` permet de recharger un checkpoint existant. Les résultats d'un mode rapide ne constituent pas les résultats finaux. Un nouvel entraînement écrase le fichier modèle du même notebook : faire des copies pour comparer les variantes. Ne pas réentraîner U-Net. Les trois manifestes sont ceux de 02. Ne pas modifier le test pour améliorer les modèles.

Pour lancer l'interface : `python -m streamlit run app.py` à la racine. Elle nécessite les poids des outils invoqués ; les erreurs sont affichées. L'utilisateur ne doit pas interpréter le résultat comme un diagnostic.

## Partage sur GitHub (dépôt privé)

1. Ouvrir https://github.com/new et créer un dépôt **privé**, par exemple `Medical_Multimodal_Agent`, sans README ni licence ni gitignore initial (dépôt vide). Le code local contient déjà ses fichiers. Dans VS Code, ouvrir le dossier racine. Vérifier `git --version` (installer Git for Windows si besoin).
2. Si aucun dépôt local n'existe, lancer `git init` ; si Git existe déjà, vérifier `git status` et `git remote -v` avant de changer quoi que ce soit. Installer/merger `.gitignore` **avant** de faire `git add`.

```powershell
git status --short
git add .
git diff --cached --stat
git status --short
git commit -m "Initial ISIC 2017 multimodal agent project"
git branch -M main
git remote add origin https://github.com/VOTRE_PSEUDO/Medical_Multimodal_Agent.git
git push -u origin main
```

Remplacer `VOTRE_PSEUDO` par le vrai pseudo. Si `origin` existe, ne pas refaire `remote add` : vérifier la destination. Si Git refuse le commit faute d'identité, configurer `git config user.name "Votre nom"` et `git config user.email "Votre adresse GitHub"`. S'authentifier via le navigateur si Git Credential Manager le demande.

Le dépôt doit contenir le code, les notebooks, configurations et métriques utiles, pas `.venv`, `data` ni les secrets. Le petit checkpoint U-Net est autorisé par le `.gitignore` fourni ; les poids 04–05 sont exclus (partage privé séparé ou Git LFS). Vérifier que le checkpoint U-Net et sa config ne contiennent rien de sensible avant de pousser. Les fichiers déjà suivis ne deviennent pas ignorés automatiquement ; si `data` ou `.venv` sont déjà suivis, ne pas pousser avant d'avoir corrigé l'index et éventuellement l'historique Git. Vérifier aussi les sorties des notebooks et le rapport avant partage.

3. GitHub : Settings > Collaborators (ou Collaborators and teams) > Add people > saisir le pseudo GitHub de Christie. Christie accepte l'invitation.
4. Christie clone dans un dossier de travail distinct (pas dans un dossier contenant déjà le dataset) :

```powershell
git clone https://github.com/VOTRE_PSEUDO/Medical_Multimodal_Agent.git
cd Medical_Multimodal_Agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-suite.txt
```

Chaque membre copie ses propres données ISIC autorisées dans `data/` (même arborescence et manifestes relatifs), ou exécute 02. Copier les poids 04/05 dans les dossiers `models/features` et `models/classification` après partage privé, avec leurs configs. Le dépôt seul ne suffit pas pour reproduire une inférence sans données et checkpoints.

## Workflow à deux

Rim : branche `feature-detection` ; Christie : `classification` ou `vlm-agent` (répartition proposée). Créer une branche avec `git switch -c feature-detection` et pousser avec `git push -u origin feature-detection`. Chacune commit ses fichiers, puis ouvrir une pull request vers `main`. Après fusion, récupérer les modifications avec `git switch main` puis `git pull`. Ne pas éditer simultanément le même notebook ni modifier les poids/config de l'autre. Les sorties de notebooks peuvent créer des conflits ; avant commit, supprimer les sorties inutiles ou enregistrer séparément les résultats importants.

## Références
- ISIC Task 2 : https://challenge.isic-archive.com/landing/2017/43/
- ISIC Task 3 : https://challenge.isic-archive.com/landing/2017/44/
- ResNet : https://arxiv.org/abs/1512.03385
- VLM : https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct
- LangGraph : https://docs.langchain.com/oss/python/langgraph/graph-api
- GitHub : https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository
