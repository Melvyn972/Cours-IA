## Classification de véhicules

Interface web pour un modèle PyTorch exporté en ONNX et servi dans le navigateur via onnxruntime-web.

### Démarrage rapide
- Lancer un serveur statique dans ce dossier (ex. `python -m http.server 8000`).
- Vérifier que `vehicle_classifier.onnx` et le dossier `Images/` sont à la racine.
- Ouvrir `http://localhost:8000` puis déposer une image pour obtenir la prédiction.

### Entraînement (notebook `temp.ipynb`)
- Jeu de données : `aryadytm/vehicle-classification-512x512` (HuggingFace).
- Prétraitement : redimensionnement 224x224, normalisation ImageNet, augmentations légères.
- Modèle : transfert learning AlexNet (couche finale remplacée) ou `SmallCNN` custom avec Dropout.
- Suivi : TensorBoard (`tensorboard --logdir=runs --port 6006`), export ONNX avec métadonnées de classes.

#### Résultats d'entraînement

**Comparaison avec et sans transfert learning :**

![Sans Transfert](Images/Sans%20Transfert.png)

![Avec Tranfert](Images/Avec%20Tranfert.png)

**Temps d'entraînement :**
- Sans transfert : 98 minutes
- Avec transfert : 12 minutes

**Suivi TensorBoard :**

![TensorBoard](Images/TensorBoard.png)

**Matrice de confusion :**

![Matrice de confusion](Images/Matrice%20de%20confusion.png)

### Déploiement GitHub Pages
- Pousser `index.html`, `vehicle_classifier.onnx` et `Images/` sur `main` ou `gh-pages`.
- Activer Pages dans Settings → Pages, source sur la branche choisie, dossier racine `/`.
- Tester l’URL publique en chargeant une image locale pour valider l’inférence.

