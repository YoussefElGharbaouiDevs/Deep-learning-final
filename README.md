# Conception, Implémentation et Analyse Comparative de Modèles de Deep Learning

Ce projet est réalisé dans le cadre du module **Deep Learning (Année Universitaire 2025–2026)** à l'**EMSI Casablanca**. Il comprend la conception théorique, l'implémentation sous `PyTorch`, l'étude expérimentale et la rédaction d'un rapport académique complet comparant les architectures pour trois natures de données : tabulaires, images et séquences.

---

## 🎯 Objectifs du Projet

L'objectif principal est de concevoir et comparer des architectures adaptées à la structure spécifique des données :
1. **Données Tabulaires (Partie I)** : Classification à l'aide d'un Perceptron Multicouche (MLP) et analyse de l'effet des stratégies d'initialisation des poids.
2. **Données d'Images (Partie II)** : Classification à l'aide d'un Réseau de Neurones Convolutionnels (CNN) basé sur LeNet-5, avec calculs manuels des dimensions, implémentation d'opérations personnalisées, et étude comparative de l'impact des hyperparamètres structuraux (stride, padding, pooling, convolution 1x1).
3. **Données Textuelles / Séquences (Partie III)** : Traduction automatique (Anglais ➔ Français) avec un modèle Encodeur-Décodeur Seq2Seq comparant les cellules récurrentes (RNN, LSTM, GRU) et démontrant l'effet du *gradient clipping* sur la stabilité de l'entraînement.

---

## 📂 Structure du Projet

```directory
├── data/                       # Dossier des jeux de données (téléchargés automatiquement)
├── models/                     # Checkpoints des meilleurs modèles sauvegardés (.pth)
├── results/                    # Courbes d'entraînement, matrices de confusion et logs
├── report/                     # Rapports scientifiques générés sous format Word (.docx)
├── notebooks/                  # Notebooks Jupyter pour l'expérimentation interactive
├── src/                        # Code source du projet
│   ├── mlp/                    # Implémentation, entraînement et expériences du MLP
│   │   ├── data.py
│   │   ├── models.py
│   │   ├── train.py
│   │   └── experiments.py
│   ├── cnn/                    # Implémentation, calculs et expériences du CNN
│   │   ├── data.py
│   │   ├── models.py
│   │   ├── train.py
│   │   └── experiments.py
│   ├── rnn/                    # Modèles récurrents Seq2Seq et expériences de traduction
│   │   ├── data.py
│   │   ├── models.py
│   │   ├── train.py
│   │   ├── decoding.py
│   │   └── experiments.py
│   └── utils/                  # Outils transversaux (métriques, logger, générateur de rapport)
│       ├── metrics.py
│       ├── logger.py
│       └── generate_report.py
├── main.py                     # Script principal exécutable
├── requirements.txt            # Dépendances logicielles du projet
├── .gitignore                  # Fichiers et dossiers à ignorer par Git
└── README.md                   # Ce fichier de documentation
```

---

## 📊 Résumé des Expériences

### Partie I : MLP (Perceptron Multicouche)
* **Dataset** : Classification sur le jeu de données clinique *Wisconsin Breast Cancer*.
* **Comparaison** :
  * Deux types de structures : `nn.Sequential` vs Classe personnalisée hébergeant `nn.Module`.
  * Trois stratégies d'initialisation : Gaussienne (Normale), Constante (Zero) et Xavier Glorot.
  * Analyse des matrices de confusion et des métriques de classification (Accuracy, Precision, Recall, F1).
* **Constats** : L'initialisation Xavier permet une convergence rapide et stable, tandis que l'initialisation constante empêche la brisure de symétrie (performances équivalentes à un choix aléatoire).

### Partie II : CNN (Vision par Ordinateur)
* **Dataset** : Classification d'images manuscrites *MNIST*.
* **Comparaison** :
  * Implémentations manuelles en PyTorch pur (corrélation croisée 2D, Max-pooling, Average-pooling) comparées aux couches natives PyTorch (validation avec erreur absolue $< 10^{-6}$).
  * Impact structural : variation du *padding* (same vs valid), du *stride* (1 vs 2), du type de *pooling*, du nombre de filtres et de l'intégration d'une convolution 1x1.
  * Visualisation des cartes d'activation (feature maps) des couches de convolution 1 et 2.
  * Comparaison quantitative des performances globales entre un MLP et un CNN.

### Partie III : Modèles Séquentiels Seq2Seq
* **Dataset** : Traduction automatique Anglais-Français sur un sous-ensemble du corpus *Tatoeba*.
* **Comparaison** :
  * Modèle Seq2Seq avec cellule récurrente interchangeable : Vanilla RNN vs LSTM vs GRU.
  * Évaluation qualitative des prédictions à l'aide des décodages Glouton (*Greedy*) et par Faisceau (*Beam Search*).
  * Calcul automatique des scores BLEU et de la perplexité de test.
  * Étude du Gradient Clipping : Entraînement comparatif avec et sans clipping (max=1.0) mettant en évidence la stabilité des normes de gradient.

---

## ⚙️ Installation et Prérequis

### 1. Cloner le dépôt et naviguer vers le projet
```bash
git clone <url_du_depot>
cd "Deep Learning"
```

### 2. Installer les dépendances
Il est recommandé d'utiliser un environnement virtuel :
```bash
# Création de l'environnement virtuel
python -m venv .venv

# Activation (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activation (Linux / MacOS)
source .venv/bin/activate

# Installation des paquets requis
pip install -r requirements.txt
```

---

## 🚀 Exécution des Expériences

Le script `main.py` sert de point d'entrée central pour lancer les entraînements et générer les graphiques de résultats.

```bash
# Pour exécuter l'ensemble des expériences (MLP + CNN + RNN)
python main.py --run all

# Pour exécuter uniquement la Partie I (MLP sur Breast Cancer)
python main.py --run mlp

# Pour exécuter uniquement la Partie II (CNN sur MNIST)
python main.py --run cnn

# Pour exécuter uniquement la Partie III (RNN/Seq2Seq sur Tatoeba)
python main.py --run rnn
```

Les graphiques, logs et modèles sauvegardés seront exportés respectivement dans les répertoires `/results/` et `/models/`.

---

## 📝 Génération du Rapport Scientifique

Un rapport académique au format Microsoft Word (`.docx`), rédigé en français et structuré selon les exigences d'un article scientifique, peut être automatiquement assemblé à partir des derniers résultats et des courbes générées.

Pour compiler ou regénérer le document :
```bash
python src/utils/generate_report.py
```
Le fichier final est disponible sous :  
`report/Rapport_Scientifique_Deep_Learning.docx` (ou `report/Rapport_Scientifique_Deep_Learning_v2.docx` si le fichier original est actuellement ouvert sous Word).

---

## 🛠️ Stack Technique
* **Framework principal** : PyTorch (CPU / GPU-CUDA support)
* **Calcul & Manipulation** : Numpy, Pandas, Scikit-learn
* **Visualisation** : Matplotlib, Seaborn
* **Génération de Document** : python-docx
