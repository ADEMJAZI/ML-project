# Classification du cancer du sein avec un ANN et optimisation Taguchi L9

Projet du cours Advanced Machine Learning (Sujet n°1), classe 4SSA6.

**Équipe :** Adem Jazi, Mariem Madeni, Arij Sellami, Chedli Gharieni, Oussama Ajmi, Ramez Hafsi

## Objectif

Classer les tumeurs en bénignes (0) ou malignes (1) avec un réseau de neurones (`MLPClassifier`), puis optimiser ses hyperparamètres avec un plan Taguchi L9.

## Contenu

- `notebookf692994bba__2_.ipynb` : code source complet (exploration, prétraitement, modèle de base, Taguchi L9, modèle final, comparaison).
- `README.md` : ce fichier.

## Jeu de données

Breast Cancer Wisconsin (Diagnostic), WDBC : 569 observations, 30 variables.

- Source : https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- DOI : https://doi.org/10.24432/C5DW2B
- Fichier utilisé : `wdbc.data`

## Installation

Prérequis : Python 3 (projet exécuté sur Kaggle avec Python 3.13).

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## Exécution

### En local

1. Télécharger le jeu de données depuis le lien UCI et extraire `wdbc.data` dans le même dossier que le notebook.
2. Dans la section 2.1 du notebook, remplacer le chemin Kaggle par :
   ```python
   file_path = "wdbc.data"
   ```
3. Lancer Jupyter :
   ```bash
   jupyter notebook notebookf692994bba__2_.ipynb
   ```
4. Exécuter toutes les cellules dans l'ordre (**Run All**).

### Sur Kaggle

1. Importer le notebook.
2. Ajouter le dataset `ademjazi/breast-cancer-wisconsin-diagnostic-wdbc` (**Add Input**).
3. Cliquer sur **Run All**.

## Résultats (114 observations de test)

| Métrique | ANN de base | ANN Taguchi |
|---|---|---|
| Accuracy | 97,37 % | 98,25 % |
| Precision | 97,56 % | 100 % |
| Recall | 95,24 % | 95,24 % |
| F1-score | 96,39 % | 97,56 % |
| ROC-AUC | 99,87 % | 98,64 % |

Configuration retenue : 20 neurones, learning rate 0,1, alpha 0,01, activation `tanh`.

Les versions des bibliothèques ne sont pas figées : de légères différences de résultats sont possibles.

## Références

- Rahman, M. A. et al. (2021). *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer*. PeerJ Computer Science. https://doi.org/10.7717/peerj-cs.344
- Wolberg, W. et al. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- Documentation scikit-learn : https://scikit-learn.org/stable/
- Notebook Kaggle : https://www.kaggle.com/code/ademjazi/notebookf692994bba?scriptVersionId=391128780
- Application web : https://ml-project-68zhbaq8bw7ikwzruy9dju.streamlit.app/
