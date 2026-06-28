# Cuisine Classification with Machine Learning

This repository contains a supervised machine learning project focused on binary cuisine classification.

The goal is to predict whether a recipe belongs to American or Italian cuisine using numerical ingredient features.

The workflow includes data cleaning, feature engineering, stratified cross-validation, model selection, and final prediction generation.

Engineered features include ingredient presence indicators, transformations, proportions, recipe-level summaries, and ingredient-group variables.

Several models were evaluated, including ExtraTrees classifiers with different random seeds and a scaled RBF Support Vector Classifier.

The final model uses equal-weight probability averaging across multiple ExtraTrees models and an RBF SVC.

The decision threshold was selected using out-of-fold predictions to minimize the validation misclassification error.

The selected ensemble achieved a cross-validation accuracy of approximately 93%.
