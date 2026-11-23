# Réponses aux hypothèses (profil full, 416 instances, budget 2,400,000 unités de travail par exécution, 5 graines)

## Comparaison globale du portefeuille
Friedman chi2 = 809.34, p = <0.001. Meilleur algorithme unique (SBS) : **SISR-PR**.
- ALNS-FR: écart moyen 18.37 %, bon sur 6.0 % des instances, rang moyen 4.38
- ALNS-PR: écart moyen 2.26 %, bon sur 27.6 % des instances, rang moyen 2.47
- SISR-FR: écart moyen 16.94 %, bon sur 9.9 % des instances, rang moyen 3.58
- SISR-PR: écart moyen 1.22 %, bon sur 50.5 % des instances, rang moyen 1.49
- ILS-PR: écart moyen 2.95 %, bon sur 14.9 % des instances, rang moyen 3.08

## H1 - Représentativité du benchmark de Schneider et al. (2014)
- Couverture de la grille de l'espace (cellules occupées) : Schneider = 11.9 %, sous-échantillons aléatoires de même taille = 16.2 % (IC95 14.0-18.2 %), p = <0.001.
- Aire de l'enveloppe convexe : Schneider = 13.6 % de la frontière, aléatoire = 27.5 %, p = 0.002.
- Part des instances générées situées dans l'enveloppe de Schneider : 19.0 %.
- Test de l'énergie (distribution multivariée des caractéristiques) : p = 0.002.
**Verdict H1 : supported.**

## H2 - Pouvoir explicatif des caractéristiques énergétiques
- gap ALNS-FR: R2 classiques = 0.230, classiques+énergie = 0.617, gain = +0.387, p(Holm) = <0.001
- gap ALNS-PR: R2 classiques = 0.621, classiques+énergie = 0.613, gain = -0.008, p(Holm) = 0.824
- gap SISR-FR: R2 classiques = 0.270, classiques+énergie = 0.640, gain = +0.370, p(Holm) = <0.001
- gap SISR-PR: R2 classiques = 0.352, classiques+énergie = 0.369, gain = +0.017, p(Holm) = 0.588
- gap ILS-PR: R2 classiques = 0.486, classiques+énergie = 0.489, gain = +0.003, p(Holm) = 0.759
- PR gain: R2 classiques = 0.272, classiques+énergie = 0.640, gain = +0.368, p(Holm) = <0.001
- Part de l'importance (forêt aléatoire) portée par les caractéristiques énergétiques : 48.2 %
- Caractéristiques les plus importantes : time_energy_coupling, autonomy_depot, service_ratio, temporal_compat, depot_eccentricity, demand_ratio, single_trip_slack, energy_linked_pairs
**Verdict H2 : supported** (3/6 cibles avec un gain significatif).

## H3 - Où la recharge partielle apporte-t-elle un gain ?
- Paire principale SISR-FR / SISR-PR ; instances avec gain négatif (bruit de recherche) : 9.6 %.
- Robustesse (paire ALNS-FR / ALNS-PR) : gain médian 3.92 %, gains négatifs 13.0 %, Spearman entre les deux mesures = 0.94.
- Gain de la recharge partielle (SISR-FR vs SISR-PR, même code) : médiane 3.60 %, moyenne 15.47 % ; test de Wilcoxon (coût FR > coût PR) p = <0.001.
- Instances avec un gain > 1.0 % : 72.4 %.
- Région pré-enregistrée R* (couplage temps-énergie >= médiane ET fenêtres <= médiane, 141 instances) : gain médian 5.96 % contre 2.39 % ailleurs ; Mann-Whitney p = <0.001, A12 = 0.74 (large).
- Hors de R*, 27.3 % des instances ont un gain < 0.5 %.
- Spearman(gain, couplage) = 0.61 ; Spearman(gain, largeur des fenêtres) = -0.22.
- Règle exploratoire (arbre de profondeur 2) :
```
|--- time_energy_coupling <= 0.24
|   |--- time_energy_coupling <= 0.13
|   |   |--- class: False
|   |--- time_energy_coupling >  0.13
|   |   |--- class: False
|--- time_energy_coupling >  0.24
|   |--- autonomy_depot <= 1.00
|   |   |--- class: True
|   |--- autonomy_depot >  1.00
|   |   |--- class: False

```
**Verdict H3 : partially supported.**

## H3' - Hypothèse révisée après le pilote (CONFIRMATOIRE, instances nouvelles)
- Région R** : autonomy_depot <= 1.02 ET time_energy_coupling >= 0.16 ; 258 instances sur 360.
- Gain médian dans R** : 5.38 % contre 0.45 % ailleurs ; gain > 1.0 % sur 89.5 % des instances de R** contre 31.4 % ailleurs.
- Mann-Whitney (R** > ailleurs) p = <0.001, A12 = 0.89 (large) ; règle : p < 0.05 et A12 >= 0.64.
**Verdict H3' : supported.**

## H4 - Sélection d'algorithme
- SBS = SISR-PR (écart moyen 1.22 %), VBS (oracle) = 1.07 %.
- Sélecteur sans fuite (forêts aléatoires, validation croisée) : 1.27 %, Wilcoxon (sélecteur < SBS) p = 0.991, écart SBS-VBS comblé : -38.0 %.
- Sélecteur ISA (SVM dans l'espace 2D, PYTHIA) : 1.29 %, p = 0.989, écart comblé : -49.5 %. Précision moyenne des SVM : 76.7 %.
**Verdict H4 : not supported.**

## Analyses de robustesse
- ALNS-FR sans solution faisable (au moins une graine) sur 11.8 % des instances (49/416).
- SISR-FR sans solution faisable (au moins une graine) sur 12.0 % des instances (50/416).
- autonomy_depot médian : 0.46 quand FR est infaisable, 0.72 sinon.
- H2 sur les 366 instances où FR est faisable : gain de R2 significatif pour 3/6 cibles (gap ALNS-FR: +0.291, p=<0.001, gap ALNS-PR: -0.008, p=0.854, gap SISR-FR: +0.264, p=<0.001, gap SISR-PR: +0.014, p=0.770, gap ILS-PR: +0.002, p=0.854, PR gain: +0.289, p=<0.001).
- Seuil « bon » = 0.5 % : part bonne ALNS-FR 4.3 %, ALNS-PR 12.0 %, SISR-FR 4.8 %, SISR-PR 20.4 %, ILS-PR 7.9 % ; sélecteur 1.48 % vs SBS 1.22 % (p = 1.000).
- Seuil « bon » = 1.0 % : part bonne ALNS-FR 6.0 %, ALNS-PR 27.6 %, SISR-FR 9.9 %, SISR-PR 50.5 %, ILS-PR 14.9 % ; sélecteur 1.27 % vs SBS 1.22 % (p = 0.991).
- Seuil « bon » = 2.0 % : part bonne ALNS-FR 13.7 %, ALNS-PR 52.6 %, SISR-FR 24.5 %, SISR-PR 82.9 %, ILS-PR 37.3 % ; sélecteur 1.29 % vs SBS 1.22 % (p = 0.994).

## Rappel des seuils
Bon = écart <= 1.0 % ; alpha = 0.05 ; gain PR matériel > 1.0 % ; gain quasi nul < 0.5 %.