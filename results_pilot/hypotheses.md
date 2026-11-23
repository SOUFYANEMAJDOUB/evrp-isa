# Réponses aux hypothèses (profil pilot, 246 instances, 300 s par exécution, 3 graines)

## Comparaison globale du portefeuille
Friedman chi2 = 449.26, p = <0.001. Meilleur algorithme unique (SBS) : **SISR-PR**.
- ALNS-FR: écart moyen 22.64 %, bon sur 5.7 % des instances, rang moyen 4.33
- ALNS-PR: écart moyen 2.21 %, bon sur 28.0 % des instances, rang moyen 2.48
- SISR-FR: écart moyen 21.47 %, bon sur 13.4 % des instances, rang moyen 3.71
- SISR-PR: écart moyen 1.17 %, bon sur 51.6 % des instances, rang moyen 1.62
- ILS-PR: écart moyen 2.59 %, bon sur 24.4 % des instances, rang moyen 2.86

## H1 - Représentativité du benchmark de Schneider et al. (2014)
- Couverture de la grille de l'espace (cellules occupées) : Schneider = 13.7 %, sous-échantillons aléatoires de même taille = 17.9 % (IC95 15.6-20.3 %), p = <0.001.
- Aire de l'enveloppe convexe : Schneider = 20.3 % de la frontière, aléatoire = 24.9 %, p = 0.028.
- Part des instances générées situées dans l'enveloppe de Schneider : 52.0 %.
- Test de l'énergie (distribution multivariée des caractéristiques) : p = 0.002.
**Verdict H1 : supported.**

## H2 - Pouvoir explicatif des caractéristiques énergétiques
- gap ALNS-FR: R2 classiques = 0.194, classiques+énergie = 0.525, gain = +0.331, p(Holm) = 0.002
- gap ALNS-PR: R2 classiques = 0.521, classiques+énergie = 0.521, gain = +0.001, p(Holm) = 1.000
- gap SISR-FR: R2 classiques = 0.246, classiques+énergie = 0.551, gain = +0.305, p(Holm) = 0.003
- gap SISR-PR: R2 classiques = 0.269, classiques+énergie = 0.255, gain = -0.014, p(Holm) = 1.000
- gap ILS-PR: R2 classiques = 0.287, classiques+énergie = 0.294, gain = +0.008, p(Holm) = 1.000
- PR gain: R2 classiques = 0.256, classiques+énergie = 0.560, gain = +0.305, p(Holm) = 0.003
- Part de l'importance (forêt aléatoire) portée par les caractéristiques énergétiques : 44.7 %
- Caractéristiques les plus importantes : autonomy_depot, service_ratio, temporal_compat, single_trip_slack, time_energy_coupling, energy_linked_pairs, demand_ratio, nn_cv
**Verdict H2 : supported** (3/6 cibles avec un gain significatif).

## H3 - Où la recharge partielle apporte-t-elle un gain ?
- Paire principale SISR-FR / SISR-PR ; instances avec gain négatif (bruit de recherche) : 7.7 %.
- Robustesse (paire ALNS-FR / ALNS-PR) : gain médian 4.23 %, gains négatifs 12.6 %, Spearman entre les deux mesures = 0.93.
- Gain de la recharge partielle (SISR-FR vs SISR-PR, même code) : médiane 4.04 %, moyenne 20.07 % ; test de Wilcoxon (coût FR > coût PR) p = <0.001.
- Instances avec un gain > 1.0 % : 75.6 %.
- Région pré-enregistrée R* (couplage temps-énergie >= médiane ET fenêtres <= médiane, 93 instances) : gain médian 6.04 % contre 3.29 % ailleurs ; Mann-Whitney p = <0.001, A12 = 0.65 (medium).
- Hors de R*, 19.6 % des instances ont un gain < 0.5 %.
- Spearman(gain, couplage) = 0.47 ; Spearman(gain, largeur des fenêtres) = -0.10.
- Règle exploratoire (arbre de profondeur 2) :
```
|--- autonomy_depot <= 1.02
|   |--- time_energy_coupling <= 0.16
|   |   |--- class: False
|   |--- time_energy_coupling >  0.16
|   |   |--- class: True
|--- autonomy_depot >  1.02
|   |--- mst_recharge_bound <= 2.12
|   |   |--- class: False
|   |--- mst_recharge_bound >  2.12
|   |   |--- class: False

```
**Verdict H3 : partially supported.**

## H4 - Sélection d'algorithme
- SBS = SISR-PR (écart moyen 1.17 %), VBS (oracle) = 0.88 %.
- Sélecteur sans fuite (forêts aléatoires, validation croisée) : 1.33 %, Wilcoxon (sélecteur < SBS) p = 0.994, écart SBS-VBS comblé : -58.0 %.
- Sélecteur ISA (SVM dans l'espace 2D, PYTHIA) : 1.21 %, p = 0.999, écart comblé : -16.4 %. Précision moyenne des SVM : 74.8 %.
**Verdict H4 : not supported.**

## Rappel des seuils
Bon = écart <= 1.0 % ; alpha = 0.05 ; gain PR matériel > 1.0 % ; gain quasi nul < 0.5 %.