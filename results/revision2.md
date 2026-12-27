# Analyses de révision 2 (profil full)

## B1 - Issues de la comparaison FR/PR, séparées
- Benchmark: 56 instances ; FR prouvé infaisable 0 ; échec heuristique FR 0 ; PR infaisable 0 ; les deux faisables 56 ; gain médian 3.32 % [1.71, 4.03] (glouton), 2.40 % [1.33, 3.54] (décodage cohérent).
- Generated: 300 instances ; FR prouvé infaisable 21 ; échec heuristique FR 9 ; PR infaisable 0 ; les deux faisables 270 ; gain médian 3.42 % [2.90, 3.87] (glouton), 3.44 % [2.82, 3.88] (décodage cohérent).
- Evolved: 60 instances ; FR prouvé infaisable 19 ; échec heuristique FR 1 ; PR infaisable 0 ; les deux faisables 40 ; gain médian 0.16 % [0.00, 0.35] (glouton), 0.00 % [0.00, 0.00] (décodage cohérent).

## B4 - Comparaison cohérente du décodeur (Table crossdec)
- Benchmark (gain_g) : dans R** 35 inst., médiane 4.22 [3.36, 4.98] ; hors R** 21 inst., 0.19 [0.10, 0.69] ; A12 = 0.88.
- Benchmark (gain) : dans R** 35 inst., médiane 4.18 [3.13, 4.62] ; hors R** 21 inst., 0.00 [0.00, 0.02] ; A12 = 0.92.
- Generated and evolved & inside $R^{**}$ & 208 & 4.29 & [3.75, 5.03] \\
-  & outside $R^{**}$ & 102 & 0.18 & [0.00, 0.56] \\
- Generated only & inside $R^{**}$ & 197 & 4.35 & [3.77, 5.04] \\
-  & outside $R^{**}$ & 73 & 0.70 & [0.30, 1.19] \\
- Evolved only & inside $R^{**}$ & 11 & 2.70 & [1.34, 22.79] \\
-  & outside $R^{**}$ & 29 & 0.00 & [0.00, 0.00] \\
- \multicolumn{2}{l}{\feat{autonomy\_depot} $\le 1.02$ and coupling $\ge 0.16$ ($=R^{**}$)} & 208 & 4.29 & [3.75, 5.03] \\
- \multicolumn{2}{l}{\feat{autonomy\_depot} $\le 1.02$ and coupling $< 0.16$} & 45 & 0.56 & [0.00, 0.89] \\
- \multicolumn{2}{l}{\feat{autonomy\_depot} $> 1.02$ and coupling $\ge 0.16$} & 38 & 0.29 & [0.00, 1.59] \\
- \multicolumn{2}{l}{\feat{autonomy\_depot} $> 1.02$ and coupling $< 0.16$} & 19 & 0.00 & [0.00, 0.11] \\
- Amélioration médiane par le décodage : FR 0.23 %, PR 0.29 % ; A12 = 0.86.

## B2 - Résumé des hypothèses pré-enregistrées
- H1 : 0.136 vs 0.275 [0.210, 0.343] ; $p=0.002$; energy distance $p=0.002$ ; supported
- H2 : ALNS-FR +0.39, ALNS-PR -0.01, SISR-FR +0.37, SISR-PR +0.02, ILS-PR +0.00, PR saving +0.37 ; 3 of 6 targets with $p_{\text{Holm}}<0.05$ ; supported
- H3 : 5.96\% vs 2.39\% ; $\hat A_{12}=0.74$ [0.69, 0.79] ; partially supported
- H3$'$ : 5.38\% vs 0.45\% ; $\hat A_{12}=0.89$ [0.85, 0.92] ; supported
- H3$'$ (both feasible) : 4.29\% vs 0.18\% ; $\hat A_{12}=0.86$ [0.82, 0.90] ; --
- H4 : 1.27\% vs 1.22\% (oracle 1.07\%) ; one-sided Wilcoxon $p=0.993$ ; not supported

## B3 - Écart entre les algorithmes
- ALNS-FR: écart moyen 18.37 % [15.52, 21.54], médian 6.83 %, meilleur sur 1.9 %.
- ALNS-PR: écart moyen 2.26 % [2.09, 2.43], médian 1.90 %, meilleur sur 16.3 %.
- SISR-FR: écart moyen 16.94 % [14.12, 20.10], médian 5.06 %, meilleur sur 7.0 %.
- SISR-PR: écart moyen 1.22 % [1.13, 1.30], médian 0.99 %, meilleur sur 67.1 %.
- ILS-PR: écart moyen 2.95 % [2.73, 3.17], médian 2.55 %, meilleur sur 7.7 %.

## C - Couverture dans l'espace complet et avec une projection sans performance
- $k$-NN coverage, selected features (8) : benchmark 0.010 contre 0.324, p = 0.002.
- PCA hull area, selected features (8) : benchmark 0.225 contre 0.387, p = 0.002.
- $k$-NN coverage, all features (29) : benchmark 0.000 contre 0.316, p = 0.002.
- PCA hull area, all features (29) : benchmark 0.408 contre 0.542, p = 0.014.
- Instances évoluées : 93.2 % des valeurs de caractéristiques dans l'étendue des instances générées.

## D - Sélection d'algorithme avec validation croisée imbriquée
- Sélecteur RF : 1.27 % ; SVM : 1.23 % ; SBS : 1.22 % ; oracle : 1.07 % ; p(RF) = 0.993.
- Caractéristiques choisies dans les 10 plis : time_energy_coupling, single_trip_slack, autonomy_depot, service_ratio, depot_eccentricity, critical_slack_share.
